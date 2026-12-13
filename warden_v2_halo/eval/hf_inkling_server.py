#!/usr/bin/env python3
"""OpenAI-compatible /v1/chat/completions server for Inkling-2-Mini on Hugging Face transformers.

Upstream whitecircle/halo (commit 0c8ff1fd) later published `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133`
with Inkling 2 vLLM support; this standalone Hugging Face transformers server remains a portable fallback behind
VLLM_SERVER_URL that reproduces the banked H200 evaluation environment without requiring a custom container. One process hosts the base model and, optionally, a LoRA
adapter: its --lora-modules name runs with the adapter, the base model name runs the base weights.

  python3 hf_inkling_server.py thinkingmachines/Inkling-2-Mini --enable-lora --lora-modules warden_adapter=/path/to/adapter
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import queue
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import Future
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import LogitsProcessor, LogitsProcessorList

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EOS_ID = 200006  # <|content_model_end_sampling|>
PAD_ID = 199999  # <|endoftext|>
MAX_PROMPT_TOKENS = 12000
MAX_NEW_TOKENS_CAP = 4096
MAX_THINKING_TOKENS_CAP = 8192
BATCH_WINDOW_S = 0.15
ROUND_TOKENS = 128  # decode steps between re-batching; a finished row still costs a row-step until its round ends
MAX_ACTIVE = 512
# Padded context plus round tokens, summed over a batch: bounds the KV cache (about 0.2 MB per token across the 48 layer calls).
# 220k tokens is about 44 GB: the bf16 weights take 53 GB, so this leaves room on a 141 GB H200 for prefill activations.
MAX_BATCH_KV_TOKENS = 220_000
# rows x width^2: bounds the fp32 attention scores of the eager prefill (24 heads) to about 12 GB.
MAX_BATCH_SCORE_CELLS = 1.2e8

_BLOCK_RE = re.compile(
    r"<\|content_(thinking|text|invoke_tool_json|invoke_tool_text)\|>(.*?)(?:<\|end_message\|>|$)",
    re.DOTALL,
)


class RowTemperature(LogitsProcessor):
    """Sampling temperature per row, so greedy and sampled requests share one batch (generate takes one scalar)."""

    def __init__(self, temps: list[float]):
        self.temps = temps

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        t = torch.tensor(self.temps, dtype=torch.float32, device=scores.device).unsqueeze(1)
        scaled = scores / t.clamp_min(1e-6)
        if not (t <= 0).any():
            return scaled
        one_hot = torch.full_like(scores, float("-inf")).scatter_(1, scores.argmax(-1, keepdim=True), 0.0)
        return torch.where(t <= 0, one_hot, scaled)


class RowTopKTopP(LogitsProcessor):
    """Per-row top-k and top-p (nucleus) filtering after temperature scaling."""

    def __init__(self, temps: list[float], top_ps: list[float], top_ks: list[int]):
        self.temps = temps
        self.top_ps = top_ps
        self.top_ks = top_ks

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        out = scores
        vocab = scores.shape[-1]
        for i, (temp, top_p, top_k) in enumerate(zip(self.temps, self.top_ps, self.top_ks)):
            if temp <= 0.0:
                continue
            row = out[i]
            changed = False
            if top_k > 0 and top_k < vocab:
                kth = torch.topk(row, top_k).values[-1]
                row = row.masked_fill(row < kth, float("-inf"))
                changed = True
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(row, descending=True)
                cum_probs = torch.softmax(sorted_logits.float(), dim=-1).cumsum(dim=-1)
                remove = cum_probs > top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                if remove.any():
                    row = row.clone()
                    row.scatter_(0, sorted_idx, sorted_logits.masked_fill(remove, float("-inf")))
                    changed = True
            if changed:
                out[i] = row
        return out


class Row:
    __slots__ = ("p", "ctx", "gen", "done")

    def __init__(self, p: "Pending"):
        self.p, self.ctx, self.gen, self.done = p, list(p.ids), [], False


class Pending:
    __slots__ = ("key", "model", "ids", "max_tokens", "temperature", "seed", "top_p", "top_k", "prefix", "future")

    def __init__(
        self,
        key: str,
        model: str,
        ids: list[int],
        max_tokens: int,
        temperature: float,
        seed: int,
        top_p: float = 1.0,
        top_k: int = 0,
        prefix: str = "",
    ):
        self.key, self.model, self.ids = key, model, ids
        self.max_tokens, self.temperature, self.seed = max_tokens, temperature, seed
        self.top_p, self.top_k, self.prefix = top_p, top_k, prefix
        self.future: Future = Future()


def parse_completion(text: str) -> dict[str, Any]:
    """Split Inkling output blocks into reasoning, visible text and tool calls."""
    reasoning: list[str] = []
    content: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for part in text.replace("<|content_model_end_sampling|>", "").split("<|message_model|>"):
        for kind, payload in _BLOCK_RE.findall(part):
            if kind == "thinking":
                reasoning.append(payload)
            elif kind == "text":
                content.append(payload)
            elif kind == "invoke_tool_json":
                try:
                    obj = json.loads(payload.strip())
                    name = str(obj["name"])
                    args = obj.get("args") or {}
                except (ValueError, KeyError, TypeError):
                    content.append(payload)
                    continue
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                )
            else:
                content.append(payload)
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content) or None}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The Inkling template wants tool-call arguments as objects; the OpenAI wire format sends JSON strings."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {}
                fn["arguments"] = args if isinstance(args, dict) else {}
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


class Engine:
    def __init__(self, base: str, adapter: str | None, adapter_name: str | None, effort: str, max_batch: int, gen_prefix: str = ""):
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.effort = effort
        # Text appended to every prompt and re-attached before parsing; a model trained to answer after `<|message_model|><|content_text|>`
        # (ShardSpec-Guard v2) emits only the answer, so without it the template's own generation start decodes a different distribution.
        self.gen_prefix = gen_prefix
        self.max_batch = max_batch
        self.tok = AutoTokenizer.from_pretrained(base)
        t0 = time.time()
        # The default expert dispatch loops over all 128 experts per layer in Python (about 100 ms per decode step).
        self.model = AutoModelForImageTextToText.from_pretrained(
            base, dtype=torch.bfloat16, device_map=DEVICE, **({"experts_implementation": "grouped_mm"} if DEVICE == "cuda" else {})
        )
        self.model.eval()
        print(f"[server] base loaded in {time.time() - t0:.1f}s ({type(self.model).__name__})", flush=True)
        self.peft = None
        self.adapter_name = adapter_name
        # Base and adapter rows share one batch (peft mixed-batch inference) when the self-test shows it is exact.
        self.mixed = False
        if adapter:
            from peft import PeftModel

            self.peft = PeftModel.from_pretrained(self.model, adapter, adapter_name=adapter_name)
            self.peft.eval()
            self.mixed = self._self_test()
        self.q: queue.Queue[Pending] = queue.Queue()
        self.inflight: dict[str, Pending] = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    @torch.inference_mode()
    def _self_test(self) -> bool:
        """A live adapter must move the logits (fail loudly when its keys matched no module); returns whether a
        mixed base/adapter batch reproduces the two single-arm forwards."""
        ids = self.tok("def add(a, b):\n    return a + b\n", return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        with_adapter = self.peft(input_ids=ids).logits.float()
        with self.peft.disable_adapter():
            base = self.peft(input_ids=ids).logits.float()
        delta = (with_adapter - base).abs().mean().item()
        print(f"[server] adapter self-test: mean |logit delta| = {delta:.6f}", flush=True)
        if delta <= 0.0:
            raise SystemExit("adapter changed no logits: its keys did not match the model")
        # Same batch shape for the references. bf16 jitter between kernel paths (about 0.06 on the real model) is as large as
        # the adapter delta, so the test asks whether each mixed row sits closer to its own arm than to the other arm.
        two = ids.repeat(2, 1)
        try:
            ref_adapter = self.peft(input_ids=two).logits.float()
            with self.peft.disable_adapter():
                ref_base = self.peft(input_ids=two).logits.float()
            mixed = self.peft(input_ids=two, adapter_names=["__base__", self.adapter_name]).logits.float()
            err = max((mixed[0] - ref_base[0]).abs().mean().item(), (mixed[1] - ref_adapter[1]).abs().mean().item())
            wrong = min((mixed[0] - ref_adapter[0]).abs().mean().item(), (mixed[1] - ref_base[1]).abs().mean().item())
        except Exception:
            traceback.print_exc()
            err, wrong = float("inf"), 0.0
        ok = err < 0.7 * wrong
        print(
            f"[server] mixed-batch self-test: mean |error| = {err:.6f} against {wrong:.6f} for the other arm, "
            f"mixed batching {'on' if ok else 'off'}",
            flush=True,
        )
        return ok

    def submit(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, body: dict[str, Any]) -> Pending:
        effort = body.get("reasoning_effort") or self.effort
        text = self.tok.apply_chat_template(
            normalize_messages(messages), tools=tools or None, tokenize=False, reasoning_effort=effort
        )
        prefix = "" if tools else self.gen_prefix
        ids = self.tok(text + prefix, add_special_tokens=False).input_ids
        req_max_thinking = body.get("max_thinking_tokens")
        if req_max_thinking is not None and int(req_max_thinking) > MAX_THINKING_TOKENS_CAP:
            raise ValueError(f"max_thinking_tokens {req_max_thinking} exceeds {MAX_THINKING_TOKENS_CAP}")
        top_p = float(body.get("top_p") if body.get("top_p") is not None else 1.0)
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        top_k = int(body.get("top_k") if body.get("top_k") is not None else 0)
        if top_k < -1:
            raise ValueError(f"top_k must be >= -1, got {top_k}")
        top_k = max(0, top_k)
        max_tokens = min(int(body.get("max_tokens") or 2048), MAX_NEW_TOKENS_CAP)
        temp = float(body.get("temperature") if body.get("temperature") is not None else 1.0)
        seed = int(body.get("seed") or 0)
        pend = Pending(
            hashlib.sha256(json.dumps([model, ids, max_tokens, temp, top_p, top_k, seed]).encode()).hexdigest(),
            model,
            ids,
            max_tokens,
            temp,
            seed,
            top_p=top_p,
            top_k=top_k,
            prefix=prefix,
        )
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"prompt has {len(ids)} tokens, over the {MAX_PROMPT_TOKENS} limit")
        with self.lock:
            # A client retry after its own timeout joins the generation already running.
            if pend.key in self.inflight:
                return self.inflight[pend.key]
            self.inflight[pend.key] = pend
        self.q.put(pend)
        return pend

    def _loop(self) -> None:
        """Continuous batching at ROUND_TOKENS granularity: finished rows leave, new requests join each round.

        A static `generate` batch runs until its slowest row stops, so one runaway row (2048 tokens) makes every
        short row pay for it; re-feeding each unfinished row's context as a fresh prompt avoids KV-cache surgery.
        """
        active: list[Row] = []
        while True:
            if not active:
                active.append(Row(self.q.get()))
                time.sleep(BATCH_WINDOW_S)
            while len(active) < MAX_ACTIVE:
                try:
                    active.append(Row(self.q.get_nowait()))
                except queue.Empty:
                    break
            for rows in self._partition(active):
                for group in self._chunks(sorted(rows, key=lambda r: len(r.ctx))):
                    self._round_safe(group)
            finished = [r for r in active if r.done]
            if finished:
                with self.lock:
                    for r in finished:
                        self.inflight.pop(r.p.key, None)
            active = [r for r in active if not r.done]

    def _partition(self, rows: list[Row]) -> list[list[Row]]:
        """One batch family when base and adapter rows can mix, else one per arm."""
        if self.mixed or self.peft is None:
            return [rows]
        return [[r for r in rows if self._adapter_row(r) == use] for use in (False, True)]

    def _adapter_row(self, r: Row) -> bool:
        return r.p.model == self.adapter_name

    def _round_safe(self, group: list[Row]) -> None:
        """Run a round; on CUDA out-of-memory halve the batch and retry, so only a single oversized row can fail."""
        try:
            self._round(group)
            return
        except torch.OutOfMemoryError:
            pass
        except Exception as exc:  # surface to every waiting request, keep serving
            traceback.print_exc()
            self._fail(group, exc)
            return
        # Retry only after the except block closes: until then the traceback pins the failed round's tensors and
        # empty_cache frees nothing (10 Dec L4: after one 64-row OOM even 2-row rounds failed).
        torch.cuda.empty_cache()
        if len(group) > 1:
            mid = len(group) // 2
            print(f"[server] OOM at rows={len(group)}, splitting", flush=True)
            self._round_safe(group[:mid])
            self._round_safe(group[mid:])
            return
        self._fail(group, torch.OutOfMemoryError("single row out of memory"))

    @staticmethod
    def _fail(group: list[Row], exc: Exception) -> None:
        for r in group:
            r.done = True
            r.p.future.set_exception(exc)

    def _chunks(self, rows: list[Row]) -> list[list[Row]]:
        """Length-sorted rows packed so padding stays small and the round's KV cache fits."""
        chunks: list[list[Row]] = []
        cur: list[Row] = []
        for r in rows:
            if cur and (
                len(cur) >= self.max_batch
                or (len(cur) + 1) * (len(r.ctx) + ROUND_TOKENS) > MAX_BATCH_KV_TOKENS
                or (len(cur) + 1) * len(r.ctx) ** 2 > MAX_BATCH_SCORE_CELLS
            ):
                chunks.append(cur)
                cur = []
            cur.append(r)
        if cur:
            chunks.append(cur)
        return chunks

    @torch.inference_mode()
    def _round(self, group: list[Row]) -> None:
        width = max(len(r.ctx) for r in group)
        input_ids = torch.full((len(group), width), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(group), width), dtype=torch.long)
        for i, r in enumerate(group):
            input_ids[i, width - len(r.ctx):] = torch.tensor(r.ctx)
            mask[i, width - len(r.ctx):] = 1
        temps = [r.p.temperature for r in group]
        torch.manual_seed(group[0].p.seed + len(group[0].gen))
        new_tokens = min(ROUND_TOKENS, max(r.p.max_tokens - len(r.gen) for r in group))
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": new_tokens,
            "eos_token_id": EOS_ID,
            "pad_token_id": PAD_ID,
            "do_sample": max(temps) > 0,
        }
        if gen_kwargs["do_sample"]:
            top_ps = [r.p.top_p for r in group]
            top_ks = [r.p.top_k for r in group]
            gen_kwargs.update(
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                logits_processor=LogitsProcessorList([RowTemperature(temps), RowTopKTopP(temps, top_ps, top_ks)]),
            )
        target = self.peft if self.peft is not None else self.model
        ctx = contextlib.nullcontext()
        if self.peft is not None and self.mixed:
            gen_kwargs["adapter_names"] = [self.adapter_name if self._adapter_row(r) else "__base__" for r in group]
        elif self.peft is not None and not self._adapter_row(group[0]):
            ctx = self.peft.disable_adapter()
        t0 = time.time()
        with ctx:
            out = target.generate(input_ids=input_ids.to(DEVICE), attention_mask=mask.to(DEVICE), **gen_kwargs)
        new = out[:, width:].cpu()
        n_tok = n_done = 0
        for i, r in enumerate(group):
            row = new[i].tolist()
            if EOS_ID in row:
                row = row[: row.index(EOS_ID) + 1]
            row = row[: r.p.max_tokens - len(r.gen)]
            r.gen += row
            r.ctx += row
            n_tok += len(row)
            stopped = bool(row) and row[-1] == EOS_ID
            if stopped or len(r.gen) >= r.p.max_tokens:
                r.done = True
                n_done += 1
                self._resolve(r, "stop" if stopped else "length")
        dt = time.time() - t0
        print(
            f"[server] round rows={len(group)} adapter_rows={sum(map(self._adapter_row, group))} width={width} steps<={new_tokens} "
            f"tok={n_tok} done={n_done} {dt:.1f}s ({n_tok / max(dt, 1e-6):.0f} tok/s)",
            flush=True,
        )

    def _resolve(self, r: Row, finish: str) -> None:
        message = parse_completion(r.p.prefix + self.tok.decode(r.gen, skip_special_tokens=False))
        if message.get("tool_calls") and finish == "stop":
            finish = "tool_calls"
        r.p.future.set_result(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": r.p.model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": len(r.p.ids),
                    "completion_tokens": len(r.gen),
                    "total_tokens": len(r.p.ids) + len(r.gen),
                },
            }
        )


def build_app(engine: Engine, served: list[str]) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in served]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> JSONResponse:
        body = await request.json()
        model = str(body.get("model") or "")
        if model not in served:
            return JSONResponse({"error": {"message": f"unknown model {model}"}}, status_code=404)
        try:
            pend = engine.submit(model, body.get("messages") or [], body.get("tools"), body)
        except ValueError as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=400)
        try:
            result = await asyncio.wait_for(asyncio.wrap_future(pend.future), timeout=3600)
        except Exception as exc:
            return JSONResponse({"error": {"message": repr(exc)[:400]}}, status_code=500)
        return JSONResponse(result)

    return app


def main() -> None:
    # vLLM-shaped arguments, so `VLLM_SERVE_CMD="python3 hf_inkling_server.py" bash run_vllm_and_eval.sh ...` works;
    # flags only vLLM understands (tool and reasoning parsers, memory limits) are ignored.
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--enable-lora", action="store_true")
    ap.add_argument("--max-lora-rank", type=int, default=128)
    ap.add_argument("--lora-modules", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--gen-prefix", default="", help='text the model continues from on requests without tools, e.g. "<|message_model|><|content_text|>"')
    args, _ = ap.parse_known_args()
    adapters = dict(m.split("=", 1) for m in args.lora_modules) if args.enable_lora else {}
    if len(adapters) > 1:
        raise SystemExit("one adapter per server")
    name, path = next(iter(adapters.items()), (None, None))
    engine = Engine(args.model, path, name, args.reasoning_effort, args.max_batch, args.gen_prefix)
    served = [args.model] + ([name] if name else [])
    uvicorn.run(build_app(engine, served), host=args.host, port=args.port, log_level="warning", timeout_keep_alive=3600)


if __name__ == "__main__":
    main()
