#!/usr/bin/env python3
"""Direct left-padded batched 1x H200 evaluator for ft-inkling ShardSpec-Guard (0 HTTP servers, 0 timeouts).

Loads thinkingmachines/Inkling-2-Mini once in bf16 with grouped_mm MoE experts, attaches stage1_sft_lora
and folded_r64_lora onto the same base model via PEFT, and uses in-place merge_adapter()/unmerge_adapter()
with bit-exact base-weight snapshot restoration, chunked prefill, and active-row cache compaction to run:
  1. Base, stage1_sft_lora (sft_only) and folded_r64_lora (folded_final) on val_train_seed777 (1 batch each).
  2. The val gate: the better adapter must beat Base by --min-val-lift (r2 default 2/32), else the run stops with
     exit code 2 before any long arm is decoded.
  3. Base, then the winning adapter, on heldout x 3 seeds + fresh-999 x 3 seeds as ONE length-sorted queue per arm
     (r2: 540 episodes in 2 batches of 270), and matched-budget GSM8K (200, B=200, reasoning_effort=low, greedy).
Flushes incremental JSONL progress and streams logs directly to --root/{results,logs} after every batch.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import re
import shutil
import signal
import sys
import time
import types
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

BASE = "thinkingmachines/Inkling-2-Mini"
EOS_ID = 200006  # <|content_model_end_sampling|>
PAD_ID = 199999  # <|endoftext|>
# SFT/GRPO render the answer as `<|message_model|><|content_text|>{...}`; the base template leaves the choice to the model and
# it opens `<|content_thinking|>` even at reasoning_effort=none, so every arm gets the same opening forced into the prompt.
GEN_PREFIX = "<|message_model|><|content_text|>"
SEEDS = "42,137,2026"
EXIT_VAL_GATE = 2  # the trained adapters did not beat Base on val_train_seed777; no receipt of the long arms exists
# r2 gold traces end by 640 tokens, so 768 leaves headroom; heldout + fresh = 540 episodes fill two batches of 270; the 32-task val set
# resolves lifts in steps of 1/32, so 2/32 is the smallest lift that is not one lucky task.
ROUND_DEFAULTS = {"r2": {"max_tokens": 768, "batch_size": 270, "min_val_lift": 2 / 32}}

_BLOCK_RE = re.compile(
    r"<\|content_(thinking|text|invoke_tool_json|invoke_tool_text)\|>(.*?)(?:<\|end_message\|>|$)",
    re.DOTALL,
)


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI JSON-string tool arguments to objects for the Inkling chat template."""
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


def parse_completion(text: str) -> dict[str, Any]:
    """Split Inkling output blocks into reasoning, visible text, and tool calls."""
    cleaned = text.replace("<|content_model_end_sampling|>", "")
    if "<|content_" not in cleaned:
        return {"role": "assistant", "content": cleaned}
    reasoning: list[str] = []
    content: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for part in cleaned.split("<|message_model|>"):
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
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content) or ""}
    if reasoning:
        msg["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def strip_after_eos(toks: list[int], eos_id: int) -> list[int]:
    if eos_id in toks:
        return toks[: toks.index(eos_id) + 1]
    return toks


class TeeLog:
    """Line-buffered logger writing simultaneously to stdout and the persistent bucket log file."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = path.open("a", encoding="utf-8", buffering=1)

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:
            pass


def compact_cache(cache: Any, keep: torch.Tensor) -> None:
    """In-place batch compaction for DynamicCache including Inkling2Loop linear/conv states."""
    if hasattr(cache, "batch_select_indices"):
        cache.batch_select_indices(keep)
    for layer in getattr(cache, "layers", ()):
        if hasattr(layer, "conv_states") and layer.conv_states is not None:
            if isinstance(layer.conv_states, list):
                layer.conv_states = [s[keep] if s is not None else None for s in layer.conv_states]
            elif isinstance(layer.conv_states, dict):
                layer.conv_states = {k: (v[keep] if v is not None else None) for k, v in layer.conv_states.items()}
            elif isinstance(layer.conv_states, torch.Tensor):
                layer.conv_states = layer.conv_states[keep]


def _fast_block_res_forward(
    self: Any, block_states: torch.Tensor, partial_block_states: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Direct 2-matmul + softmax block attention residual (eliminates eager_attention_forward dispatch)."""
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    normed = self.norm(stacked)
    h = normed.shape[-1]
    q = self.query.float().view(-1, h)
    scores = torch.matmul(normed, q.t()) * (h ** -0.5)
    weights = F.softmax(scores, dim=-2)
    out = torch.matmul(weights.transpose(-1, -2), normed)
    return out.unbind(-2)


def _patch_fast_block_residual(model: Any) -> int:
    """Replace Inkling2LoopBlockAttentionResidual.forward with direct 2-matmul implementation."""
    patched = 0
    for mod in model.modules():
        if type(mod).__name__ == "Inkling2LoopBlockAttentionResidual":
            mod.forward = types.MethodType(_fast_block_res_forward, mod)
            patched += 1
    return patched


class DirectBatchedEngine:
    """In-process left-padded batched Inkling2Loop generator with fast in-place LoRA merge/unmerge."""

    def __init__(
        self,
        base_model: str,
        adapters: dict[str, Path],
        reasoning_effort: str,
        logger: TeeLog,
        dtype_name: str = "bfloat16",
        prefill_chunk_size: int = 256,
        compact_active_rows: bool = True,
    ) -> None:
        from peft import PeftModel
        from peft.tuners.lora import LoraLayer
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.base_model = base_model
        self.reasoning_effort = reasoning_effort
        self.logger = logger
        self.prefill_chunk_size = max(1, int(prefill_chunk_size))
        self.compact_active_rows = bool(compact_active_rows)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if (dtype_name == "bfloat16" and self.device == "cuda") else torch.float32

        self.tok = AutoTokenizer.from_pretrained(base_model)
        self.tok.padding_side = "left"
        vocab = self.tok.get_vocab() if hasattr(self.tok, "get_vocab") else {}
        self.eos_id = int(vocab["<|content_model_end_sampling|>"]) if "<|content_model_end_sampling|>" in vocab else int(self.tok.eos_token_id or EOS_ID)
        self.pad_id = int(vocab["<|endoftext|>"]) if "<|endoftext|>" in vocab else int(self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos_id)

        t0 = time.time()
        load_kwargs: dict[str, Any] = {"dtype": self.dtype, "device_map": self.device}
        if self.device == "cuda":
            load_kwargs["experts_implementation"] = "grouped_mm"
        self.model = AutoModelForImageTextToText.from_pretrained(base_model, **load_kwargs)
        self.model.eval()
        patched_res = _patch_fast_block_residual(self.model)
        self.load_seconds = round(time.time() - t0, 2)
        self.logger.log(
            f"[engine] loaded {base_model} ({type(self.model).__name__}) dtype={self.dtype} "
            f"device={self.device} in {self.load_seconds}s eos_id={self.eos_id} pad_id={self.pad_id} "
            f"fast_block_res={patched_res} prefill_chunk={self.prefill_chunk_size}"
        )

        self.peft: Any = None
        self.adapter_names: list[str] = []
        self._active_merged: str | None = None
        self._base_weight_snapshot: dict[str, torch.Tensor] = {}
        self._lora_modules: dict[str, Any] = {}
        for idx, (name, path) in enumerate(adapters.items()):
            t_a = time.time()
            if idx == 0:
                self.peft = PeftModel.from_pretrained(self.model, str(path), adapter_name=name)
            else:
                self.peft.load_adapter(str(path), adapter_name=name)
            self.adapter_names.append(name)
            self.logger.log(f"[engine] attached adapter={name} from {path.name} in {time.time() - t_a:.2f}s")
        if self.peft is not None:
            self.peft.eval()
            for mod_name, mod in self.peft.named_modules():
                if isinstance(mod, LoraLayer):
                    self._lora_modules[mod_name] = mod
                    self._base_weight_snapshot[mod_name] = mod.get_base_layer().weight.detach().clone().cpu()
            self.logger.log(f"[engine] snapshotted {len(self._base_weight_snapshot)} LoRA target base weights for bit-exact unmerge")
        self.self_test_deltas = self._self_test()

    def _restore_base_exact(self) -> None:
        """Unmerge active LoRA adapter and restore bit-exact base weights (prevents bf16 add/sub drift)."""
        if self.peft is None:
            return
        if self._active_merged is not None:
            self.peft.unmerge_adapter()
            with torch.no_grad():
                for mod_name, snap in self._base_weight_snapshot.items():
                    self._lora_modules[mod_name].get_base_layer().weight.data.copy_(snap)
            self._active_merged = None

    def _activate_adapter(self, adapter_name: str | None) -> tuple[Any, Any]:
        """Switch to Base (exact restored weights) or in-place merged LoRA adapter (zero active PEFT hooks)."""
        if self.peft is None:
            return self.model, contextlib.nullcontext()
        if adapter_name is None:
            self._restore_base_exact()
            return self.peft.base_model.model, self.peft.disable_adapter()
        if self._active_merged != adapter_name:
            self._restore_base_exact()
            self.peft.set_adapter(adapter_name)
            self.peft.merge_adapter(adapter_names=[adapter_name])
            self._active_merged = adapter_name
        return self.peft.base_model.model, contextlib.nullcontext()

    @torch.inference_mode()
    def _self_test(self) -> dict[str, float]:
        if self.peft is None:
            return {}
        ids = self.tok("def add(a, b):\n    return a + b\n", return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        if ids.numel() == 0:
            ids = torch.tensor([[5, 6, 7, 8]], dtype=torch.long, device=self.device)
        mask = torch.ones_like(ids)
        with self.peft.disable_adapter():
            base_logits = self.peft(input_ids=ids, attention_mask=mask).logits.float()
        deltas: dict[str, float] = {}
        for name in self.adapter_names:
            self.peft.set_adapter(name)
            unmerged_logits = self.peft(input_ids=ids, attention_mask=mask).logits.float()
            delta = float((unmerged_logits - base_logits).abs().mean().item())
            target, ctx = self._activate_adapter(name)
            with ctx:
                merged_logits = target(input_ids=ids, attention_mask=mask).logits.float()
            merged_delta = float((merged_logits - base_logits).abs().mean().item())
            deltas[name] = round(merged_delta, 6)
            self.logger.log(
                f"[engine] self-test adapter={name} unmerged_delta={delta:.6f} merged_delta={merged_delta:.6f}"
            )
            if delta <= 0.0 or merged_delta <= 0.0:
                raise RuntimeError(f"Adapter {name} changed zero logits: target module keys did not match base model")
            self._restore_base_exact()
        target, ctx = self._activate_adapter(None)
        with ctx:
            restored_logits = target(input_ids=ids, attention_mask=mask).logits.float()
        restore_diff = float((restored_logits - base_logits).abs().max().item())
        self.logger.log(f"[engine] self-test bit-exact base restore max_abs_diff={restore_diff:.3e}")
        if restore_diff > 1e-4:
            raise RuntimeError(f"Base weight restoration drifted by {restore_diff:.3e}")
        return deltas

    def encode_messages(
        self, messages: list[dict[str, Any]], reasoning_effort: str | None = None, gen_prefix: str = GEN_PREFIX
    ) -> list[int]:
        effort = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
        norm = normalize_messages(messages)
        try:
            text = self.tok.apply_chat_template(norm, tokenize=False, reasoning_effort=effort)
        except TypeError:
            text = self.tok.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)
        return self.tok(text + gen_prefix, add_special_tokens=False).input_ids

    @torch.inference_mode()
    def _generate_chunk(
        self,
        prompt_ids_list: list[list[int]],
        adapter_name: str | None,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> list[list[int]]:
        from transformers import DynamicCache

        bsz = len(prompt_ids_list)
        width = max(len(ids) for ids in prompt_ids_list)
        input_ids = torch.full((bsz, width), self.pad_id, dtype=torch.long, device=self.device)
        attention_mask = torch.zeros((bsz, width), dtype=torch.long, device=self.device)
        for i, ids in enumerate(prompt_ids_list):
            input_ids[i, width - len(ids):] = torch.tensor(ids, dtype=torch.long, device=self.device)
            attention_mask[i, width - len(ids):] = 1

        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)

        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)

        target, ctx = self._activate_adapter(adapter_name)
        cache_cfg = getattr(target.config, "text_config", target.config)
        cache = DynamicCache(config=cache_cfg)

        results: list[list[int]] = [[] for _ in range(bsz)]
        active_orig = list(range(bsz))
        finished = [False] * bsz
        out = None
        logits = None
        cur_mask = None
        cur_pos = None

        try:
            with ctx:
                # Chunked prefill bounds eager attention score memory at large batch sizes (B=225).
                # Non-final chunks run only the backbone (0 bytes logits); final chunk uses logits_to_keep=1 (<180 MiB at B=225).
                base_backbone = getattr(target, "model", None)
                for c0 in range(0, width, self.prefill_chunk_size):
                    c1 = min(width, c0 + self.prefill_chunk_size)
                    if c1 < width and base_backbone is not None:
                        base_backbone(
                            input_ids=input_ids[:, c0:c1],
                            attention_mask=attention_mask[:, :c1],
                            position_ids=position_ids[:, c0:c1],
                            cache=cache,
                            use_cache=True,
                        )
                    else:
                        out = target(
                            input_ids=input_ids[:, c0:c1],
                            attention_mask=attention_mask[:, :c1],
                            position_ids=position_ids[:, c0:c1],
                            cache=cache,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                assert out is not None
                logits = out.logits[:, -1, :]
                out = None
                cur_mask = attention_mask
                cur_pos = position_ids[:, -1:]

                for step in range(max_new_tokens):
                    if temperature > 0.0:
                        probs = torch.softmax(logits.float() / temperature, dim=-1)
                        next_tok = torch.multinomial(probs, num_samples=1, generator=gen)
                    else:
                        next_tok = logits.argmax(dim=-1, keepdim=True)

                    tok_list = next_tok.squeeze(1).tolist()
                    for i, tok_id in enumerate(tok_list):
                        if not finished[i]:
                            results[active_orig[i]].append(int(tok_id))
                            if tok_id == self.eos_id:
                                finished[i] = True

                    alive_count = sum(1 for f in finished if not f)
                    if alive_count == 0 or step + 1 >= max_new_tokens:
                        break

                    if (
                        self.compact_active_rows
                        and alive_count < len(active_orig)
                        and alive_count <= int(0.65 * len(active_orig))
                        and (len(active_orig) - alive_count) >= 8
                    ):
                        keep_idx = [i for i, f in enumerate(finished) if not f]
                        keep = torch.tensor(keep_idx, device=self.device, dtype=torch.long)
                        compact_cache(cache, keep)
                        next_tok = next_tok[keep]
                        cur_mask = cur_mask[keep]
                        cur_pos = cur_pos[keep]
                        active_orig = [active_orig[i] for i in keep_idx]
                        finished = [False] * len(keep_idx)

                    cur_mask = torch.cat(
                        [cur_mask, torch.ones((len(active_orig), 1), device=self.device, dtype=torch.long)], dim=1
                    )
                    cur_pos = cur_pos + 1
                    out = target(
                        input_ids=next_tok,
                        attention_mask=cur_mask,
                        position_ids=cur_pos,
                        cache=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    logits = out.logits[:, -1, :]
                    out = None
        finally:
            out = None
            logits = None
            cur_mask = None
            cur_pos = None
            input_ids = None  # type: ignore[assignment]
            attention_mask = None  # type: ignore[assignment]
            position_ids = None  # type: ignore[assignment]
            cache = None
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return [strip_after_eos(row, self.eos_id) for row in results]

    def generate_batch_safe(
        self,
        prompt_ids_list: list[list[int]],
        adapter_name: str | None,
        max_new_tokens: int,
        temperature: float,
        seed: int,
    ) -> list[list[int]]:
        """Run left-padded generate(); on CUDA OOM exit except before halving so traceback frames release GPU tensors."""
        oom = False
        try:
            return self._generate_chunk(prompt_ids_list, adapter_name, max_new_tokens, temperature, seed)
        except (torch.OutOfMemoryError, torch.cuda.OutOfMemoryError):
            if len(prompt_ids_list) <= 1:
                raise
            oom = True
        if oom:
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()
            mid = len(prompt_ids_list) // 2
            self.logger.log(f"[engine] CUDA OOM at batch={len(prompt_ids_list)}, halving to {mid}+{len(prompt_ids_list) - mid}")
            left = self.generate_batch_safe(prompt_ids_list[:mid], adapter_name, max_new_tokens, temperature, seed)
            right = self.generate_batch_safe(prompt_ids_list[mid:], adapter_name, max_new_tokens, temperature, seed + 17)
            return left + right
        raise AssertionError("unreachable")


def _sync_file(src: Path, dst_dir: Path) -> None:
    if src.is_file():
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / src.name)


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


@dataclass(frozen=True)
class Split:
    """One report of an arm: its tasks, its resume JSONL and its summary JSON."""

    key: str
    tasks: list[dict[str, Any]]
    progress_jsonl: Path
    out_json: Path


def run_shardspec_splits(
    engine: DirectBatchedEngine,
    *,
    arm_key: str,
    model_label: str,
    adapter_name: str | None,
    splits: list[Split],
    seeds: list[int],
    temperature: float,
    max_tokens: int,
    batch_size: int,
    res_bucket: Path,
    verify_fn: Any,
    summarize_fn: Any,
    logger: TeeLog,
) -> dict[str, dict[str, Any]]:
    """Decode every split of one arm as ONE length-sorted queue; each split keeps its own resume JSONL and summary JSON."""
    work = {sp.key: [(t, s) for s in seeds for t in sp.tasks] for sp in splits}
    done_map: dict[str, dict[tuple[str, int], dict[str, Any]]] = {sp.key: {} for sp in splits}
    for sp in splits:
        if sp.progress_jsonl.exists():
            for line in sp.progress_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if not row.get("api_error"):
                    done_map[sp.key][(row["task_id"], int(row["seed"]))] = row

    todo = [(sp.key, t, s) for sp in splits for (t, s) in work[sp.key] if (t["task_id"], s) not in done_map[sp.key]]
    total = sum(len(w) for w in work.values())
    logger.log(
        f"[eval] start arm={arm_key} model={model_label} adapter={adapter_name or 'BASE'} splits={[sp.key for sp in splits]} "
        f"total={total} resumed={total - len(todo)} todo={len(todo)} batch_size={batch_size} max_tokens={max_tokens}"
    )

    t0 = time.time()
    encoded_cache: dict[tuple[str, str], list[int]] = {}
    for key, t, _ in todo:
        if (key, t["task_id"]) not in encoded_cache:
            encoded_cache[(key, t["task_id"])] = engine.encode_messages(t["prompt"])

    # Sort all (split, task, seed) rows by prompt length ascending so each batch packs with minimal left-padding waste.
    todo.sort(key=lambda w: (len(encoded_cache[(w[0], w[1]["task_id"])]), w[2], w[0], w[1]["task_id"]))
    total_batches = (len(todo) + batch_size - 1) // batch_size
    for batch_idx, start in enumerate(range(0, len(todo), batch_size), start=1):
        chunk = todo[start : start + batch_size]
        prompt_ids = [encoded_cache[(key, t["task_id"])] for key, t, _ in chunk]
        width = max(len(ids) for ids in prompt_ids)
        tb = time.time()
        gen_lists = engine.generate_batch_safe(
            prompt_ids,
            adapter_name=adapter_name,
            max_new_tokens=max_tokens,
            temperature=temperature,
            seed=42000 + batch_idx * 97,
        )
        dt = time.time() - tb
        new_rows: dict[str, list[dict[str, Any]]] = {sp.key: [] for sp in splits}
        tok_sum = 0
        eos_hits = 0
        for (key, task, seed), p_ids, g_ids in zip(chunk, prompt_ids, gen_lists):
            eos_hit = bool(g_ids and g_ids[-1] == engine.eos_id)
            if eos_hit:
                eos_hits += 1
            decoded = engine.tok.decode(g_ids, skip_special_tokens=False)
            msg = parse_completion(GEN_PREFIX + decoded)
            content = msg.get("content") or ""
            ver = verify_fn(content, task)
            tok_sum += len(g_ids)
            row = {
                "task_id": task["task_id"],
                "family": task["family"],
                "seed": seed,
                "passed": bool(ver["passed"]),
                "reward": float(ver["reward"]),
                "tier": int(ver["tier"]),
                "verify_ms": round(float(ver["elapsed_ms"]), 4),
                "latency_s": round(dt / max(1, len(chunk)), 3),
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(g_ids),
                "eos_hit": eos_hit,
                "cost_usd": 0.0,
                "provider": "direct_batched_pytorch",
                "api_error": False,
                "failures": ver["failures"][:4],
                "completion": content,
                "raw_preview": decoded[:400],
            }
            done_map[key][(task["task_id"], seed)] = row
            new_rows[key].append({**row, "raw_text": decoded, "raw_token_ids_preview": g_ids[:32]})
        for sp in splits:
            _append_jsonl(sp.progress_jsonl, new_rows[sp.key])
        done_rows = [r for m in done_map.values() for r in m.values()]
        logger.log(
            f"[eval] arm={arm_key} batch={batch_idx}/{total_batches} rows={len(chunk)} "
            f"width={width} tok={tok_sum} eos={eos_hits}/{len(chunk)} wall={dt:.1f}s ({tok_sum / max(dt, 1e-6):.0f} tok/s) "
            f"cum_pass={sum(1 for r in done_rows if r['passed'])}/{len(done_rows)}"
        )

    summaries: dict[str, dict[str, Any]] = {}
    for sp in splits:
        ordered = [done_map[sp.key][(t["task_id"], s)] for (t, s) in work[sp.key]]
        summary = summarize_fn(
            ordered,
            {
                "domain": "ShardSpec-Guard",
                "model": model_label,
                "base_url": "direct://pytorch-batched",
                "seeds": seeds,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_effort": engine.reasoning_effort,
                "gen_prefix": GEN_PREFIX,
                "disable_thinking": engine.reasoning_effort == "none",
                "wall_seconds": round(time.time() - t0, 2),
            },
        )
        sp.out_json.parent.mkdir(parents=True, exist_ok=True)
        sp.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        _sync_file(sp.out_json, res_bucket)
        logger.log(
            f"[eval] DONE arm={arm_key} split={sp.key} pass={summary['strict_pass']}/{summary['n_episodes']} "
            f"({100.0 * summary['strict_pass_rate']:.2f}%) reward={summary['mean_reward']:.4f} "
            f"api_errors={summary['aggregate']['total_api_errors']} wall={summary['wall_seconds']}s"
        )
        summaries[sp.key] = summary
    return summaries


def run_shardspec_split(
    engine: DirectBatchedEngine,
    *,
    tasks: list[dict[str, Any]],
    progress_jsonl: Path,
    out_json: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    return run_shardspec_splits(engine, splits=[Split("split", tasks, progress_jsonl, out_json)], **kwargs)["split"]


def run_gsm8k_split(
    engine: DirectBatchedEngine,
    *,
    arm_key: str,
    model_label: str,
    adapter_name: str | None,
    items: list[dict[str, Any]],
    max_tokens: int,
    seed: int,
    batch_size: int,
    progress_jsonl: Path,
    out_json: Path,
    res_bucket: Path,
    system_prompt: str,
    extract_fn: Any,
    norm_fn: Any,
    logger: TeeLog,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    gsm_effort = reasoning_effort if reasoning_effort is not None else engine.reasoning_effort
    done_map: dict[int, dict[str, Any]] = {}
    if progress_jsonl.exists():
        for line in progress_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("error") and row.get("parse_source") != "error":
                done_map[int(row["idx"])] = row

    todo = [it for it in items if int(it["idx"]) not in done_map]
    logger.log(
        f"[eval] start arm={arm_key} model={model_label} adapter={adapter_name or 'BASE'} "
        f"total={len(items)} resumed={len(done_map)} todo={len(todo)} batch_size={batch_size} "
        f"max_tokens={max_tokens} reasoning_effort={gsm_effort}"
    )

    t0 = time.time()
    encoded: dict[int, list[int]] = {}
    for it in todo:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": it["question"]},
        ]
        encoded[int(it["idx"])] = engine.encode_messages(msgs, reasoning_effort=gsm_effort)

    todo.sort(key=lambda it: len(encoded[int(it["idx"])]))
    total_batches = (len(todo) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(todo), batch_size), start=1):
        chunk = todo[start : start + batch_size]
        prompt_ids = [encoded[int(it["idx"])] for it in chunk]
        width = max(len(ids) for ids in prompt_ids)
        tb = time.time()
        gen_lists = engine.generate_batch_safe(
            prompt_ids,
            adapter_name=adapter_name,
            max_new_tokens=max_tokens,
            temperature=0.0,
            seed=seed,
        )
        dt = time.time() - tb
        new_rows: list[dict[str, Any]] = []
        tok_sum = 0
        eos_hits = 0
        for it, p_ids, g_ids in zip(chunk, prompt_ids, gen_lists):
            eos_hit = bool(g_ids and g_ids[-1] == engine.eos_id)
            if eos_hit:
                eos_hits += 1
            decoded = engine.tok.decode(g_ids, skip_special_tokens=False)
            msg = parse_completion(GEN_PREFIX + decoded)
            content = msg.get("content") or ""
            pred, src = extract_fn(content)
            gold = norm_fn(it["gold"])
            tok_sum += len(g_ids)
            row = {
                "idx": int(it["idx"]),
                "gold": gold,
                "pred": pred,
                "parse_source": src,
                "correct": pred == gold,
                "prompt_tokens": len(p_ids),
                "completion_tokens": len(g_ids),
                "eos_hit": eos_hit,
                "raw_preview": decoded[:400],
            }
            done_map[int(it["idx"])] = row
            new_rows.append({**row, "raw_text": decoded, "raw_token_ids_preview": g_ids[:32]})
        _append_jsonl(progress_jsonl, new_rows)
        ok_so_far = sum(1 for r in done_map.values() if r["correct"])
        logger.log(
            f"[eval] arm={arm_key} batch={b_idx}/{total_batches} rows={len(chunk)} "
            f"width={width} tok={tok_sum} eos={eos_hits}/{len(chunk)} wall={dt:.1f}s ({tok_sum / max(dt, 1e-6):.0f} tok/s) "
            f"cum_acc={ok_so_far}/{len(done_map)}"
        )

    rows = [done_map[int(it["idx"])] for it in sorted(items, key=lambda x: int(x["idx"]))]
    correct = sum(1 for r in rows if r["correct"])
    sources: dict[str, int] = {}
    for r in rows:
        sources[r["parse_source"]] = sources.get(r["parse_source"], 0) + 1

    out = {
        "dataset": "openai/gsm8k",
        "split": f"test[:{len(rows)}]",
        "model": model_label,
        "base_url": "direct://pytorch-batched",
        "reasoning_effort": gsm_effort,
        "gen_prefix": GEN_PREFIX,
        "max_tokens": max_tokens,
        "seed": seed,
        "n_items": len(rows),
        "correct": correct,
        "accuracy": round(correct / max(1, len(rows)), 4),
        "parse_sources": sources,
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / max(1, len(rows)), 1),
        "wall_seconds": round(time.time() - t0, 2),
        "matched_budget_protocol": (
            f"Identical max_tokens={max_tokens} and reasoning_effort={gsm_effort} across Base and Trained "
            "arms on direct left-padded batched PyTorch Inkling2Loop decode (zero HTTP timeout risk)."
        ),
        "items": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, res_bucket)
    logger.log(
        f"[eval] DONE arm={arm_key} acc={correct}/{len(rows)} ({100.0 * out['accuracy']:.2f}%) "
        f"mean_tok={out['mean_completion_tokens']} sources={sources} wall={out['wall_seconds']}s"
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Direct left-padded batched evaluator for ft-inkling ShardSpec-Guard.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_inkling_shardspec_guard"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/inkling_ss_eval"))
    ap.add_argument("--base-model", default=BASE)
    ap.add_argument("--adapter-dir-name", default="folded_r64_lora")
    ap.add_argument("--force-adapter", action="store_true", help="Always evaluate --adapter-dir-name without val switching")
    ap.add_argument("--gsm8k-items", type=int, default=200)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=1536)
    ap.add_argument("--gsm8k-reasoning-effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--flush-every", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=225)
    ap.add_argument("--gsm8k-batch-size", type=int, default=200)
    ap.add_argument("--prefill-chunk-size", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--seeds", default=SEEDS)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--gsm8k-cache", type=Path, default=None)
    ap.add_argument("--round", choices=("r1", "r2"), default="r1", help="r2: compact prompts and state-trace answers (shardspec_v2.py)")
    ap.add_argument(
        "--min-val-lift", type=float, default=None,
        help="Exit with code 2 before the long arms unless the winning adapter beats Base on val_train_seed777 by this much "
        "(r2 default 0.0625 = 2/32 tasks; r1 default: no gate)",
    )
    ap.set_defaults(**ROUND_DEFAULTS.get(ap.parse_known_args()[0].round, {}))
    args = ap.parse_args()

    t_all = time.time()
    ckpts = args.root / "out/checkpoints"
    res_bucket = args.root / "results"
    prog_bucket = res_bucket / "progress_batched"
    logs_bucket = args.root / "logs"
    for d in (res_bucket, prog_bucket, logs_bucket):
        d.mkdir(parents=True, exist_ok=True)

    logger = TeeLog(logs_bucket / "ft-inkling_eval_batched.log")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        logger.log(f"[eval_job] received signal={signum}; flushing receipts and exiting")
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    pkg = args.work_dir / "pkg"
    local_res = args.work_dir / "results"
    local_res.mkdir(exist_ok=True)
    shutil.copytree(args.root / "pkg", pkg)

    ss_dir = pkg / "warden_v2_halo/shardspec_guard"
    sys.path.insert(0, str(ss_dir))
    import eval_gsm8k_inkling as gsm_mod  # noqa: E402
    import eval_inkling_breakout as ss_mod  # noqa: E402
    if args.round == "r2":
        from shardspec_v2 import verify_v2 as verify_completion  # noqa: E402
    else:
        from verifier import verify_completion  # noqa: E402
    split_suffix = "_v2" if args.round == "r2" else ""

    # Discover available trained adapters (never mutate args.root/out/checkpoints)
    adapters_src: dict[str, Path] = {}
    adapter_dir_by_key: dict[str, str] = {}
    sft_dir = ckpts / "stage1_sft_lora"
    folded_dir = ckpts / args.adapter_dir_name
    if (sft_dir / "adapter_model.safetensors").exists():
        adapters_src["sft_only"] = sft_dir
        adapter_dir_by_key["sft_only"] = "stage1_sft_lora"
    if (folded_dir / "adapter_model.safetensors").exists():
        adapters_src["folded_final"] = folded_dir
        adapter_dir_by_key["folded_final"] = args.adapter_dir_name
    assert adapters_src, f"Missing trained adapters under {ckpts}"

    adapters_local: dict[str, Path] = {}
    for k, src in adapters_src.items():
        dst = args.work_dir / f"adapter_{k}"
        shutil.copytree(src, dst)
        adapters_local[k] = dst

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    val_tasks = ss_mod.load_tasks(ss_dir / f"val_train_seed777{split_suffix}.jsonl", None, 10, None, args.max_tasks)
    heldout_tasks = ss_mod.load_tasks(ss_dir / f"eval_heldout{split_suffix}.jsonl", None, 10, None, args.max_tasks)
    if args.round == "r2":
        fresh_tasks = ss_mod.load_tasks(ss_dir / "eval_fresh_seed999_v2.jsonl", None, 10, None, args.max_tasks)
    else:
        fresh_tasks = ss_mod.load_tasks(None, 999, 10, None, args.max_tasks)
    gsm_cache = args.gsm8k_cache or (args.work_dir / "gsm8k_cache.json")
    gsm_items = gsm_mod.fetch_gsm8k_items(args.gsm8k_items, gsm_cache) if args.gsm8k_items > 0 else []

    receipt: dict[str, Any] = {
        "eval_mode": "direct_batched_merged_decode",
        "base_model": args.base_model,
        "available_adapters": adapter_dir_by_key,
        "adapter_used": adapter_dir_by_key.get("folded_final", next(iter(adapter_dir_by_key.values()))),
        "shardspec_max_tokens": args.max_tokens,
        "gsm8k_matched_max_tokens": args.gsm8k_max_tokens,
        "gsm8k_reasoning_effort": args.gsm8k_reasoning_effort,
        "flush_every_episodes": args.flush_every,
        "batch_size": args.batch_size,
        "gsm8k_batch_size": args.gsm8k_batch_size,
        "prefill_chunk_size": args.prefill_chunk_size,
        "reasoning_effort": args.reasoning_effort,
        "gen_prefix": GEN_PREFIX,
        "round": args.round,
        "seeds": seeds,
        "arm_rc": {},
    }

    try:
        engine = DirectBatchedEngine(
            args.base_model,
            adapters_local,
            args.reasoning_effort,
            logger,
            dtype_name=args.dtype,
            prefill_chunk_size=args.prefill_chunk_size,
        )
        receipt["model_load_seconds"] = engine.load_seconds
        receipt["self_test_deltas"] = engine.self_test_deltas

        t_arms = time.time()

        def val_split(arm_key: str, label: str, adapter: str | None, out_name: str) -> dict[str, Any]:
            return run_shardspec_split(
                engine, arm_key=arm_key, model_label=label, adapter_name=adapter,
                tasks=val_tasks, seeds=[42], temperature=0.7, max_tokens=args.max_tokens,
                batch_size=args.batch_size, progress_jsonl=prog_bucket / f"{arm_key}.jsonl",
                out_json=local_res / out_name, res_bucket=res_bucket,
                verify_fn=verify_completion, summarize_fn=ss_mod.summarize, logger=logger,
            )

        def held_out_and_fresh(
            arm_key: str, label: str, adapter: str | None, progress_prefix: str, ho_json: str, fr_json: str
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            docs = run_shardspec_splits(
                engine, arm_key=arm_key, model_label=label, adapter_name=adapter,
                splits=[
                    Split("heldout", heldout_tasks, prog_bucket / f"{progress_prefix}_heldout.jsonl", local_res / ho_json),
                    Split("fresh", fresh_tasks, prog_bucket / f"{progress_prefix}_fresh.jsonl", local_res / fr_json),
                ],
                seeds=seeds, temperature=0.7, max_tokens=args.max_tokens, batch_size=args.batch_size,
                res_bucket=res_bucket, verify_fn=verify_completion, summarize_fn=ss_mod.summarize, logger=logger,
            )
            return docs["heldout"], docs["fresh"]

        # 1) val_train_seed777 (1 batch each) for Base and both adapters
        base_val = val_split("base_val", args.base_model, None, "ft-inkling_val_base.json")
        receipt["arm_rc"]["base_val"] = 0
        val_scores: dict[str, dict[str, Any]] = {
            "base": {
                "strict_pass": base_val["strict_pass"],
                "n_episodes": base_val["n_episodes"],
                "strict_pass_rate": base_val["strict_pass_rate"],
                "mean_reward": base_val["mean_reward"],
            }
        }
        for key in ("sft_only", "folded_final"):
            if key not in adapters_local:
                continue
            v_doc = val_split(f"{key}_val", key, key, f"ft-inkling_val_{key}.json")
            receipt["arm_rc"][f"{key}_val"] = 0
            val_scores[key] = {
                "adapter_dir": adapter_dir_by_key[key],
                "strict_pass": v_doc["strict_pass"],
                "n_episodes": v_doc["n_episodes"],
                "strict_pass_rate": v_doc["strict_pass_rate"],
                "mean_reward": v_doc["mean_reward"],
            }

        if args.force_adapter and "folded_final" in adapters_local:
            winner_key = "folded_final"
        elif "folded_final" in val_scores and "sft_only" in val_scores:
            f_sc = (val_scores["folded_final"]["strict_pass_rate"], val_scores["folded_final"]["mean_reward"])
            s_sc = (val_scores["sft_only"]["strict_pass_rate"], val_scores["sft_only"]["mean_reward"])
            winner_key = "sft_only" if s_sc > f_sc else "folded_final"
        else:
            winner_key = "folded_final" if "folded_final" in adapters_local else "sft_only"

        winner_dir = adapter_dir_by_key[winner_key]
        winner_lift = round(val_scores[winner_key]["strict_pass_rate"] - val_scores["base"]["strict_pass_rate"], 4)
        val_doc = {
            "source": "val_train_seed777.jsonl",
            "winner": winner_key,
            "winner_adapter_dir": winner_dir,
            "min_val_lift": args.min_val_lift,
            "winner_val_lift": winner_lift,
            "scores": val_scores,
        }
        (local_res / "ft-inkling_val_selection.json").write_text(json.dumps(val_doc, indent=2) + "\n", encoding="utf-8")
        _sync_file(local_res / "ft-inkling_val_selection.json", res_bucket)
        receipt["validation"] = val_doc
        receipt["adapter_used"] = winner_dir
        logger.log(f"[eval] val_train_seed777 winner={winner_key} ({winner_dir}) lift={winner_lift:+.4f} scores={val_scores}")

        if args.min_val_lift is not None and winner_lift < args.min_val_lift - 1e-9:
            logger.log(
                f"[eval] VAL GATE: lift {winner_lift:+.4f} < --min-val-lift {args.min_val_lift:.4f}; "
                "stopping before heldout, fresh and GSM8K"
            )
            receipt["arm_rc"]["val_gate"] = EXIT_VAL_GATE
            return EXIT_VAL_GATE

        # 2) Base then the winning adapter: heldout + fresh-999 as one queue each, and matched-budget GSM8K 200
        base_ho, base_fr = held_out_and_fresh(
            "base_heldout_fresh", args.base_model, None, "base", "ft-inkling_base_vllm_3seed.json", "ft-inkling_fresh_base_3seed.json"
        )
        receipt["arm_rc"]["base_heldout"] = 0 if base_ho["aggregate"]["total_api_errors"] == 0 else 1
        receipt["arm_rc"]["base_fresh"] = 0 if base_fr["aggregate"]["total_api_errors"] == 0 else 1

        if gsm_items:
            base_gsm = run_gsm8k_split(
                engine, arm_key="base_gsm8k", model_label=args.base_model, adapter_name=None,
                items=gsm_items, max_tokens=args.gsm8k_max_tokens, seed=42,
                batch_size=args.gsm8k_batch_size, progress_jsonl=prog_bucket / "base_gsm8k.jsonl",
                out_json=local_res / "ft-inkling_base_gsm8k_200.json", res_bucket=res_bucket,
                system_prompt=gsm_mod.GSM8K_SYSTEM_PROMPT, extract_fn=gsm_mod.extract_gsm8k_answer,
                norm_fn=gsm_mod.normalize_number, logger=logger,
                reasoning_effort=args.gsm8k_reasoning_effort,
            )
            receipt["arm_rc"]["base_gsm8k"] = 0 if base_gsm["parse_sources"].get("error", 0) == 0 else 1

        tr_ho, tr_fr = held_out_and_fresh(
            "trained_heldout_fresh", winner_key, winner_key, winner_key,
            "ft-inkling_trained_vllm_3seed.json", "ft-inkling_fresh_trained_3seed.json",
        )
        receipt["arm_rc"]["trained_heldout"] = 0 if tr_ho["aggregate"]["total_api_errors"] == 0 else 1
        receipt["arm_rc"]["trained_fresh"] = 0 if tr_fr["aggregate"]["total_api_errors"] == 0 else 1

        if gsm_items:
            tr_gsm = run_gsm8k_split(
                engine, arm_key="trained_gsm8k", model_label=winner_key, adapter_name=winner_key,
                items=gsm_items, max_tokens=args.gsm8k_max_tokens, seed=42,
                batch_size=args.gsm8k_batch_size, progress_jsonl=prog_bucket / f"{winner_key}_gsm8k.jsonl",
                out_json=local_res / "ft-inkling_trained_gsm8k_200.json", res_bucket=res_bucket,
                system_prompt=gsm_mod.GSM8K_SYSTEM_PROMPT, extract_fn=gsm_mod.extract_gsm8k_answer,
                norm_fn=gsm_mod.normalize_number, logger=logger,
                reasoning_effort=args.gsm8k_reasoning_effort,
            )
            receipt["arm_rc"]["trained_gsm8k"] = 0 if tr_gsm["parse_sources"].get("error", 0) == 0 else 1

        receipt["arms_seconds"] = round(time.time() - t_arms, 1)

        # 4) Exact paired A/B comparisons
        ab_ho = ss_mod.compare_reports(
            local_res / "ft-inkling_base_vllm_3seed.json",
            local_res / "ft-inkling_trained_vllm_3seed.json",
        )
        (local_res / "ft-inkling_ab_vllm_3seed.json").write_text(json.dumps(ab_ho, indent=2) + "\n", encoding="utf-8")
        _sync_file(local_res / "ft-inkling_ab_vllm_3seed.json", res_bucket)
        receipt["arm_rc"]["ab_heldout"] = 0

        ab_fr = ss_mod.compare_reports(
            local_res / "ft-inkling_fresh_base_3seed.json",
            local_res / "ft-inkling_fresh_trained_3seed.json",
        )
        (local_res / "ft-inkling_fresh_ab_3seed.json").write_text(json.dumps(ab_fr, indent=2) + "\n", encoding="utf-8")
        _sync_file(local_res / "ft-inkling_fresh_ab_3seed.json", res_bucket)
        receipt["arm_rc"]["ab_fresh"] = 0

        if gsm_items:
            ab_gsm = gsm_mod.compare_gsm8k(
                local_res / "ft-inkling_base_gsm8k_200.json",
                local_res / "ft-inkling_trained_gsm8k_200.json",
            )
            (local_res / "ft-inkling_gsm8k_ab.json").write_text(json.dumps(ab_gsm, indent=2) + "\n", encoding="utf-8")
            _sync_file(local_res / "ft-inkling_gsm8k_ab.json", res_bucket)
            receipt["arm_rc"]["ab_gsm8k"] = 0

        logger.log(
            f"[eval] SUMMARY heldout={ab_ho['baseline']['shardspec_guard_pass_rate']:.4f}->{ab_ho['trained']['shardspec_guard_pass_rate']:.4f} "
            f"fresh={ab_fr['baseline']['shardspec_guard_pass_rate']:.4f}->{ab_fr['trained']['shardspec_guard_pass_rate']:.4f}"
        )
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        logger.log(f"[eval_job] ERROR {receipt['error']}")
        raise
    finally:
        receipt["eval_wall_seconds"] = round(time.time() - t_all, 1)
        receipt["estimated_cost_usd"] = round(receipt["eval_wall_seconds"] * 4.99 / 3600.0, 4)
        if local_res.exists():
            shutil.copytree(local_res, res_bucket, dirs_exist_ok=True)
        (res_bucket / "eval_job_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        logger.log(f"[eval_job] finished wall={receipt['eval_wall_seconds']}s arm_rc={receipt['arm_rc']}")
        logger.close()

    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if receipt["arm_rc"] and all(rc == 0 for rc in receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
