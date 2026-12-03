#!/usr/bin/env python3
"""OpenAI-compatible transformers + PEFT FastAPI fallback server for run_vllm_and_eval.sh.

Used automatically when VLLM_SERVER_URL is unset and `vllm` is absent on PATH
(for example inside the Halo hopper-1.3.0 training container). Accepts vLLM-shaped
CLI flags, serves both the base model and an optional --lora-modules adapter via
PEFT, and exposes /health, /v1/models, and /v1/chat/completions.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_MISTRAL_TOOL_RE = re.compile(r"\[TOOL_CALLS\]\s*(\[.*\])", re.DOTALL)


def _make_tool_call(name: str, arguments: Any) -> dict[str, Any]:
    args_str = arguments if isinstance(arguments, str) else json.dumps(arguments or {})
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {"name": str(name), "arguments": args_str},
    }


def parse_assistant_output(text: str) -> dict[str, Any]:
    """Parse reasoning blocks and common tool-call formats into an OpenAI message dict."""
    reasoning_parts = [m.strip() for m in _THINK_RE.findall(text) if m.strip()]
    cleaned = _THINK_RE.sub("", text).strip()

    tool_calls: list[dict[str, Any]] = []

    def _consume_tag(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return match.group(0)
        if isinstance(obj, dict) and "name" in obj:
            tool_calls.append(_make_tool_call(obj["name"], obj.get("arguments", obj.get("args", {}))))
            return ""
        return match.group(0)

    cleaned = _TOOL_CALL_TAG_RE.sub(_consume_tag, cleaned).strip()

    if not tool_calls:
        mistral_match = _MISTRAL_TOOL_RE.search(cleaned)
        if mistral_match:
            try:
                parsed = json.loads(mistral_match.group(1))
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and "name" in item:
                        tool_calls.append(
                            _make_tool_call(item["name"], item.get("arguments", item.get("args", {})))
                        )
                if tool_calls:
                    cleaned = (cleaned[: mistral_match.start()] + cleaned[mistral_match.end() :]).strip()

    message: dict[str, Any] = {"role": "assistant", "content": cleaned or (None if tool_calls else "")}
    if reasoning_parts:
        message["reasoning_content"] = "\n".join(reasoning_parts)
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for chunk in content:
                if isinstance(chunk, dict) and "text" in chunk:
                    parts.append(str(chunk["text"]))
                else:
                    parts.append(str(chunk))
            content = "\n".join(parts)
        item: dict[str, Any] = {"role": role, "content": "" if content is None else str(content)}
        if msg.get("tool_calls"):
            item["tool_calls"] = msg["tool_calls"]
        if msg.get("tool_call_id"):
            item["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name"):
            item["name"] = msg["name"]
        normalized.append(item)
    return normalized


class TransformersEngine:
    """Thread-safe transformers + optional PEFT inference engine."""

    def __init__(
        self,
        model_id: str,
        *,
        adapter_name: str | None = None,
        adapter_path: str | None = None,
        trust_remote_code: bool = False,
        chat_template_path: str | None = None,
        max_model_len: int = 12288,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.model_id = model_id
        self.adapter_name = adapter_name
        self.max_model_len = max_model_len
        self._lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if chat_template_path and Path(chat_template_path).is_file():
            self.tokenizer.chat_template = Path(chat_template_path).read_text(encoding="utf-8")
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "torch_dtype": dtype,
        }
        if self.device == "cuda":
            load_kwargs["device_map"] = "auto"

        base_model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        base_model.eval()
        self.peft_model = None
        if adapter_name and adapter_path:
            from peft import PeftModel

            self.peft_model = PeftModel.from_pretrained(base_model, adapter_path, adapter_name=adapter_name)
            self.peft_model.eval()
            self.model = self.peft_model
        else:
            self.model = base_model

    def _render_prompt(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        norm = _normalize_messages(messages)
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if tools:
                kwargs["tools"] = tools
            try:
                return str(self.tokenizer.apply_chat_template(norm, **kwargs))
            except TypeError:
                kwargs.pop("tools", None)
                return str(self.tokenizer.apply_chat_template(norm, **kwargs))
        lines = [f"{m['role']}: {m['content']}" for m in norm]
        lines.append("assistant:")
        return "\n".join(lines)

    def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        torch = self._torch
        prompt = self._render_prompt(messages, tools)
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=self.max_model_len)
        prompt_len = int(encoded["input_ids"].shape[1])
        use_adapter = bool(self.peft_model is not None and model == self.adapter_name)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max(1, min(int(max_tokens or 1024), 4096)),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": bool(temperature and temperature > 0.0),
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = float(temperature)

        # Serialize generation so concurrent workers cannot race on PEFT disable_adapter() state.
        with self._lock:
            if seed is not None:
                torch.manual_seed(int(seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seed))
            target_device = next(self.model.parameters()).device
            inputs = {k: v.to(target_device) for k, v in encoded.items()}
            ctx = (
                self.peft_model.disable_adapter()
                if (self.peft_model is not None and not use_adapter)
                else contextlib.nullcontext()
            )
            with torch.inference_mode(), ctx:
                out_ids = self.model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0, prompt_len:].tolist()
        decoded = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        message = parse_assistant_output(decoded)
        finish = "tool_calls" if message.get("tool_calls") else ("length" if len(new_ids) >= gen_kwargs["max_new_tokens"] else "stop")
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(new_ids),
                "total_tokens": prompt_len + len(new_ids),
            },
        }


def build_app(engine: Any, served_models: list[str]) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="Warden-Omen v2 HF Fallback Server")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in served_models]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        body = await request.json()
        model = str(body.get("model") or served_models[0])
        if model not in served_models:
            return JSONResponse({"error": {"message": f"unknown model {model}"}}, status_code=404)
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or 1024
        temperature = float(body.get("temperature") or 0.0)
        seed = body.get("seed")
        try:
            resp = engine.generate(
                model=model,
                messages=body.get("messages") or [],
                tools=body.get("tools"),
                max_tokens=int(max_tokens),
                temperature=temperature,
                seed=int(seed) if seed is not None else None,
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": {"message": repr(exc)[:400]}}, status_code=500)
        return JSONResponse(resp)

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="OpenAI-compatible transformers+peft fallback server.")
    ap.add_argument("model", help="Base model repo ID or local path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--enable-lora", action="store_true")
    ap.add_argument("--max-lora-rank", type=int, default=128)
    ap.add_argument("--lora-modules", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--chat-template", default=None)
    ap.add_argument("--max-model-len", type=int, default=12288)
    args, _ = ap.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    args = parse_args(argv)
    adapters = dict(m.split("=", 1) for m in args.lora_modules if "=" in m) if args.enable_lora else {}
    if len(adapters) > 1:
        raise SystemExit("hf_openai_fallback_server supports at most one LoRA adapter")
    adapter_name, adapter_path = next(iter(adapters.items()), (None, None))
    engine = TransformersEngine(
        args.model,
        adapter_name=adapter_name,
        adapter_path=adapter_path,
        trust_remote_code=args.trust_remote_code,
        chat_template_path=args.chat_template,
        max_model_len=args.max_model_len,
    )
    served = [args.model] + ([adapter_name] if adapter_name else [])
    uvicorn.run(build_app(engine, served), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
