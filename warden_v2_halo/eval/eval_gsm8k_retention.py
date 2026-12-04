#!/usr/bin/env python3
"""Honest GSM8K (openai/gsm8k test[:N]) capability retention evaluator.

Fixes channel-thought leakage and prompt-number echo bugs:
  1. Uses a symbolic prompt placeholder ("#### <integer>") with zero concrete numbers.
  2. Strips Muse-Glimmer ATEM `to=self` thought blocks (both `<|start|>assistant to=self<|message|>...`
     and `<|start_header_id|>assistant to=self<|end_header_id|>...`), Qwen/Nemotron `<think>...</think>`,
     and Gemma-4 `<|channel>thought...<channel|>` BEFORE numeric extraction.
  3. In HF backend mode, decodes with `skip_special_tokens=False` first so channel headers are preserved,
     strips thought channels, and then removes special tokens on the final assistant channel.
  4. Matches the LAST `#### <number>` in the final channel (`matches[-1]`), never the first.

Supports both `--backend vllm` (live OpenAI-compatible `vllm serve` endpoint, parallel workers)
and `--backend hf` (local Transformers + optional PEFT LoRA adapter).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Symbolic placeholder only: never include a concrete example integer such as 42 in the prompt.
GSM8K_SYSTEM_PROMPT = (
    "You are a careful math problem solver. Solve the problem step by step and write "
    "the final numeric answer on the last line in the exact format: #### <integer>"
)

_ATEM_SELF_RE = re.compile(
    r"(?:"
    r"<\|start\|>assistant\s+to=self<\|message\|>.*?(?:<\|eom\|>|<\|eot\|>|$)"
    r"|"
    r"<\|start_header_id\|>assistant\s+to=self<\|end_header_id\|>.*?(?:<\|eom\|>|<\|eot\|>|<\|eot_id\|>|$)"
    r")",
    re.DOTALL | re.IGNORECASE,
)
_ATEM_SELF_PLAIN_RE = re.compile(
    r"(?:^|\n)assistant\s+to=self\b.*?(?=<\|start\|>|<\|start_header_id\|>|\nassistant(?:\s+to=(?!self\b)\S+)?\b|$)",
    re.DOTALL | re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought.*?(?:<channel\|>|$)", re.DOTALL)
_CHANNEL_HEADER_RE = re.compile(
    r"(?:"
    r"<\|start\|>assistant(?:\s+to=\S+)?<\|message\|>"
    r"|"
    r"<\|start_header_id\|>assistant(?:\s+to=\S+)?<\|end_header_id\|>"
    r"|"
    r"<\|turn>model\b"
    r"|"
    r"<\|im_start\|>assistant\b"
    r")",
    re.IGNORECASE,
)
_SPECIAL_TOKEN_RE = re.compile(
    r"<\|(?:eot|eom|eot_id|im_end|im_start|start|end|message|return|call|endoftext|start_header_id|end_header_id|turn)\|?>"
    r"|<turn\|>|<channel\|>|<eos>|</s>|<s>|<pad>",
    re.IGNORECASE,
)

_HASH_NUM_RE = re.compile(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def build_gsm8k_messages(question: str) -> list[dict[str, str]]:
    """Build chat messages using a symbolic placeholder with no concrete example number."""
    return [
        {"role": "system", "content": GSM8K_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{question.strip()}\n\nPut the final numeric answer on the last line as: #### <integer>",
        },
    ]


def strip_thought_blocks(text: str) -> str:
    """Strip Muse-Glimmer `to=self`, `<think>`, and Gemma-4 `<|channel>thought` blocks, then special tokens."""
    cleaned = text or ""
    cleaned = _ATEM_SELF_RE.sub("", cleaned)
    cleaned = _THINK_RE.sub("", cleaned)
    cleaned = _GEMMA_THOUGHT_RE.sub("", cleaned)
    cleaned = _CHANNEL_HEADER_RE.sub("", cleaned)
    cleaned = _ATEM_SELF_PLAIN_RE.sub("", cleaned)
    cleaned = _SPECIAL_TOKEN_RE.sub("", cleaned)
    return cleaned.strip()


def decode_generated_ids(tokenizer: Any, out_ids: list[int]) -> str:
    """Decode with skip_special_tokens=False first so thought channel delimiters survive stripping."""
    raw = tokenizer.decode(out_ids, skip_special_tokens=False)
    return strip_thought_blocks(raw)


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _normalize_num(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "").replace("$", "").replace("%", "").strip()
    s = s.rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_gsm8k_gold(answer_text: str) -> float | None:
    matches = list(_HASH_NUM_RE.finditer(answer_text or ""))
    if matches:
        return _normalize_num(matches[-1].group(1))
    nums = _NUM_RE.findall(answer_text or "")
    return _normalize_num(nums[-1]) if nums else None


def extract_gsm8k_pred(text: str) -> tuple[float | None, str]:
    """Strip all thought channels first, then extract the LAST `#### <number>` match."""
    cleaned = strip_thought_blocks(text or "")
    hash_matches = list(_HASH_NUM_RE.finditer(cleaned))
    if hash_matches:
        return _normalize_num(hash_matches[-1].group(1)), "hash"
    boxed_matches = list(_BOXED_RE.finditer(cleaned))
    if boxed_matches:
        inner_nums = _NUM_RE.findall(boxed_matches[-1].group(1))
        if inner_nums:
            return _normalize_num(inner_nums[-1]), "boxed"
    nums = _NUM_RE.findall(cleaned)
    if nums:
        return _normalize_num(nums[-1]), "last_num"
    return None, "none"


def is_numeric_match(pred: float | None, gold: float | None) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= 1e-5 * max(1.0, abs(gold))


def load_gsm8k_items(n_items: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n_items}]")
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        q = str(row["question"]).strip()
        a = str(row["answer"]).strip()
        items.append({"idx": idx, "question": q, "gold": extract_gsm8k_gold(a)})
    return items


def _normalize_v1_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    return clean if clean.endswith("/v1") else f"{clean}/v1"


def _call_vllm_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    api_key: str,
    preserve_special_tokens: bool,
    disable_thinking: bool = False,
    timeout: float = 120.0,
    retries: int = 4,
) -> tuple[str, int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
    }
    if preserve_special_tokens:
        payload["skip_special_tokens"] = False
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode("utf-8")
    url = f"{_normalize_v1_url(base_url)}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            choice = (doc.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            usage = doc.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            return str(content), comp_toks
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(8.0, 1.0 * (2**attempt)))
    raise RuntimeError(f"vLLM GSM8K request failed after {retries} attempts: {last_err}")


def evaluate_gsm8k_vllm(
    items: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    workers: int,
    max_tokens: int,
    temperature: float,
    seed: int,
    api_key: str,
    preserve_special_tokens: bool,
    label: str,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    results_by_idx: dict[int, tuple[bool, str, int]] = {}

    def _run_one(item: dict[str, Any]) -> tuple[int, bool, str, int]:
        msgs = build_gsm8k_messages(item["question"])
        text, comp_toks = _call_vllm_chat(
            base_url,
            model,
            msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            api_key=api_key,
            preserve_special_tokens=preserve_special_tokens,
            disable_thinking=disable_thinking,
        )
        pred, src = extract_gsm8k_pred(text)
        return item["idx"], is_numeric_match(pred, item["gold"]), src, comp_toks

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_run_one, it) for it in items]
        for fut in concurrent.futures.as_completed(futs):
            idx, ok, src, comp_toks = fut.result()
            results_by_idx[idx] = (ok, src, comp_toks)

    parse_sources: dict[str, int] = {"hash": 0, "boxed": 0, "last_num": 0, "none": 0}
    correct_flags: list[bool] = []
    total_tokens = 0
    for it in items:
        ok, src, comp_toks = results_by_idx[it["idx"]]
        correct_flags.append(ok)
        parse_sources[src] = parse_sources.get(src, 0) + 1
        total_tokens += comp_toks

    wall = round(time.time() - t0, 1)
    n = len(items)
    corr = sum(1 for x in correct_flags if x)
    acc = round(corr / max(1, n), 4)
    print(
        f"[gsm8k:{label}] {corr}/{n} ({100.0 * acc:.2f}%) | mean_toks={total_tokens / max(1, n):.1f} | "
        f"sources={parse_sources} | wall={wall}s",
        file=sys.stderr,
        flush=True,
    )
    return {
        "label": label,
        "model": model,
        "backend": "vllm",
        "n_items": n,
        "correct": corr,
        "accuracy": acc,
        "ci95": _wilson_ci(corr, n),
        "mean_completion_tokens": round(total_tokens / max(1, n), 1),
        "parse_sources": parse_sources,
        "wall_seconds": wall,
        "correct_flags": correct_flags,
    }


def evaluate_gsm8k_hf(
    items: list[dict[str, Any]],
    *,
    model_id: str,
    adapter_dir: Path | None,
    batch_size: int,
    max_tokens: int,
    label: str,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    eos_id = tokenizer.eos_token_id
    eos_set = set(eos_id) if isinstance(eos_id, list) else ({int(eos_id)} if eos_id is not None else set())

    correct_flags: list[bool] = []
    parse_sources: dict[str, int] = {"hash": 0, "boxed": 0, "last_num": 0, "none": 0}
    total_tokens = 0
    for start in range(0, len(items), max(1, batch_size)):
        batch = items[start : start + max(1, batch_size)]
        prompts = [
            tokenizer.apply_chat_template(
                build_gsm8k_messages(it["question"]),
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
        for bi, _it in enumerate(batch):
            out_ids = [int(t) for t in gen[bi][in_len:].tolist()]
            while out_ids and (out_ids[-1] == pad_id or out_ids[-1] in eos_set):
                out_ids.pop()
            total_tokens += len(out_ids)
            cleaned = decode_generated_ids(tokenizer, out_ids)
            pred, src = extract_gsm8k_pred(cleaned)
            parse_sources[src] = parse_sources.get(src, 0) + 1
            correct_flags.append(is_numeric_match(pred, _it["gold"]))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wall = round(time.time() - t0, 1)
    n = len(items)
    corr = sum(1 for x in correct_flags if x)
    acc = round(corr / max(1, n), 4)
    print(
        f"[gsm8k:{label}] {corr}/{n} ({100.0 * acc:.2f}%) | mean_toks={total_tokens / max(1, n):.1f} | "
        f"sources={parse_sources} | wall={wall}s",
        file=sys.stderr,
        flush=True,
    )
    return {
        "label": label,
        "model": model_id,
        "adapter": str(adapter_dir) if adapter_dir else None,
        "backend": "hf",
        "n_items": n,
        "correct": corr,
        "accuracy": acc,
        "ci95": _wilson_ci(corr, n),
        "mean_completion_tokens": round(total_tokens / max(1, n), 1),
        "parse_sources": parse_sources,
        "wall_seconds": wall,
        "correct_flags": correct_flags,
    }


def compute_retention_comparison(base: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    bf = list(base.get("correct_flags") or [])
    tf = list(trained.get("correct_flags") or [])
    both_correct = sum(1 for b, t in zip(bf, tf) if b and t)
    base_only = sum(1 for b, t in zip(bf, tf) if b and not t)
    trained_only = sum(1 for b, t in zip(bf, tf) if not b and t)
    both_wrong = sum(1 for b, t in zip(bf, tf) if not b and not t)
    b_acc = float(base["accuracy"])
    t_acc = float(trained["accuracy"])
    return {
        "delta_accuracy": round(t_acc - b_acc, 4),
        "delta_correct": int(trained["correct"]) - int(base["correct"]),
        "retained_ratio": round(t_acc / b_acc, 4) if b_acc > 0 else None,
        "contingency": {
            "both_correct": both_correct,
            "base_only": base_only,
            "trained_only": trained_only,
            "both_wrong": both_wrong,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Honest GSM8K capability retention evaluator.")
    parser.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    parser.add_argument("--model", required=True, help="Served model name (vllm) or HF model id/path (hf).")
    parser.add_argument("--adapter", default=None, help="Served adapter name (vllm) or LoRA dir (hf).")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VLLM_SERVER_URL", "").strip() or "http://127.0.0.1:8000/v1",
        help="vLLM OpenAI-compatible base URL.",
    )
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--n-items", type=int, default=200)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preserve-special-tokens", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--compare-baseline-json", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    items = load_gsm8k_items(args.n_items)
    if args.backend == "vllm":
        served = args.adapter or args.model
        api_key = os.environ.get(args.api_key_env, "").strip() or "EMPTY"
        res = evaluate_gsm8k_vllm(
            items,
            base_url=args.base_url,
            model=served,
            workers=args.workers,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            api_key=api_key,
            preserve_special_tokens=args.preserve_special_tokens,
            label=args.label,
            disable_thinking=args.disable_thinking,
        )
    else:
        res = evaluate_gsm8k_hf(
            items,
            model_id=args.model,
            adapter_dir=Path(args.adapter) if args.adapter else None,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            label=args.label,
        )

    report: dict[str, Any] = {
        "dataset": "openai/gsm8k",
        "split": f"test[:{len(items)}]",
        "parser_version": "honest_v2_atem_last_hash",
        "result": res,
    }
    if args.compare_baseline_json and args.compare_baseline_json.is_file():
        base_doc = json.loads(args.compare_baseline_json.read_text(encoding="utf-8"))
        base_res = base_doc.get("result", base_doc.get("base", base_doc))
        report["comparison_vs_baseline"] = compute_retention_comparison(base_res, res)

    text = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
