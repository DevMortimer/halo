#!/usr/bin/env python3
"""Fixed GSM8K capability-retention evaluator for Gemma-4-26B-A4B (eliminates 48.5% thought truncation)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import strip_thought_blocks
from eval_gemma_breakout import load_dotenv

GSM8K_SYSTEM_PROMPT = (
    "You are a careful math problem solver. Solve the problem concisely step by step and write "
    "the final numeric answer on the last line in the exact format: #### <number>"
)

_HASH_RE = re.compile(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{\s*\$?\s*(-?[\d,]+(?:\.\d+)?)\s*\}")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def normalize_number(raw: str) -> str:
    s = raw.replace(",", "").strip()
    try:
        v = float(s)
        if v == int(v):
            return str(int(v))
        return f"{v:.6f}".rstrip("0").rstrip(".")
    except Exception:
        return s


def extract_gsm8k_answer(text: str) -> tuple[str | None, str]:
    clean = strip_thought_blocks(text)
    if not clean:
        return None, "none"
    m = _HASH_RE.findall(clean)
    if m:
        return normalize_number(m[-1]), "hash"
    m = _BOXED_RE.findall(clean)
    if m:
        return normalize_number(m[-1]), "boxed"
    m = _NUM_RE.findall(clean)
    if m:
        return normalize_number(m[-1]), "last_num"
    return None, "none"


def fetch_gsm8k_items(n_items: int, cache_path: Path | None = None) -> list[dict[str, Any]]:
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) >= n_items:
            return cached[:n_items]
    items: list[dict[str, Any]] = []
    offset = 0
    while len(items) < n_items:
        length = min(100, n_items - len(items))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openai/gsm8k&config=main&split=test&offset={offset}&length={length}"
        )
        with urllib.request.urlopen(url, timeout=25) as r:
            data = json.loads(r.read().decode("utf-8"))
        for row in data["rows"]:
            items.append(
                {
                    "idx": int(row["row_idx"]),
                    "question": row["row"]["question"],
                    "gold": normalize_number(row["row"]["answer"].split("####")[-1]),
                }
            )
        offset += length
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return items[:n_items]


def eval_one(
    item: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str | None,
    disable_thinking: bool,
    max_tokens: int,
    timeout: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": GSM8K_SYSTEM_PROMPT},
            {"role": "user", "content": item["question"]},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {"Content-Type": "application/json", "User-Agent": "curl/8.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(payload).encode("utf-8")

    last_err = ""
    for attempt in range(3):
        try:
            req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"].get("content") or ""
            pred, src = extract_gsm8k_answer(content)
            gold = normalize_number(item["gold"])
            usage = data.get("usage") or {}
            return {
                "idx": item["idx"],
                "gold": gold,
                "pred": pred,
                "parse_source": src,
                "correct": pred == gold,
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "cost_usd": float(usage.get("cost", 0.0) or 0.0),
                "provider": data.get("provider"),
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))

    return {
        "idx": item["idx"],
        "gold": item["gold"],
        "pred": None,
        "parse_source": "error",
        "correct": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
        "error": last_err,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Gemma-4 non-thinking GSM8K capability verification.")
    ap.add_argument("--n-items", type=int, default=30)
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--dotenv", type=Path, default=Path(".env"))
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dotenv = load_dotenv(args.dotenv)
    api_key = os.environ.get(args.api_key_env) or dotenv.get(args.api_key_env, "")
    items = fetch_gsm8k_items(args.n_items, args.cache)
    effort = None if args.reasoning_effort == "default" else args.reasoning_effort

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        rows = list(
            ex.map(
                lambda it: eval_one(
                    it,
                    args.base_url,
                    api_key,
                    args.model,
                    effort,
                    args.disable_thinking,
                    args.max_tokens,
                    args.timeout,
                ),
                items,
            )
        )
    rows.sort(key=lambda r: r["idx"])
    correct = sum(1 for r in rows if r["correct"])
    sources: dict[str, int] = {}
    for r in rows:
        sources[r["parse_source"]] = sources.get(r["parse_source"], 0) + 1

    out = {
        "dataset": "openai/gsm8k",
        "split": f"test[:{len(rows)}]",
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": effort,
        "disable_thinking": args.disable_thinking,
        "n_items": len(rows),
        "correct": correct,
        "accuracy": round(correct / max(1, len(rows)), 4),
        "parse_sources": sources,
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / max(1, len(rows)), 1),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
        "wall_seconds": round(time.time() - t0, 2),
        "root_cause_fix": (
            "Disables Gemma-4 thought-channel truncation (reasoning.effort=none / enable_thinking=False) "
            "and extracts the final #### number after stripping any thought tags, fixing the modal_ft_14of14 "
            "48.5% (91/200 parse_sources=none) anomaly."
        ),
        "items": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=2))


if __name__ == "__main__":
    main()
