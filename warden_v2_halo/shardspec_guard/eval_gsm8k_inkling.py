#!/usr/bin/env python3
"""Matched-token-budget GSM8K capability-retention evaluator for thinkingmachines/Inkling-2-Mini.

Eliminates the old 512 vs 1024 max_tokens mismatch that caused -5.50 points (98.5% -> 93.0%) artificial
truncation on ft-inkling by enforcing identical max_tokens (default 1536) and reasoning_effort across
Base and Trained arms on the same hf_inkling_server.py process, with paired comparison verification
and zero HuggingFace `datasets` package dependency (fetches via HTTPS datasets-server with retries).
"""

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
from eval_inkling_breakout import load_dotenv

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
        data = None
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=25) as r:
                    data = json.loads(r.read().decode("utf-8"))
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(min(8.0, 1.0 * (2 ** attempt)))
        if data is None:
            raise RuntimeError(f"Failed to fetch GSM8K rows at offset={offset}: {last_exc}")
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
    max_tokens: int,
    seed: int,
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
        "seed": seed,
    }
    if reasoning_effort is not None:
        if "127.0.0.1" in base_url or "localhost" in base_url:
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["reasoning"] = {"effort": reasoning_effort}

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
        "error": last_err,
    }


def compare_gsm8k(base_path: Path, trained_path: Path) -> dict[str, Any]:
    b = json.loads(base_path.read_text(encoding="utf-8"))
    t = json.loads(trained_path.read_text(encoding="utf-8"))
    assert int(b["max_tokens"]) == int(t["max_tokens"]), (
        f"Matched-token-budget invariant violated: base max_tokens={b['max_tokens']} != trained max_tokens={t['max_tokens']}"
    )
    assert int(b["n_items"]) == int(t["n_items"]), "GSM8K item count mismatch between arms"
    b_map = {int(r["idx"]): bool(r["correct"]) for r in b["items"]}
    t_map = {int(r["idx"]): bool(r["correct"]) for r in t["items"]}
    keys = sorted(set(b_map) & set(t_map))
    both_ok = sum(1 for k in keys if b_map[k] and t_map[k])
    base_only = sum(1 for k in keys if b_map[k] and not t_map[k])
    tr_only = sum(1 for k in keys if not b_map[k] and t_map[k])
    both_bad = sum(1 for k in keys if not b_map[k] and not t_map[k])
    return {
        "matched_max_tokens": int(b["max_tokens"]),
        "n_items": len(keys),
        "base_accuracy": b["accuracy"],
        "trained_accuracy": t["accuracy"],
        "delta_accuracy": round(t["accuracy"] - b["accuracy"], 4),
        "retained_ratio": round(t["accuracy"] / max(1e-9, b["accuracy"]), 4),
        "contingency": {
            "both_correct": both_ok,
            "base_only": base_only,
            "trained_only": tr_only,
            "both_wrong": both_bad,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Matched-budget GSM8K evaluator for Inkling-2-Mini.")
    ap.add_argument("--compare-json", nargs=2, type=Path, default=None)
    ap.add_argument("--n-items", type=int, default=200)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--dotenv", type=Path, default=Path(".env"))
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out", "--output-json", dest="out", type=Path, required=True)
    args = ap.parse_args()

    if args.compare_json is not None:
        cmp_doc = compare_gsm8k(args.compare_json[0], args.compare_json[1])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(cmp_doc, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(cmp_doc, indent=2))
        return 0

    dotenv = load_dotenv(args.dotenv)
    api_key = "" if ("127.0.0.1" in args.base_url or "localhost" in args.base_url) else (os.environ.get(args.api_key_env) or dotenv.get(args.api_key_env, ""))
    items = fetch_gsm8k_items(args.n_items, args.cache)
    effort = None if args.reasoning_effort == "default" else args.reasoning_effort

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(
            ex.map(
                lambda it: eval_one(
                    it, args.base_url, api_key, args.model, effort, args.max_tokens, args.seed, args.timeout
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
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "n_items": len(rows),
        "correct": correct,
        "accuracy": round(correct / max(1, len(rows)), 4),
        "parse_sources": sources,
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / max(1, len(rows)), 1),
        "wall_seconds": round(time.time() - t0, 2),
        "matched_budget_protocol": (
            f"Identical max_tokens={args.max_tokens} and reasoning_effort={effort} across Base and Trained "
            "arms on the same hf_inkling_server.py process (eliminating the prior 512 vs 1024 -5.50 points truncation bias)."
        ),
        "items": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
