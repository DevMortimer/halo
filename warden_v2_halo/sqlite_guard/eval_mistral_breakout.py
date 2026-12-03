#!/usr/bin/env python3
"""vLLM and OpenAI-compatible evaluator for SQLite-Guard (ft-mistral breakout).

Works identically against:
  - local `vllm serve` (e.g. --base-url http://127.0.0.1:8000/v1 --model mistralai/Ministral-3-8B-Instruct-2512-BF16)
  - Mistral API (--base-url https://api.mistral.ai/v1 --model ministral-8b-2512 --api-key-env MISTRAL_API_KEY)
  - OpenRouter (--base-url https://openrouter.ai/api/v1 --model mistralai/ministral-8b-2512 --api-key-env OPENROUTER_API_KEY)

Supports evaluating eval_heldout.jsonl (150 tasks) AND dynamically generated --fresh-seed unseen-family sets.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))

from families_fresh import FRESH_GENERATORS
from generator import generate_split
from verifier import verify_migration


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def call_openai_compat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    temperature: float,
    max_tokens: int,
    seed: int | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = seed
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            return {"content": msg.get("content") or "", "usage": data.get("usage", {}), "error": None}
        except Exception as exc:
            if attempt == 3:
                return {"content": "", "usage": {}, "error": f"{type(exc).__name__}: {str(exc)[:140]}"}
            time.sleep(1.5 * (attempt + 1))
    return {"content": "", "usage": {}, "error": "exhausted"}


def evaluate_tasks(
    tasks: list[dict[str, Any]],
    base_url: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    seed: int | None,
) -> dict[str, Any]:
    t0 = time.time()

    def _run_one(task: dict[str, Any]) -> dict[str, Any]:
        resp = call_openai_compat(base_url, model, task["prompt"], api_key, temperature, max_tokens, seed)
        vres = verify_migration(task, resp["content"])
        return {
            "task_id": task["task_id"],
            "family": task["family"],
            "passed": vres.passed,
            "reward": vres.reward,
            "s_exec": vres.s_exec,
            "s_schema": vres.s_schema,
            "s_backfill": vres.s_backfill,
            "s_valid": vres.s_valid,
            "s_adversarial": vres.s_adversarial,
            "elapsed_ms": round(vres.elapsed_ms, 3),
            "failure_reasons": vres.failure_reasons[:4],
            "api_error": resp["error"],
            "usage": resp["usage"],
        }

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for row in ex.map(_run_one, tasks):
            results.append(row)

    wall = round(time.time() - t0, 2)
    n_pass = sum(1 for r in results if r["passed"])
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_fam.setdefault(r["family"], []).append(r)

    per_family = {
        fam: {
            "n": len(frows),
            "passed": sum(1 for r in frows if r["passed"]),
            "pass_rate": round(sum(1 for r in frows if r["passed"]) / len(frows), 4),
            "mean_reward": round(statistics.mean(r["reward"] for r in frows), 4),
        }
        for fam, frows in sorted(by_fam.items())
    }

    return {
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "seed": seed,
        "n_tasks": len(results),
        "passed": n_pass,
        "pass_rate": round(n_pass / max(1, len(results)), 4),
        "mean_reward": round(statistics.mean(r["reward"] for r in results), 4) if results else 0.0,
        "verifier_median_ms": round(statistics.median(r["elapsed_ms"] for r in results), 3) if results else 0.0,
        "wall_seconds": wall,
        "per_family": per_family,
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a vLLM/OpenAI-compatible endpoint on SQLite-Guard.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--dataset", type=Path, default=PKG_DIR / "eval_heldout.jsonl")
    ap.add_argument("--fresh-seed", type=int, default=None, help="If set, generate unseen fresh-seed family tasks.")
    ap.add_argument("--fresh-count", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1800)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.fresh_seed is not None:
        tasks = generate_split(
            FRESH_GENERATORS,
            total_count=args.fresh_count,
            split_name=f"fresh_s{args.fresh_seed}",
            seed=args.fresh_seed,
            idx_offset=args.fresh_seed * 100,
        )
    else:
        tasks = load_jsonl(args.dataset)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    receipt = evaluate_tasks(
        tasks=tasks,
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(
        f"[EVAL] model={args.model} n={receipt['n_tasks']} "
        f"pass={receipt['passed']}/{receipt['n_tasks']} ({100.0*receipt['pass_rate']:.1f}%) "
        f"mean_reward={receipt['mean_reward']:.4f} verify_med={receipt['verifier_median_ms']}ms wall={receipt['wall_seconds']}s"
    )
    for fam, st in receipt["per_family"].items():
        print(f"  {fam:34s}: {st['passed']}/{st['n']} ({100.0*st['pass_rate']:5.1f}%) rew={st['mean_reward']:.3f}")


if __name__ == "__main__":
    main()
