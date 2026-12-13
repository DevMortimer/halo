#!/usr/bin/env python3
"""OpenAI-compatible / vLLM 3-seed evaluator for TemplateGuard (ft-hf).

Works against any vLLM / OpenAI-compatible server (--base-url http://127.0.0.1:8000/v1),
and supports --compare-json base.json trained.json for paired McNemar A/B summary.
Reports template_guard_mean_reward and template_guard_pass_rate.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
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
from verifier import verify_template


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def call_openai_compat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    temperature: float,
    max_tokens: int,
    seed: int | None,
    top_p: float | None = 0.8,
    top_k: int | None = 20,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None and (top_k == -1 or top_k >= 1):
        payload["top_k"] = top_k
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
            usage = data.get("usage") or {}
            return {
                "content": msg.get("content") or "",
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "error": None,
            }
        except Exception as exc:
            if attempt == 3:
                return {"content": "", "completion_tokens": 0, "error": f"{type(exc).__name__}: {str(exc)[:140]}"}
            time.sleep(1.5 * (attempt + 1))
    return {"content": "", "completion_tokens": 0, "error": "exhausted"}


def compare_receipts(base_path: Path, trained_path: Path) -> dict[str, Any]:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    tr = json.loads(trained_path.read_text(encoding="utf-8"))
    b_map = {(e["task_id"], e["seed"]): e for e in base["episodes"]}
    t_map = {(e["task_id"], e["seed"]): e for e in tr["episodes"]}
    keys = sorted(set(b_map) & set(t_map))
    n01 = sum(1 for k in keys if (not b_map[k]["passed"]) and t_map[k]["passed"])
    n10 = sum(1 for k in keys if b_map[k]["passed"] and (not t_map[k]["passed"]))
    return {
        "n_episodes": len(keys),
        "base_pass_rate": base["template_guard_pass_rate"],
        "trained_pass_rate": tr["template_guard_pass_rate"],
        "pass_rate_delta_pp": round(100.0 * (tr["template_guard_pass_rate"] - base["template_guard_pass_rate"]), 2),
        "base_mean_reward": base["template_guard_mean_reward"],
        "trained_mean_reward": tr["template_guard_mean_reward"],
        "mean_reward_delta_pp": round(100.0 * (tr["template_guard_mean_reward"] - base["template_guard_mean_reward"]), 2),
        "mcnemar_base_fail_trained_pass": n01,
        "mcnemar_base_pass_trained_fail": n10,
        "mcnemar_exact_p": mcnemar_exact_p(n01, n10),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate an OpenAI/vLLM endpoint on TemplateGuard.")
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--eval-file", "--dataset", dest="dataset", type=Path, default=PKG_DIR / "eval_heldout.jsonl")
    ap.add_argument("--fresh-seed", type=int, default=None)
    ap.add_argument("--fresh-count", type=int, default=30)
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=960)
    ap.add_argument("--max-thinking-tokens", type=int, default=8192)
    ap.add_argument("--workers", "--concurrency", dest="workers", type=int, default=16)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--output-json", "--output", dest="output", type=Path, default=None)
    ap.add_argument("--compare-json", nargs=2, type=Path, default=None)
    args = ap.parse_args()

    if args.compare_json:
        ab = compare_receipts(args.compare_json[0], args.compare_json[1])
        text = json.dumps(ab, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    if args.max_thinking_tokens < 0 or args.max_thinking_tokens > 8192 or args.max_tokens <= 0 or args.max_tokens > 8192:
        ap.error("max_tokens and max_thinking_tokens must be <= 8192")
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
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    work_items = [(task, seed) for seed in seeds for task in tasks]

    def _eval_one(item: tuple[dict[str, Any], int]) -> dict[str, Any]:
        task, seed = item
        resp = call_openai_compat(args.base_url, args.model, task["prompt"], api_key, args.temperature, args.max_tokens, seed, top_p=args.top_p, top_k=args.top_k)
        vr = verify_template(task, resp["content"])
        return {
            "task_id": task["task_id"],
            "family": task["family"],
            "seed": seed,
            "passed": vr.passed,
            "reward": vr.reward,
            "s_syntax": vr.s_syntax,
            "s_basic": vr.s_basic,
            "s_multi": vr.s_multi,
            "s_mask": vr.s_mask,
            "s_adv": vr.s_adv,
            "elapsed_ms": round(vr.elapsed_ms, 3),
            "completion_tokens": resp["completion_tokens"],
            "api_error": resp["error"],
            "failure_reasons": vr.failure_reasons[:3],
        }

    episodes: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for row in ex.map(_eval_one, work_items):
            episodes.append(row)

    n_ep = len(episodes)
    n_pass = sum(1 for e in episodes if e["passed"])
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for e in episodes:
        by_fam.setdefault(e["family"], []).append(e)
    per_family = {
        fam: {
            "n": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / len(rows), 4),
            "mean_reward": round(statistics.mean(r["reward"] for r in rows), 4),
        }
        for fam, rows in sorted(by_fam.items())
    }
    receipt = {
        "model": args.model,
        "base_url": args.base_url,
        "seeds": seeds,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "max_thinking_tokens": args.max_thinking_tokens,
        "n_tasks": len(tasks),
        "n_episodes": n_ep,
        "passed": n_pass,
        "template_guard_pass_rate": round(n_pass / max(1, n_ep), 4),
        "pass_rate_ci95": wilson_ci(n_pass, n_ep),
        "template_guard_mean_reward": round(statistics.mean(e["reward"] for e in episodes), 4) if episodes else 0.0,
        "s_syntax_mean": round(statistics.mean(e["s_syntax"] for e in episodes), 4) if episodes else 0.0,
        "s_basic_mean": round(statistics.mean(e["s_basic"] for e in episodes), 4) if episodes else 0.0,
        "s_multi_mean": round(statistics.mean(e["s_multi"] for e in episodes), 4) if episodes else 0.0,
        "s_mask_mean": round(statistics.mean(e["s_mask"] for e in episodes), 4) if episodes else 0.0,
        "s_adv_mean": round(statistics.mean(e["s_adv"] for e in episodes), 4) if episodes else 0.0,
        "mean_completion_tokens": round(statistics.mean(e["completion_tokens"] for e in episodes), 2) if episodes else 0.0,
        "verifier_median_ms": round(statistics.median(e["elapsed_ms"] for e in episodes), 3) if episodes else 0.0,
        "errors": sum(1 for e in episodes if e["api_error"] is not None),
        "wall_seconds": round(time.time() - t0, 2),
        "per_family": per_family,
        "episodes": episodes,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"[TEMPLATEGUARD] model={args.model} ep={n_ep} pass={n_pass}/{n_ep} ({100.0*receipt['template_guard_pass_rate']:.2f}%) "
        f"mean_reward={receipt['template_guard_mean_reward']:.4f} errors={receipt['errors']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
