#!/usr/bin/env python3
"""Multi-seed vLLM/OpenAI-compatible evaluator and A/B comparator for SQLite-Guard (ft-mistral).

Supports single-seed and multi-seed evaluation (--seeds 42,137,2026), dynamic --fresh-seed unseen-family
generation, VLLM_SERVER_URL auto-detection, and paired statistical A/B comparison (--compare-json).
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
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from families_fresh import FRESH_GENERATORS
from generator import generate_split
from verifier import verify_migration


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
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
    seed: int | None = None,
    top_p: float | None = 1.0,
    top_k: int | None = None,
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
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            return {"content": msg.get("content") or "", "usage": data.get("usage", {}), "error": None}
        except Exception as exc:
            if attempt == 3:
                return {"content": "", "usage": {}, "error": f"{type(exc).__name__}: {str(exc)[:140]}"}
            time.sleep(1.5 * (attempt + 1))
    return {"content": "", "usage": {}, "error": "exhausted"}


def evaluate_seeds(
    tasks: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    workers: int,
    seeds: list[int],
    include_episodes: bool = True,
    top_p: float | None = 1.0,
    top_k: int | None = None,
    max_thinking_tokens: int = 8192,
) -> dict[str, Any]:
    t0 = time.time()
    work_items = [(seed, task) for seed in seeds for task in tasks]

    def _run_one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        seed, task = item
        resp = call_openai_compat(base_url, model, task["prompt"], api_key, temperature, max_tokens, seed, top_p=top_p, top_k=top_k)
        vres = verify_migration(task, resp["content"])
        return {
            "seed": seed,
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

    episodes: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for row in ex.map(_run_one, work_items):
            episodes.append(row)

    wall = round(time.time() - t0, 2)
    n_total = len(episodes)
    n_pass = sum(1 for r in episodes if r["passed"])
    api_errors = sum(1 for r in episodes if r["api_error"])
    pass_rate = round(n_pass / max(1, n_total), 4)
    mean_reward = round(statistics.mean(r["reward"] for r in episodes), 4) if episodes else 0.0
    comp_tokens = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in episodes]

    per_seed: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        srows = [r for r in episodes if r["seed"] == seed]
        spass = sum(1 for r in srows if r["passed"])
        per_seed[str(seed)] = {
            "n_tasks": len(srows),
            "passed": spass,
            "sqlite_guard_pass_rate": round(spass / max(1, len(srows)), 4),
            "mean_reward": round(statistics.mean(r["reward"] for r in srows), 4) if srows else 0.0,
            "api_errors": sum(1 for r in srows if r["api_error"]),
        }

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in episodes:
        by_fam.setdefault(r["family"], []).append(r)
    per_family = {
        fam: {
            "n_episodes": len(frows),
            "passed": sum(1 for r in frows if r["passed"]),
            "sqlite_guard_pass_rate": round(sum(1 for r in frows if r["passed"]) / len(frows), 4),
            "mean_reward": round(statistics.mean(r["reward"] for r in frows), 4),
        }
        for fam, frows in sorted(by_fam.items())
    }

    report: dict[str, Any] = {
        "suite": "sqlite_guard",
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "max_thinking_tokens": max_thinking_tokens,
        "seeds": seeds,
        "n_tasks_per_seed": len(tasks),
        "n_episodes": n_total,
        "aggregate": {
            "sqlite_guard_pass_rate": pass_rate,
            "pass_rate": pass_rate,
            "passed": n_pass,
            "n_episodes": n_total,
            "pass_rate_ci95": wilson_ci95(n_pass, n_total),
            "sqlite_guard_mean_reward": mean_reward,
            "mean_reward": mean_reward,
            "s_exec_mean": round(statistics.mean(r["s_exec"] for r in episodes), 4) if episodes else 0.0,
            "s_schema_mean": round(statistics.mean(r["s_schema"] for r in episodes), 4) if episodes else 0.0,
            "s_backfill_mean": round(statistics.mean(r["s_backfill"] for r in episodes), 4) if episodes else 0.0,
            "s_valid_mean": round(statistics.mean(r["s_valid"] for r in episodes), 4) if episodes else 0.0,
            "s_adversarial_mean": round(statistics.mean(r["s_adversarial"] for r in episodes), 4) if episodes else 0.0,
            "verifier_median_ms": round(statistics.median(r["elapsed_ms"] for r in episodes), 3) if episodes else 0.0,
            "mean_completion_tokens": round(statistics.mean(comp_tokens), 1) if comp_tokens else 0.0,
            "total_api_errors": api_errors,
            "wall_seconds": wall,
        },
        "per_seed": per_seed,
        "per_family": per_family,
    }
    if include_episodes:
        report["episodes"] = episodes
    return report


def compare_reports(base_path: Path, trained_path: Path) -> dict[str, Any]:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    trained = json.loads(trained_path.read_text(encoding="utf-8"))
    b_agg = base["aggregate"]
    t_agg = trained["aggregate"]

    b_eps = {(e["seed"], e["task_id"]): e for e in base.get("episodes", [])}
    t_eps = {(e["seed"], e["task_id"]): e for e in trained.get("episodes", [])}
    common = sorted(set(b_eps) & set(t_eps))
    n11 = n10 = n01 = n00 = 0
    rew_diffs: list[float] = []
    for k in common:
        bp, tp = bool(b_eps[k]["passed"]), bool(t_eps[k]["passed"])
        if bp and tp:
            n11 += 1
        elif bp and not tp:
            n10 += 1
        elif not bp and tp:
            n01 += 1
        else:
            n00 += 1
        rew_diffs.append(float(t_eps[k]["reward"]) - float(b_eps[k]["reward"]))

    p_val = mcnemar_exact_p(n01, n10)
    per_seed_cmp = {}
    for seed in sorted(set(base.get("per_seed", {})) & set(trained.get("per_seed", {}))):
        bs = base["per_seed"][seed]
        ts = trained["per_seed"][seed]
        per_seed_cmp[seed] = {
            "base_pass_rate": bs["sqlite_guard_pass_rate"],
            "trained_pass_rate": ts["sqlite_guard_pass_rate"],
            "delta_pass_rate": round(ts["sqlite_guard_pass_rate"] - bs["sqlite_guard_pass_rate"], 4),
            "base_mean_reward": bs["mean_reward"],
            "trained_mean_reward": ts["mean_reward"],
            "delta_mean_reward": round(ts["mean_reward"] - bs["mean_reward"], 4),
        }

    per_family_cmp = {}
    for fam in sorted(set(base.get("per_family", {})) & set(trained.get("per_family", {}))):
        bf = base["per_family"][fam]
        tf = trained["per_family"][fam]
        per_family_cmp[fam] = {
            "n_episodes": bf["n_episodes"],
            "base_pass_rate": bf["sqlite_guard_pass_rate"],
            "trained_pass_rate": tf["sqlite_guard_pass_rate"],
            "delta_pass_rate": round(tf["sqlite_guard_pass_rate"] - bf["sqlite_guard_pass_rate"], 4),
            "base_mean_reward": bf["mean_reward"],
            "trained_mean_reward": tf["mean_reward"],
            "delta_mean_reward": round(tf["mean_reward"] - bf["mean_reward"], 4),
        }

    return {
        "suite": "sqlite_guard",
        "metric": "sqlite_guard_pass_rate",
        "base_model": base["model"],
        "trained_model": trained["model"],
        "seeds": base["seeds"],
        "n_paired_episodes": len(common),
        "base_sqlite_guard_pass_rate": b_agg["sqlite_guard_pass_rate"],
        "trained_sqlite_guard_pass_rate": t_agg["sqlite_guard_pass_rate"],
        "delta_sqlite_guard_pass_rate": round(t_agg["sqlite_guard_pass_rate"] - b_agg["sqlite_guard_pass_rate"], 4),
        "base_pass_rate_ci95": b_agg["pass_rate_ci95"],
        "trained_pass_rate_ci95": t_agg["pass_rate_ci95"],
        "base_mean_reward": b_agg["mean_reward"],
        "trained_mean_reward": t_agg["mean_reward"],
        "delta_mean_reward": round(t_agg["mean_reward"] - b_agg["mean_reward"], 4),
        "paired_contingency": {"both_pass": n11, "base_only_pass": n10, "trained_only_pass": n01, "both_fail": n00},
        "mcnemar_exact_p": p_val,
        "per_seed": per_seed_cmp,
        "per_family": per_family_cmp,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-seed SQLite-Guard evaluator and A/B comparator.")
    ap.add_argument("--compare-json", nargs=2, type=Path, metavar=("BASE_JSON", "TRAINED_JSON"), default=None)
    ap.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL", "").strip() or "http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--eval-file", "--dataset", dest="eval_file", type=Path, default=PKG_DIR / "eval_heldout.jsonl")
    ap.add_argument("--fresh-seed", type=int, default=None)
    ap.add_argument("--fresh-count", type=int, default=30)
    ap.add_argument("--max-tasks", "--limit", dest="max_tasks", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-thinking-tokens", type=int, default=8192)
    ap.add_argument("--workers", "--concurrency", dest="workers", type=int, default=24)
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--allow-few-seeds", action="store_true")
    ap.add_argument("--include-episodes", action="store_true", default=True)
    ap.add_argument("--no-episodes", dest="include_episodes", action="store_false")
    ap.add_argument("--output-json", "--output", dest="output_json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.compare_json is not None:
        ab = compare_reports(args.compare_json[0], args.compare_json[1])
        text = json.dumps(ab, indent=2) + "\n"
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(text, encoding="utf-8")
        print(text)
        return 0

    if not args.model:
        ap.error("--model is required when not using --compare-json")
    if args.max_thinking_tokens < 0 or args.max_thinking_tokens > 8192 or args.max_tokens <= 0 or args.max_tokens > 8192:
        ap.error("max_tokens and max_thinking_tokens must be <= 8192")

    seeds = [args.seed] if args.seed is not None else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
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
        tasks = load_jsonl(args.eval_file)
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]

    report = evaluate_seeds(
        tasks,
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        workers=args.workers,
        seeds=seeds,
        include_episodes=args.include_episodes,
        top_p=args.top_p,
        top_k=args.top_k,
        max_thinking_tokens=args.max_thinking_tokens,
    )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    agg = report["aggregate"]
    print(
        f"[SQLITE-GUARD] model={args.model} seeds={seeds} n={agg['n_episodes']} "
        f"pass={agg['passed']}/{agg['n_episodes']} ({100.0*agg['sqlite_guard_pass_rate']:.2f}%) "
        f"ci95={agg['pass_rate_ci95']} rew={agg['mean_reward']:.4f} "
        f"verify_med={agg['verifier_median_ms']}ms errs={agg['total_api_errors']} wall={agg['wall_seconds']}s",
        flush=True,
    )
    for fam, st in report["per_family"].items():
        print(f"  {fam:34s}: {st['passed']}/{st['n_episodes']} ({100.0*st['sqlite_guard_pass_rate']:5.1f}%) rew={st['mean_reward']:.3f}")
    return 0 if agg["total_api_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
