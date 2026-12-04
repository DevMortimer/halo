#!/usr/bin/env python3
"""OpenAI-compatible and vLLM evaluator for NetPolicy-Guard (ft-nemotron track)."""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from families_fresh import generate_fresh_tasks
from verifier import verify_completion


def load_dotenv(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def load_tasks(
    eval_file: Path | None,
    fresh_seed: int | None,
    fresh_per_family: int,
    balanced_per_family: int | None,
    max_tasks: int | None,
) -> list[dict[str, Any]]:
    if fresh_seed is not None:
        tasks = generate_fresh_tasks(per_family=fresh_per_family, seed=fresh_seed)
    else:
        assert eval_file is not None, "provide --eval-file or --fresh-seed"
        tasks = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    if balanced_per_family is not None:
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for t in tasks:
            by_fam.setdefault(t["family"], []).append(t)
        selected: list[dict[str, Any]] = []
        for fam in by_fam:
            selected.extend(by_fam[fam][:balanced_per_family])
        tasks = selected

    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    return tasks


def eval_single_task(
    task: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    disable_thinking: bool,
    timeout: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": task["prompt"],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {"Content-Type": "application/json", "User-Agent": "curl/8.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body_bytes = json.dumps(payload).encode("utf-8")
    last_err: str | None = None
    for attempt in range(3):
        t0 = time.time()
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=body_bytes,
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]
                content = msg.get("content") or ""
                ver = verify_completion(content, task)
                return {
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "passed": ver["passed"],
                    "reward": ver["reward"],
                    "tier": ver["tier"],
                    "security_score": ver["security_score"],
                    "connectivity_score": ver["connectivity_score"],
                    "hygiene_score": ver["hygiene_score"],
                    "failures": ver["failures"],
                    "verify_ms": ver["elapsed_ms"],
                    "api_sec": round(time.time() - t0, 2),
                    "usage": data.get("usage", {}),
                    "error": None,
                }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (attempt + 1))

    return {
        "task_id": task["task_id"],
        "family": task["family"],
        "passed": False,
        "reward": 0.0,
        "tier": 0,
        "security_score": 0.0,
        "connectivity_score": 0.0,
        "hygiene_score": 0.0,
        "failures": [f"api_error: {last_err}"],
        "verify_ms": 0.0,
        "api_sec": 0.0,
        "usage": {},
        "error": last_err,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate NetPolicy-Guard on vLLM or OpenAI-compatible API.")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--dotenv", type=Path, default=Path(".env"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval-file", type=Path, default=None)
    ap.add_argument("--fresh-seed", type=int, default=None)
    ap.add_argument("--fresh-per-family", type=int, default=10)
    ap.add_argument("--balanced-per-family", type=int, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--reasoning-effort", default=None, choices=["none", "low", "medium", "high"])
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dotenv = load_dotenv(args.dotenv)
    api_key = os.environ.get(args.api_key_env) or dotenv.get(args.api_key_env, "")

    tasks = load_tasks(
        eval_file=args.eval_file,
        fresh_seed=args.fresh_seed,
        fresh_per_family=args.fresh_per_family,
        balanced_per_family=args.balanced_per_family,
        max_tasks=args.max_tasks,
    )

    t0 = time.time()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(
                eval_single_task,
                t,
                args.base_url,
                api_key,
                args.model,
                args.temperature,
                args.max_tokens,
                args.reasoning_effort,
                args.disable_thinking,
                args.timeout,
            )
            for t in tasks
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r["task_id"])
    n = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    n_err = sum(1 for r in results if r["error"] is not None)
    mean_reward = sum(r["reward"] for r in results) / max(1, n)
    ver_times = [r["verify_ms"] for r in results if r["verify_ms"] > 0]
    total_cost = sum(float((r.get("usage") or {}).get("cost") or 0.0) for r in results)

    by_family: dict[str, dict[str, Any]] = {}
    for r in results:
        fam = r["family"]
        bucket = by_family.setdefault(fam, {"passed": 0, "total": 0, "rewards": [], "sample_failures": []})
        bucket["total"] += 1
        if r["passed"]:
            bucket["passed"] += 1
        elif len(bucket["sample_failures"]) < 2:
            bucket["sample_failures"].append(r["failures"][:2])
        bucket["rewards"].append(r["reward"])

    family_summary = {
        fam: {
            "passed": b["passed"],
            "total": b["total"],
            "pass_rate": round(b["passed"] / max(1, b["total"]), 4),
            "mean_reward": round(sum(b["rewards"]) / max(1, len(b["rewards"])), 4),
            "sample_failures": b["sample_failures"],
        }
        for fam, b in sorted(by_family.items())
    }

    report = {
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "disable_thinking": args.disable_thinking,
        "temperature": args.temperature,
        "tasks_evaluated": n,
        "passed": n_pass,
        "pass_rate": round(n_pass / max(1, n), 4),
        "mean_reward": round(mean_reward, 4),
        "api_errors": n_err,
        "median_verify_ms": round(statistics.median(ver_times), 3) if ver_times else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
        "estimated_api_cost_usd": round(total_cost, 6),
        "by_family": family_summary,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"EVAL {args.model}: PASS {n_pass}/{n} ({100.0 * n_pass / max(1, n):.1f}%) "
        f"mean_reward={mean_reward:.4f} api_errors={n_err} "
        f"elapsed={report['elapsed_sec']}s cost=${total_cost:.4f}"
    )
    for fam, s in family_summary.items():
        print(f"  {fam:30s}: {s['passed']}/{s['total']} ({100.0 * s['pass_rate']:5.1f}%) mean_r={s['mean_reward']:.3f}")


if __name__ == "__main__":
    main()
