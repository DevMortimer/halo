#!/usr/bin/env python3
"""OpenAI-compatible and vLLM evaluator for ChronoPlan-Guard (ft-gemma track)."""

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
                usage = data.get("usage") or {}
                ver = verify_completion(content, task)
                return {
                    "task_id": task["task_id"],
                    "family": task["family"],
                    "passed": ver["passed"],
                    "reward": ver["reward"],
                    "tier": ver["tier"],
                    "makespan": ver["makespan"],
                    "optimal_makespan": task.get("optimal_makespan"),
                    "max_makespan": task["spec"]["max_makespan"],
                    "failures": ver["failures"][:6],
                    "verify_ms": round(ver["elapsed_ms"], 4),
                    "latency_s": round(time.time() - t0, 3),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                    "cost_usd": float(usage.get("cost", 0.0) or 0.0),
                    "provider": data.get("provider"),
                    "completion": content,
                }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))

    return {
        "task_id": task["task_id"],
        "family": task["family"],
        "passed": False,
        "reward": 0.0,
        "tier": 0,
        "makespan": None,
        "optimal_makespan": task.get("optimal_makespan"),
        "max_makespan": task["spec"]["max_makespan"],
        "failures": [f"api_error:{last_err}"],
        "verify_ms": 0.0,
        "latency_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
        "provider": None,
        "completion": "",
    }


def summarize_results(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    strict_pass = sum(1 for r in rows if r["passed"])
    mean_reward = sum(r["reward"] for r in rows) / max(1, n)
    tier_hist: dict[str, int] = {}
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        tk = str(r["tier"])
        tier_hist[tk] = tier_hist.get(tk, 0) + 1
        by_fam.setdefault(r["family"], []).append(r)

    verify_times = [r["verify_ms"] for r in rows if r["verify_ms"] > 0]
    fam_summary = {
        fam: {
            "n": len(rs),
            "strict_pass": sum(1 for x in rs if x["passed"]),
            "strict_pass_rate": round(sum(1 for x in rs if x["passed"]) / len(rs), 4),
            "mean_reward": round(sum(x["reward"] for x in rs) / len(rs), 4),
        }
        for fam, rs in sorted(by_fam.items())
    }
    return {
        **meta,
        "n_tasks": n,
        "strict_pass": strict_pass,
        "strict_pass_rate": round(strict_pass / max(1, n), 4),
        "mean_reward": round(mean_reward, 4),
        "tier_hist": dict(sorted(tier_hist.items(), key=lambda kv: int(kv[0]))),
        "median_verify_ms": round(statistics.median(verify_times), 4) if verify_times else 0.0,
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
        "by_family": fam_summary,
        "results": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ChronoPlan-Guard on OpenAI-compatible or vLLM endpoint.")
    ap.add_argument("--eval-file", type=Path, default=None)
    ap.add_argument("--fresh-seed", type=int, default=None)
    ap.add_argument("--fresh-per-family", type=int, default=10)
    ap.add_argument("--balanced-per-family", type=int, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--dotenv", type=Path, default=Path(".env"))
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dotenv = load_dotenv(args.dotenv)
    api_key = os.environ.get(args.api_key_env) or dotenv.get(args.api_key_env, "")
    tasks = load_tasks(
        args.eval_file,
        args.fresh_seed,
        args.fresh_per_family,
        args.balanced_per_family,
        args.max_tasks,
    )
    effort = None if args.reasoning_effort == "default" else args.reasoning_effort

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        rows = list(
            ex.map(
                lambda t: eval_single_task(
                    t,
                    args.base_url,
                    api_key,
                    args.model,
                    args.temperature,
                    args.max_tokens,
                    effort,
                    args.disable_thinking,
                    args.timeout,
                ),
                tasks,
            )
        )

    summary = summarize_results(
        rows,
        {
            "domain": "ChronoPlan-Guard",
            "model": args.model,
            "base_url": args.base_url,
            "reasoning_effort": effort,
            "disable_thinking": args.disable_thinking,
            "temperature": args.temperature,
            "eval_source": f"fresh_seed_{args.fresh_seed}" if args.fresh_seed is not None else str(args.eval_file),
            "wall_seconds": round(time.time() - t0, 2),
        },
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k != "results"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
