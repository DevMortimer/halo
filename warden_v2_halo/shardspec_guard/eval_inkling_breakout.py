#!/usr/bin/env python3
"""Batched evaluator for ShardSpec-Guard (works with hf_inkling_server.py, vLLM, OpenRouter, Nebius, Mistral)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "shardspec_guard"):
    if (_cand / "verifier.py").exists():
        sys.path.insert(0, str(_cand))
        break

from families_fresh import generate_fresh_tasks  # noqa: E402
from families_heldout import generate_heldout_tasks  # noqa: E402
from shardspec_v2 import to_v2, verify_v2  # noqa: E402
from verifier import verify_completion  # noqa: E402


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


def _mcnemar_exact_p(b_only: int, t_only: int) -> float:
    n = b_only + t_only
    if n == 0:
        return 1.0
    k = min(b_only, t_only)
    if n <= 1000:
        return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))
    z = (abs(b_only - t_only) - 1.0) / math.sqrt(n)
    return math.erfc(max(0.0, z) / math.sqrt(2.0))


def _wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def load_tasks(
    eval_file: Path | None,
    fresh_seed: int | None,
    fresh_per_family: int,
    balanced_per_family: int | None,
    max_tasks: int | None,
) -> list[dict[str, Any]]:
    if fresh_seed is not None:
        tasks = generate_fresh_tasks(per_family=fresh_per_family, seed=fresh_seed)
    elif eval_file is not None:
        tasks = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        tasks = generate_heldout_tasks(per_family=balanced_per_family or 6, seed=1337)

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


def eval_one(
    task: dict[str, Any],
    seed: int,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    disable_thinking: bool,
    timeout: int,
    verify: Callable[[str, dict[str, Any]], dict[str, Any]] = verify_completion,
    top_p: float | None = 1.0,
    top_k: int | None = 0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": task["prompt"],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None and top_k >= 0:
        payload["top_k"] = top_k
    if reasoning_effort is not None:
        # Compatible with both OpenRouter (reasoning.effort) and hf_inkling_server.py (reasoning_effort)
        if "127.0.0.1" in base_url or "localhost" in base_url:
            payload["reasoning_effort"] = reasoning_effort
        else:
            payload["reasoning"] = {"effort": reasoning_effort}
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {"Content-Type": "application/json", "User-Agent": "curl/8.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(payload).encode("utf-8")

    last_err = ""
    for attempt in range(3):
        t0 = time.time()
        try:
            req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            usage = data.get("usage") or {}
            ver = verify(content, task)
            return {
                "task_id": task["task_id"],
                "family": task["family"],
                "seed": seed,
                "passed": bool(ver["passed"]),
                "reward": float(ver["reward"]),
                "tier": int(ver["tier"]),
                "verify_ms": round(float(ver["elapsed_ms"]), 4),
                "latency_s": round(time.time() - t0, 3),
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "cost_usd": float(usage.get("cost", 0.0) or 0.0),
                "provider": data.get("provider"),
                "api_error": False,
                "failures": ver["failures"][:4],
                "completion": content,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))

    return {
        "task_id": task["task_id"],
        "family": task["family"],
        "seed": seed,
        "passed": False,
        "reward": 0.0,
        "tier": 0,
        "verify_ms": 0.0,
        "latency_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": 0.0,
        "provider": None,
        "api_error": True,
        "failures": [f"api_error:{last_err}"],
        "completion": "",
    }


def summarize(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    mean_rew = sum(r["reward"] for r in rows) / max(1, n)
    api_errs = sum(1 for r in rows if r.get("api_error"))
    tier_hist: dict[str, int] = {}
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        tk = str(r["tier"])
        tier_hist[tk] = tier_hist.get(tk, 0) + 1
        by_fam.setdefault(r["family"], []).append(r)
    v_ms = [r["verify_ms"] for r in rows if r["verify_ms"] > 0]
    per_family = {
        fam: {
            "n_episodes": len(rs),
            "passed": sum(1 for x in rs if x["passed"]),
            "pass_rate": round(sum(1 for x in rs if x["passed"]) / len(rs), 4),
            "mean_reward": round(sum(x["reward"] for x in rs) / len(rs), 4),
        }
        for fam, rs in sorted(by_fam.items())
    }
    return {
        **meta,
        "n_episodes": n,
        "strict_pass": passed,
        "strict_pass_rate": round(passed / max(1, n), 4),
        "mean_reward": round(mean_rew, 4),
        "tier_hist": dict(sorted(tier_hist.items(), key=lambda kv: int(kv[0]))),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
        "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
        "aggregate": {
            "n_episodes": n,
            "passed": passed,
            "shardspec_guard_pass_rate": round(passed / max(1, n), 4),
            "pass_rate_ci95": _wilson_ci95(passed, n),
            "mean_reward": round(mean_rew, 4),
            "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / max(1, n), 1),
            "median_verify_ms": round(statistics.median(v_ms), 4) if v_ms else 0.0,
            "total_api_errors": api_errs,
        },
        "per_family": per_family,
        "episodes": rows,
    }


def compare_reports(base_path: Path, trained_path: Path) -> dict[str, Any]:
    b_doc = json.loads(base_path.read_text(encoding="utf-8"))
    t_doc = json.loads(trained_path.read_text(encoding="utf-8"))
    b_map = {(e["task_id"], int(e["seed"])): e for e in b_doc["episodes"]}
    t_map = {(e["task_id"], int(e["seed"])): e for e in t_doc["episodes"]}
    keys = sorted(set(b_map) & set(t_map))
    both_pass = base_only = trained_only = both_fail = 0
    fam_b: dict[str, list[dict[str, Any]]] = {}
    fam_t: dict[str, list[dict[str, Any]]] = {}
    for k in keys:
        be, te = b_map[k], t_map[k]
        fam_b.setdefault(be["family"], []).append(be)
        fam_t.setdefault(te["family"], []).append(te)
        if be["passed"] and te["passed"]:
            both_pass += 1
        elif be["passed"] and not te["passed"]:
            base_only += 1
        elif not be["passed"] and te["passed"]:
            trained_only += 1
        else:
            both_fail += 1
    b_agg, t_agg = b_doc["aggregate"], t_doc["aggregate"]
    per_family = {}
    for fam in sorted(fam_b):
        bs, ts = fam_b[fam], fam_t[fam]
        bp = sum(1 for x in bs if x["passed"]) / len(bs)
        tp = sum(1 for x in ts if x["passed"]) / len(ts)
        br = sum(x["reward"] for x in bs) / len(bs)
        tr = sum(x["reward"] for x in ts) / len(ts)
        per_family[fam] = {
            "n_episodes": len(bs),
            "base_pass_rate": round(bp, 4),
            "trained_pass_rate": round(tp, 4),
            "delta_pass_rate": round(tp - bp, 4),
            "base_mean_reward": round(br, 4),
            "trained_mean_reward": round(tr, 4),
            "delta_mean_reward": round(tr - br, 4),
        }
    return {
        "n_paired_episodes": len(keys),
        "baseline": b_agg,
        "trained": t_agg,
        "delta": {
            "shardspec_guard_pass_rate": round(t_agg["shardspec_guard_pass_rate"] - b_agg["shardspec_guard_pass_rate"], 4),
            "mean_reward": round(t_agg["mean_reward"] - b_agg["mean_reward"], 4),
            "mcnemar_exact_p": _mcnemar_exact_p(base_only, trained_only),
            "contingency": {
                "both_pass": both_pass,
                "base_only": base_only,
                "trained_only": trained_only,
                "both_fail": both_fail,
            },
        },
        "per_family": per_family,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate ShardSpec-Guard on hf_inkling_server.py or OpenAI-compatible API.")
    ap.add_argument("--compare-json", nargs=2, type=Path, default=None)
    ap.add_argument("--eval-file", type=Path, default=None)
    ap.add_argument("--fresh-seed", type=int, default=None)
    ap.add_argument("--fresh-per-family", type=int, default=10)
    ap.add_argument("--balanced-per-family", type=int, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--dotenv", type=Path, default=Path(".env"))
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--max-thinking-tokens", type=int, default=8192)
    ap.add_argument("--round", choices=("r1", "r2"), default="r1", help="r2: v2 prompts and state-trace answers scored by shardspec_v2.verify_v2")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="default")
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    # hf_inkling_server.py holds a request for up to 3600 s; a shorter client limit drops answers still generating
    # (11 Dec A100: a 542-token answer at batch 16 takes five 128-step rounds, past 3 tries of 180 s).
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--flush-jsonl", type=Path, default=None)
    ap.add_argument("--flush-every", type=int, default=1)
    ap.add_argument("--output-json", "--out", dest="output_json", type=Path, default=None)
    args = ap.parse_args()

    if args.compare_json is not None:
        report = compare_reports(args.compare_json[0], args.compare_json[1])
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "per_family"}, indent=2))
        return 0

    if args.max_thinking_tokens < 0 or args.max_thinking_tokens > 8192 or args.max_tokens <= 0 or args.max_tokens > 8192:
        ap.error("max_tokens and max_thinking_tokens must be <= 8192")
    dotenv = load_dotenv(args.dotenv)
    api_key = "" if ("127.0.0.1" in args.base_url or "localhost" in args.base_url) else (os.environ.get(args.api_key_env) or dotenv.get(args.api_key_env, ""))
    effort = None if args.reasoning_effort == "default" else args.reasoning_effort
    seeds = [args.seed] if args.seed is not None else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tasks = load_tasks(args.eval_file, args.fresh_seed, args.fresh_per_family, args.balanced_per_family, args.max_tasks)
    if args.round == "r2":
        tasks = [to_v2(t) for t in tasks]  # byte-identical prompts to the shipped *_v2.jsonl splits, whichever split or generator fed load_tasks
    work = [(t, s) for s in seeds for t in tasks]

    done_map: dict[tuple[str, int], dict[str, Any]] = {}
    if args.flush_jsonl is not None and args.flush_jsonl.exists():
        for line in args.flush_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("api_error"):  # an episode the server never answered runs again
                    done_map[(row["task_id"], int(row["seed"]))] = row
    # Longest prompt first: requests in flight together have similar widths (little padding) and the long ones
    # do not start last and stretch the tail. The report keeps the original order.
    todo = sorted(
        ((t, s) for (t, s) in work if (t["task_id"], s) not in done_map),
        key=lambda pair: -len(json.dumps(pair[0]["prompt"])),
    )

    t0 = time.time()
    buf: list[dict[str, Any]] = []
    lock = threading.Lock()
    flush_every = max(1, int(args.flush_every))

    def _flush(force: bool = False) -> None:
        if args.flush_jsonl is None or not buf or (not force and len(buf) < flush_every):
            return
        args.flush_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.flush_jsonl.open("a", encoding="utf-8") as fh:
            for item in buf:
                fh.write(json.dumps(item) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        buf.clear()

    def _run_pair(pair: tuple[dict[str, Any], int]) -> dict[str, Any]:
        row = eval_one(
            pair[0], pair[1], args.base_url, api_key, args.model,
            args.temperature, args.max_tokens, effort, args.disable_thinking, args.timeout,
            verify_v2 if args.round == "r2" else verify_completion,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        with lock:
            done_map[(row["task_id"], int(row["seed"]))] = row
            buf.append(row)
            _flush(force=False)
        return row

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(_run_pair, todo))
    with lock:
        _flush(force=True)

    ordered = [done_map[(t["task_id"], s)] for (t, s) in work]
    summary = summarize(
        ordered,
        {
            "domain": "ShardSpec-Guard",
            "round": args.round,
            "model": args.model,
            "base_url": args.base_url,
            "seeds": seeds,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
            "max_thinking_tokens": args.max_thinking_tokens,
            "reasoning_effort": effort,
            "disable_thinking": args.disable_thinking,
            "wall_seconds": round(time.time() - t0, 2),
        },
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
