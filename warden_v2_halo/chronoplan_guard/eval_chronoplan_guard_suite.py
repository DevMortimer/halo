#!/usr/bin/env python3
"""3-seed vLLM/OpenAI evaluator for ChronoPlan-Guard with per-batch JSONL flushing (every 15 episodes) and McNemar comparison."""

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
from typing import Any

# Support running both from ft_gemma_breakout/ and packaged warden_v2_halo/chronoplan_guard/
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "chronoplan_guard", _HERE.parents[2] / "ft_gemma_breakout"):
    if (_cand / "verifier.py").exists():
        sys.path.insert(0, str(_cand))
        break

from families_fresh import generate_fresh_tasks  # type: ignore  # noqa: E402
from verifier import verify_completion  # type: ignore  # noqa: E402


def _mcnemar_exact_p(b_only: int, t_only: int) -> float:
    n = b_only + t_only
    if n == 0:
        return 1.0
    k = min(b_only, t_only)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        return min(1.0, 2.0 * tail)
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


def load_tasks(eval_file: Path | None, fresh_seed: int | None, fresh_count: int) -> list[dict[str, Any]]:
    if fresh_seed is not None:
        per_fam = max(1, fresh_count // 3)
        tasks = generate_fresh_tasks(per_family=per_fam, seed=fresh_seed)
        return tasks[:fresh_count]
    assert eval_file is not None, "provide --eval-file or --fresh-seed"
    return [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_one(
    task: dict[str, Any],
    seed: int,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    disable_thinking: bool,
    timeout: int,
    top_p: float | None = 0.95,
    top_k: int | None = 64,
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
    if top_k is not None and (top_k == -1 or top_k >= 1):
        payload["top_k"] = top_k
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
            content = (data["choices"][0]["message"].get("content") or "").strip()
            usage = data.get("usage") or {}
            ver = verify_completion(content, task)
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
        "api_error": True,
        "failures": [f"api_error:{last_err}"],
        "completion": "",
    }


def summarize(rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    mean_rew = sum(r["reward"] for r in rows) / max(1, n)
    api_errs = sum(1 for r in rows if r.get("api_error"))
    v_ms = [r["verify_ms"] for r in rows if r["verify_ms"] > 0]
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_fam.setdefault(r["family"], []).append(r)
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
        "aggregate": {
            "n_episodes": n,
            "passed": passed,
            "chronoplan_guard_pass_rate": round(passed / max(1, n), 4),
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

    b_agg = b_doc["aggregate"]
    t_agg = t_doc["aggregate"]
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
            "chronoplan_guard_pass_rate": round(t_agg["chronoplan_guard_pass_rate"] - b_agg["chronoplan_guard_pass_rate"], 4),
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
    ap = argparse.ArgumentParser(description="ChronoPlan-Guard 3-seed evaluator with per-batch JSONL flushing.")
    ap.add_argument("--compare-json", nargs=2, type=Path, default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--eval-file", type=Path, default=None)
    ap.add_argument("--fresh-seed", type=int, default=None)
    ap.add_argument("--fresh-count", type=int, default=30)
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-thinking-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--flush-jsonl", type=Path, default=None)
    ap.add_argument("--flush-every", type=int, default=15)
    ap.add_argument("--output-json", type=Path, default=None)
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
    seeds = [args.seed] if args.seed is not None else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    tasks = load_tasks(args.eval_file, args.fresh_seed, args.fresh_count)
    work = [(t, s) for s in seeds for t in tasks]

    # Resume from existing flush-jsonl if present (i264 crash/preemption resilience)
    done_map: dict[tuple[str, int], dict[str, Any]] = {}
    if args.flush_jsonl is not None and args.flush_jsonl.exists():
        for line in args.flush_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_map[(row["task_id"], int(row["seed"]))] = row
    todo = [(t, s) for (t, s) in work if (t["task_id"], s) not in done_map]

    t0 = time.time()
    buf: list[dict[str, Any]] = []
    lock = threading.Lock()
    flush_every = max(1, int(args.flush_every))

    def _flush(force: bool = False) -> None:
        if args.flush_jsonl is None:
            return
        if not buf or (not force and len(buf) < flush_every):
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
            pair[0], pair[1], args.base_url, args.api_key, args.model,
            args.temperature, args.max_tokens, args.disable_thinking, args.timeout, args.top_p, args.top_k,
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
            "domain": "ChronoPlan-Guard",
            "model": args.model,
            "base_url": args.base_url,
            "seeds": seeds,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
            "max_thinking_tokens": args.max_thinking_tokens,
            "disable_thinking": args.disable_thinking,
            "wall_seconds": round(time.time() - t0, 2),
        },
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model": args.model, "aggregate": summary["aggregate"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
