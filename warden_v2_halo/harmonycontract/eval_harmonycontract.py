#!/usr/bin/env python3
"""Score a model on HarmonyContract-Guard tasks through any OpenAI-compatible chat endpoint (OpenRouter or a vLLM server).

  Base headroom: --base-url https://openrouter.ai/api/v1 --model openai/gpt-oss-20b --api-key-env OPENROUTER_API_KEY --provider DeepInfra
  Served adapter: --base-url http://127.0.0.1:8000/v1 --model <lora name>
  Paired comparison: --compare-json BASE.json TRAINED.json --output-json AB.json

The key is read from the environment, or from one named variable of --env-file without ever printing it. Sampling stops at --max-usd.
On a vLLM server the effort goes both as reasoning_effort and as the template variable the served gpt-oss-harmony.jinja renders as `Reasoning: <effort>`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verifier import verify_completion  # noqa: E402

METRIC = "harmonycontract_pass_rate"
FRESH_SEED = 999


def load_env_var(env_file: Path, name: str) -> None:
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name and name not in os.environ:
            os.environ[name] = value.strip().strip("'\"")


class Client:
    def __init__(self, base_url: str, model: str, key: str, provider: str, effort: str, max_tokens: int, temperature: float, max_usd: float, top_p: float | None = 1.0, top_k: int | None = None):
        self.base_url, self.model, self.key, self.provider = base_url.rstrip("/"), model, key, provider
        self.effort, self.max_tokens, self.temperature, self.max_usd = effort, max_tokens, temperature, max_usd
        self.top_p, self.top_k = top_p, top_k
        self.spent, self.lock = 0.0, threading.Lock()

    def payload(self, messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        p: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens, "seed": seed}
        if self.top_p is not None:
            p["top_p"] = self.top_p
        if self.top_k is not None and (self.top_k == -1 or self.top_k >= 1):
            p["top_k"] = self.top_k
        if self.key:  # OpenRouter: reasoning effort, cost in the reply, one pinned bf16 provider with no silent fallback
            p |= {"reasoning": {"effort": self.effort}, "usage": {"include": True}}
            if self.provider:
                p["provider"] = {"order": [self.provider], "allow_fallbacks": False, "quantizations": ["bf16"]}
        else:
            p["reasoning_effort"] = self.effort
            p["chat_template_kwargs"] = {"reasoning_effort": self.effort}  # the served template defaults to medium when this is absent
        return p

    def ask(self, messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        with self.lock:
            if self.max_usd and self.spent >= self.max_usd:
                return {"api_error": "spend_cap"}
        headers = {"Content-Type": "application/json", "User-Agent": "harmonycontract-eval/1.0"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        body = json.dumps(self.payload(messages, seed)).encode()
        err = ""
        for attempt in range(6):
            try:
                req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=240) as r:
                    data = json.loads(r.read())
                choice = data["choices"][0]
                usage = data.get("usage") or {}
                cost = float(usage.get("cost") or 0.0)
                with self.lock:
                    self.spent += cost
                return {
                    "content": choice["message"].get("content") or "",
                    "reasoning": choice["message"].get("reasoning") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                    "cost": cost,
                    "provider": data.get("provider"),
                    "served_model": data.get("model"),
                    "api_error": None,
                }
            except urllib.error.HTTPError as exc:
                err = f"HTTP {exc.code}: {exc.read()[:200].decode('utf-8', 'replace')}"
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    break
            except Exception as exc:  # network and parse errors are retried, then reported
                err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2.0 * 2**attempt, 20.0))
        return {"api_error": err}


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [e for e in episodes if not e["api_error"]]
    by_family: dict[str, list[bool]] = collections.defaultdict(list)
    fails: collections.Counter[str] = collections.Counter()
    for e in ok:
        by_family[e["family"]].append(e["passed"])
        if not e["passed"]:
            fails[":".join(e["failures"][0].split(":")[:2]) if e["failures"] else "none"] += 1
    tokens = [e["completion_tokens"] for e in ok]
    return {
        "n_episodes": len(episodes),
        "n_scored": len(ok),
        "total_api_errors": len(episodes) - len(ok),
        "passed": sum(e["passed"] for e in ok),
        "pass_rate": round(sum(e["passed"] for e in ok) / len(ok), 4) if ok else None,
        METRIC: round(sum(e["passed"] for e in ok) / len(ok), 4) if ok else None,
        "mean_reward": round(statistics.mean(e["reward"] for e in ok), 4) if ok else None,
        "per_family": {f: {"passed": sum(v), "n": len(v), "rate": round(sum(v) / len(v), 3)} for f, v in sorted(by_family.items())},
        "first_failure_codes": dict(fails.most_common()),
        "truncated": sum(e["finish_reason"] == "length" for e in ok),
        "tier_counts": dict(collections.Counter(e["tier"] for e in ok)),
        "completion_tokens": {"max": max(tokens), "median": statistics.median(tokens), "mean": round(statistics.mean(tokens), 1)} if tokens else None,
        "cost_usd": round(sum(e.get("cost", 0.0) for e in ok), 4),
        "providers": dict(collections.Counter(str(e.get("provider")) for e in ok)),
        "served_models": dict(collections.Counter(str(e.get("served_model")) for e in ok)),
    }


def mcnemar_exact_p(base_only: int, trained_only: int) -> float:
    """Two-sided exact McNemar p from the discordant pairs."""
    n = base_only + trained_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(base_only, trained_only) + 1))
    return min(1.0, 2.0 * tail / 2**n)


def compare_docs(base: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    """Paired Base vs trained on the same (task, seed) episodes at one effort; refuses unpaired or mismatched runs."""
    b = {(e["task_id"], e["seed"]): e for e in base["episodes"]}
    t = {(e["task_id"], e["seed"]): e for e in trained["episodes"]}
    if set(b) != set(t):
        raise SystemExit(f"unpaired episodes: {len(b)} Base vs {len(t)} trained, {len(set(b) ^ set(t))} differ")
    if base["effort"] != trained["effort"] or base["eval_file_sha256"] != trained["eval_file_sha256"]:
        raise SystemExit(f"Base and trained differ in effort or eval file: {base['effort']} vs {trained['effort']}")
    b_only = sum(b[k]["passed"] and not t[k]["passed"] for k in b)
    t_only = sum(t[k]["passed"] and not b[k]["passed"] for k in b)
    per_family = {}
    for fam in sorted({e["family"] for e in b.values()}):
        keys = [k for k in b if b[k]["family"] == fam]
        bp, tp = sum(b[k]["passed"] for k in keys), sum(t[k]["passed"] for k in keys)
        per_family[fam] = {"n_episodes": len(keys), "base_pass_rate": round(bp / len(keys), 4), "trained_pass_rate": round(tp / len(keys), 4),
                           "delta_pass_rate": round((tp - bp) / len(keys), 4)}
    ba, ta = base["aggregate"], trained["aggregate"]
    return {
        "effort": base["effort"], "seeds": base["seeds"], "eval_file_sha256": base["eval_file_sha256"], "n_paired": len(b),
        "baseline": {k: ba[k] for k in (METRIC, "mean_reward", "passed", "n_scored", "total_api_errors", "truncated")},
        "trained": {k: ta[k] for k in (METRIC, "mean_reward", "passed", "n_scored", "total_api_errors", "truncated")},
        "delta": {METRIC: round(ta[METRIC] - ba[METRIC], 4), "mean_reward": round(ta["mean_reward"] - ba["mean_reward"], 4),
                  "base_only_passed": b_only, "trained_only_passed": t_only, "mcnemar_exact_p": mcnemar_exact_p(b_only, t_only)},
        "per_family": per_family,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval-file", type=Path, default=HERE / "eval_heldout.jsonl")
    ap.add_argument("--fresh-seed", type=int, default=None, help=f"the frozen fresh split (only {FRESH_SEED}) instead of --eval-file")
    ap.add_argument("--compare-json", nargs=2, type=Path, default=None, metavar=("BASE", "TRAINED"))
    ap.add_argument("--seed", type=int, default=None, help="one seed; --seeds takes a comma list")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--provider", default="")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-thinking-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--per-family", type=int, default=0, help="only the first N tasks of each family (pilot)")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--output-json", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", help="keep the scored episodes already in --output-json and re-ask only the api errors")
    args = ap.parse_args()

    if args.compare_json:
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare_json]
        doc = compare_docs(*docs)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"baseline": doc["baseline"][METRIC], "trained": doc["trained"][METRIC], **doc["delta"]}))
        return 0
    assert args.base_url and args.model, "--base-url and --model are required"
    assert 0 <= args.max_thinking_tokens <= 8192 and 1 <= args.max_tokens <= 8192, "max_tokens and max_thinking_tokens must be <= 8192"
    if args.fresh_seed is not None:
        assert args.fresh_seed == FRESH_SEED, f"only the frozen fresh-seed {FRESH_SEED} split exists"
        args.eval_file = HERE / "eval_fresh_seed999.jsonl"
    if args.env_file and args.api_key_env:
        load_env_var(args.env_file, args.api_key_env)
    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    assert not args.api_key_env or key, f"{args.api_key_env} is not set"
    tasks = [json.loads(ln) for ln in args.eval_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.per_family:
        taken: collections.Counter[str] = collections.Counter()
        picked = []
        for t in tasks:
            taken[t["family"]] += 1
            if taken[t["family"]] <= args.per_family:
                picked.append(t)
        tasks = picked
    seeds = [args.seed] if args.seed is not None else [int(s) for s in args.seeds.split(",")]
    client = Client(args.base_url, args.model, key, args.provider, args.effort, args.max_tokens, args.temperature, args.max_usd, top_p=args.top_p, top_k=args.top_k)

    def run(job: tuple[dict[str, Any], int]) -> dict[str, Any]:
        task, seed = job
        res = client.ask(task["prompt"], seed)
        row = {"task_id": task["task_id"], "family": task["family"], "seed": seed, "api_error": res.get("api_error")}
        if row["api_error"]:
            return row | {"passed": False, "tier": 0, "reward": 0.0, "failures": [], "finish_reason": None, "completion_tokens": 0, "cost": 0.0}
        ver = verify_completion(res["content"], task)
        return row | {k: res[k] for k in ("finish_reason", "completion_tokens", "prompt_tokens", "cost", "provider", "served_model", "content")} | {
            k: ver[k] for k in ("passed", "tier", "reward", "failures")
        }

    done: dict[tuple[str, int], dict[str, Any]] = {}
    if args.resume and args.output_json is not None and args.output_json.is_file():
        done = {(e["task_id"], e["seed"]): e for e in json.loads(args.output_json.read_text(encoding="utf-8"))["episodes"] if not e["api_error"]}
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        episodes = list(pool.map(lambda j: done.get((j[0]["task_id"], j[1])) or run(j), [(t, s) for t in tasks for s in seeds]))
    doc = {
        "model": args.model, "provider_pin": args.provider or None, "effort": args.effort, "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "max_tokens": args.max_tokens, "max_thinking_tokens": args.max_thinking_tokens,
        "seeds": seeds, "eval_file": args.eval_file.name, "eval_file_sha256": hashlib.sha256(args.eval_file.read_bytes()).hexdigest(), "wall_seconds": round(time.time() - t0, 1), "aggregate": summarize(episodes), "episodes": episodes,
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    agg = doc["aggregate"]
    print(json.dumps({k: agg[k] for k in ("n_scored", "total_api_errors", "passed", "pass_rate", "truncated", "cost_usd", "providers")}))
    print(json.dumps(agg["per_family"]))
    print(json.dumps(agg["first_failure_codes"]))
    return 0 if agg["total_api_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
