#!/usr/bin/env python3
"""Build all ChronoPlan-Guard datasets including 250 real-rollout Offline GRPO groups."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_gemma_breakout import load_dotenv
from families_fresh import generate_fresh_tasks
from families_heldout import generate_heldout_tasks
from families_train import generate_train_tasks
from generator import assert_disjoint_splits, write_jsonl
from verifier import make_structured_negatives, verify_completion


def _sample_one_rollout(
    task: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    timeout: int,
) -> tuple[str | None, float, str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": task["prompt"],
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "curl/8.0",
    }
    for attempt in range(3):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                text = (data["choices"][0]["message"].get("content") or "").strip()
                usage = data.get("usage") or {}
                tele = {
                    "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                    "cost_usd": float(usage.get("cost", 0.0) or 0.0),
                    "provider": data.get("provider"),
                }
                if not text:
                    continue
                ver = verify_completion(text, task)
                return text, float(ver["reward"]), f"live_{model}", tele
        except Exception:
            time.sleep(1.2 * (attempt + 1))
    return None, 0.0, "api_fail", {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}


def mine_grpo_group(
    task: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    live_k: int,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    timeout: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    live_samples: list[tuple[str, float, str]] = []
    seen_texts: set[str] = set()
    calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    cost_usd = 0.0

    for k_idx in range(live_k):
        temp = min(1.05, temperature + 0.12 * k_idx)
        text, rew, src, tele = _sample_one_rollout(
            task, base_url, api_key, model, temp, max_tokens, reasoning_effort, timeout
        )
        calls += 1
        prompt_tokens += tele["prompt_tokens"]
        completion_tokens += tele["completion_tokens"]
        cost_usd += tele["cost_usd"]
        if text is not None and text not in seen_texts:
            seen_texts.add(text)
            live_samples.append((text, rew, src))

    chosen: list[tuple[str, float, str]] = []
    gold_text = task["gold_completion"]
    has_pass = any(r == 1.0 for _, r, _ in live_samples)
    has_fail = any(r < 1.0 for _, r, _ in live_samples)

    if has_pass and has_fail:
        chosen.extend(live_samples[:4])
    elif not has_pass:
        chosen.append((gold_text, 1.0, "gold"))
        seen_texts.add(gold_text)
        chosen.extend(live_samples[:3])
    else:
        chosen.extend(live_samples[:2])

    if len(chosen) < 4 or not any(r < 1.0 for _, r, _ in chosen):
        for neg_text, neg_rew, neg_src in make_structured_negatives(task):
            if len(chosen) >= 4 and any(r < 1.0 for _, r, _ in chosen):
                break
            if neg_text not in seen_texts:
                seen_texts.add(neg_text)
                chosen.append((neg_text, neg_rew, neg_src))

    if not any(r == 1.0 for _, r, _ in chosen):
        chosen[0] = (gold_text, 1.0, "gold")

    chosen = chosen[:4]
    rewards = [round(r, 6) for _, r, _ in chosen]
    assert len(chosen) == 4, f"expected 4 completions for {task['task_id']}, got {len(chosen)}"
    assert max(rewards) > min(rewards), f"degenerate GRPO group for {task['task_id']}: {rewards}"

    group = {
        "task_id": task["task_id"],
        "family": task["family"],
        "prompt_hash": task["prompt_hash"],
        "prompt": task["prompt"],
        "completions": [[{"role": "assistant", "content": txt}] for txt, _, _ in chosen],
        "rewards": rewards,
        "sources": [src for _, _, src in chosen],
    }
    stats = {
        "calls": calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": cost_usd,
    }
    return group, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ChronoPlan-Guard SFT, Eval, and Offline GRPO datasets.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--dotenv", type=Path, default=Path(".env"))
    ap.add_argument("--model", default="google/gemma-4-26b-a4b-it")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--sft-count", type=int, default=600)
    ap.add_argument("--grpo-count", type=int, default=250)
    ap.add_argument("--live-k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--skip-grpo-mining", action="store_true")
    args = ap.parse_args()

    sft_tasks = generate_train_tasks(total=args.sft_count, seed=1001, split="train_sft", idx_offset=0)
    grpo_tasks = generate_train_tasks(total=args.grpo_count, seed=2002, split="train_grpo", idx_offset=5000)
    assert {t["prompt_hash"] for t in sft_tasks}.isdisjoint({t["prompt_hash"] for t in grpo_tasks})

    heldout_tasks = generate_heldout_tasks(per_family=30, seed=202612)
    fresh_tasks = generate_fresh_tasks(per_family=10, seed=999)
    split_summary = assert_disjoint_splits(sft_tasks + grpo_tasks, heldout_tasks, fresh_tasks)

    sft_rows = [
        {
            "task_id": t["task_id"],
            "family": t["family"],
            "prompt_hash": t["prompt_hash"],
            "messages": t["prompt"] + [{"role": "assistant", "content": t["gold_completion"]}],
        }
        for t in sft_tasks
    ]
    write_jsonl(args.out_dir / "sft.jsonl", sft_rows)
    write_jsonl(args.out_dir / "grpo_tasks.jsonl", grpo_tasks)
    write_jsonl(args.out_dir / "eval_heldout.jsonl", heldout_tasks)
    write_jsonl(args.out_dir / "eval_fresh_seed999.jsonl", fresh_tasks)
    print("Wrote deterministic splits:", json.dumps(split_summary))

    if args.skip_grpo_mining:
        return

    dotenv = load_dotenv(args.dotenv)
    api_key = os.environ.get(args.api_key_env) or dotenv.get(args.api_key_env, "")
    if not api_key:
        raise SystemExit(f"Missing API key {args.api_key_env}")

    effort = None if args.reasoning_effort == "default" else args.reasoning_effort
    t0 = time.time()
    groups: list[dict[str, Any]] = []
    tot_calls = 0
    tot_ptok = 0
    tot_ctok = 0
    tot_cost = 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(
                mine_grpo_group,
                task,
                args.base_url,
                api_key,
                args.model,
                args.live_k,
                args.temperature,
                args.max_tokens,
                effort,
                args.timeout,
            )
            for task in grpo_tasks
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            grp, st = fut.result()
            groups.append(grp)
            tot_calls += st["calls"]
            tot_ptok += st["prompt_tokens"]
            tot_ctok += st["completion_tokens"]
            tot_cost += st["cost_usd"]
            if idx % 50 == 0 or idx == len(grpo_tasks):
                print(f"  mined {idx}/{len(grpo_tasks)} groups in {time.time() - t0:.1f}s", flush=True)

    order = {t["task_id"]: i for i, t in enumerate(grpo_tasks)}
    groups.sort(key=lambda g: order[g["task_id"]])
    write_jsonl(args.out_dir / "offline_grpo.jsonl", groups)

    live_count = sum(1 for g in groups for s in g["sources"] if s.startswith("live_"))
    gold_count = sum(1 for g in groups for s in g["sources"] if s == "gold")
    neg_count = sum(1 for g in groups for s in g["sources"] if not s.startswith("live_") and s != "gold")
    receipt = {
        "grpo_groups": len(groups),
        "total_completions": len(groups) * 4,
        "live_gemma4_rollouts_kept": live_count,
        "gold_completions": gold_count,
        "structured_negatives": neg_count,
        "degenerate_groups": sum(1 for g in groups if max(g["rewards"]) <= min(g["rewards"])),
        "api_calls": tot_calls,
        "prompt_tokens": tot_ptok,
        "completion_tokens": tot_ctok,
        "total_cost_usd": round(tot_cost, 6),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (args.out_dir / "grpo_mining_stats.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("GRPO mining summary:", json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
