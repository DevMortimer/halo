#!/usr/bin/env python3
"""Build all NetPolicy-Guard datasets including 250 real-rollout contrastive Offline GRPO groups."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import format_gold_completion
from eval_nemotron_breakout import load_dotenv
from families_fresh import generate_fresh_tasks
from families_heldout import generate_heldout_tasks
from families_train import generate_train_tasks
from generator import assert_disjoint_splits, write_jsonl
from verifier import verify_completion


def _sample_one_rollout(
    task: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    timeout: int,
) -> tuple[str | None, float, str]:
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
                if not text:
                    continue
                ver = verify_completion(text, task)
                return text, float(ver["reward"]), f"live_{model}"
        except Exception:
            time.sleep(1.2 * (attempt + 1))
    return None, 0.0, "api_fail"


def _make_structured_negatives(task: dict[str, Any]) -> list[tuple[str, float, str]]:
    """Build realistic non-degenerate structured negatives if live rollouts all tie at 1.0."""
    negatives: list[tuple[str, float, str]] = []

    # Candidate 1: original broken config (fails injected fault invariants)
    c1 = format_gold_completion(task["broken_config"])
    r1 = float(verify_completion(c1, task)["reward"])
    if r1 < 1.0:
        negatives.append((c1, r1, "broken_baseline"))

    # Candidate 2: gold config with a shadowed duplicate rule appended (fails Tier 4 hygiene)
    shadow_cfg = copy.deepcopy(task["gold_config"])
    first_acl = next(iter(shadow_cfg["acls"].keys()))
    if shadow_cfg["acls"][first_acl]:
        dup = copy.deepcopy(shadow_cfg["acls"][first_acl][0])
        max_p = max(int(r["priority"]) for r in shadow_cfg["acls"][first_acl])
        dup["priority"] = min(32700, max_p + 50)
        shadow_cfg["acls"][first_acl].append(dup)
        c2 = format_gold_completion(shadow_cfg)
        r2 = float(verify_completion(c2, task)["reward"])
        if r2 < 1.0:
            negatives.append((c2, r2, "mut_shadowed"))

    # Candidate 3: gold config with first DENY demoted behind first ALLOW (priority inversion)
    inv_cfg = copy.deepcopy(task["gold_config"])
    mutated = False
    for acl_id, rules in inv_cfg["acls"].items():
        denies = [r for r in rules if r["action"] == "DENY"]
        allows = [r for r in rules if r["action"] == "ALLOW"]
        if denies and allows:
            denies[0]["priority"] = max(int(r["priority"]) for r in rules) + 25
            mutated = True
            break
    if mutated:
        c3 = format_gold_completion(inv_cfg)
        r3 = float(verify_completion(c3, task)["reward"])
        if r3 < 1.0:
            negatives.append((c3, r3, "mut_priority_inversion"))

    # Candidate 4: gold config with last egress return rule removed (stateless asymmetry)
    asym_cfg = copy.deepcopy(task["gold_config"])
    for acl_id, rules in asym_cfg["acls"].items():
        if acl_id.endswith(":egress") and len(rules) >= 1:
            rules.pop()
            c4 = format_gold_completion(asym_cfg)
            r4 = float(verify_completion(c4, task)["reward"])
            if r4 < 1.0:
                negatives.append((c4, r4, "mut_missing_egress"))
            break

    return negatives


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
) -> dict[str, Any]:
    live_samples: list[tuple[str, float, str]] = []
    seen_texts: set[str] = set()

    for k_idx in range(live_k):
        temp = temperature + 0.1 * k_idx
        text, rew, src = _sample_one_rollout(
            task, base_url, api_key, model, min(1.0, temp), max_tokens, reasoning_effort, timeout
        )
        if text is not None and text not in seen_texts:
            seen_texts.add(text)
            live_samples.append((text, rew, src))

    chosen: list[tuple[str, float, str]] = []
    gold_text = task["gold_completion"]

    has_pass = any(r == 1.0 for _, r, _ in live_samples)
    has_fail = any(r < 1.0 for _, r, _ in live_samples)

    # Keep all unique live samples first (up to 3 if we need to inject gold or negative, else 4)
    if has_pass and has_fail:
        chosen.extend(live_samples[:4])
    elif not has_pass:
        chosen.append((gold_text, 1.0, "gold"))
        seen_texts.add(gold_text)
        chosen.extend(live_samples[:3])
    else:
        # All live rollouts passed (1.0): keep up to 2 live passes and add structured negatives
        chosen.extend(live_samples[:2])

    # Top up to 4 completions while guaranteeing non-degenerate contrast (max==1.0, min<1.0)
    if len(chosen) < 4 or not any(r < 1.0 for _, r, _ in chosen):
        for neg_text, neg_rew, neg_src in _make_structured_negatives(task):
            if len(chosen) >= 4 and any(r < 1.0 for _, r, _ in chosen):
                break
            if neg_text not in seen_texts:
                seen_texts.add(neg_text)
                chosen.append((neg_text, neg_rew, neg_src))

    if not any(r == 1.0 for _, r, _ in chosen):
        chosen[0] = (gold_text, 1.0, "gold")

    # Ensure strictly 4 completions and non-degenerate variance
    chosen = chosen[:4]
    rewards = [round(r, 6) for _, r, _ in chosen]
    assert len(chosen) == 4, f"expected 4 completions for {task['task_id']}, got {len(chosen)}"
    assert max(rewards) > min(rewards), f"degenerate GRPO group for {task['task_id']}: {rewards}"

    return {
        "task_id": task["task_id"],
        "family": task["family"],
        "prompt_hash": task["prompt_hash"],
        "prompt": task["prompt"],
        "completions": [[{"role": "assistant", "content": txt}] for txt, _, _ in chosen],
        "rewards": rewards,
        "sources": [src for _, _, src in chosen],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build NetPolicy-Guard SFT, Eval, and real-rollout Offline GRPO datasets.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--dotenv", type=Path, default=Path(".env"))
    ap.add_argument("--model", default="nvidia/nemotron-3.5-lightning")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--sft-count", type=int, default=600)
    ap.add_argument("--grpo-count", type=int, default=250)
    ap.add_argument("--live-k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=75)
    args = ap.parse_args()

    dotenv = load_dotenv(args.dotenv)
    api_key = os.environ.get(args.api_key_env) or dotenv.get(args.api_key_env, "")
    if not api_key:
        raise SystemExit(f"Missing API key {args.api_key_env}")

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
    print("Wrote sft.jsonl, grpo_tasks.jsonl, eval_heldout.jsonl, eval_fresh_seed999.jsonl:", json.dumps(split_summary))

    t0 = time.time()
    groups: list[dict[str, Any]] = []
    effort = None if args.reasoning_effort == "default" else args.reasoning_effort
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(
                mine_grpo_group,
                t,
                args.base_url,
                api_key,
                args.model,
                args.live_k,
                args.temperature,
                args.max_tokens,
                effort,
                args.timeout,
            )
            for t in grpo_tasks
        ]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            groups.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(grpo_tasks):
                print(f"  mined {done}/{len(grpo_tasks)} GRPO groups ({time.time() - t0:.1f}s)", flush=True)

    groups.sort(key=lambda g: g["task_id"])
    write_jsonl(args.out_dir / "offline_grpo.jsonl", groups)

    live_total = sum(1 for g in groups for s in g["sources"] if s.startswith("live_"))
    live_pass = sum(1 for g in groups for s, r in zip(g["sources"], g["rewards"]) if s.startswith("live_") and r == 1.0)
    degen = sum(1 for g in groups if max(g["rewards"]) == min(g["rewards"]))
    stats = {
        "groups": len(groups),
        "total_completions": sum(len(g["completions"]) for g in groups),
        "live_rollouts_included": live_total,
        "live_rollout_passes": live_pass,
        "live_rollout_pass_rate": round(live_pass / max(1, live_total), 4),
        "degenerate_groups": degen,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print("OFFLINE_GRPO_SUMMARY:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
