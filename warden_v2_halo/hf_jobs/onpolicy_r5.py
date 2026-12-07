#!/usr/bin/env python3
"""On-policy Stage-1 harvest for ft-nemotron-r5 Stage 2: samples the Stage-1 SFT adapter on the 240 GRPO tasks and builds offline GRPO groups.

Per task: K=4 samples at temperature 0.7 with thinking disabled, served by vLLM from the Stage-1 adapter on the same GPU. The simulator
scores every sample. A group holds 4 distinct policy blocks: verified answers (the adapter's own winners first, then the task's
simulator-proven gold) next to the adapter's REAL failures (duplicate priorities, dropped tgw routes, leaked UDP ingress, ...).
A task the adapter solved 4 times has no failure to learn from, so it makes no group; no negative is ever made up.

Run on the training GPU: python3 r5/onpolicy_r5.py --adapter-dir <stage1 adapter> --tasks r5/grpo_prompts_r5.jsonl --out out/r5/grpo_r5.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG_NG = ROOT / "pkg/warden_v2_halo/netpolicy_guard"
PKG_JOBS = ROOT / "pkg/warden_v2_halo/hf_jobs"
for _p in (HERE, PKG_NG, PKG_JOBS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import prompt_sha256  # noqa: E402
from harvest_r3_winners_netpolicy import GROUP_SIZE, is_policy_only, policy_block, read_jsonl, write_jsonl  # noqa: E402
from verifier import verify_completion  # noqa: E402

K_SAMPLES = 4
TEMPERATURE = 0.7
MAX_COMPLETION_CHARS = 6200  # the r5 GRPO recipe trains completions up to 3072 tokens; chars per token is about 2.0 on these policies
SOURCES = ("onpolicy_winner", "gold", "onpolicy_failure")
MIN_GROUPS = 16  # fewer contrast groups than this and Stage 2 is skipped: the Stage-1 adapter ships alone


def failure_tag(failures: list[str]) -> str:
    """The first verifier failure of a sample reduced to the mistake class the order tracks."""
    text = " | ".join(failures)
    if "duplicate priority" in text:
        return "dup_priority"
    if "(expected tgw)" in text or re.search(r"route \S+ failed", text):
        return "tgw_dropped"
    if "ingress leaked" in text and "/udp" in text:
        return "ingress_udp_leak"
    for needle, tag in (("leaked", "deny_leak"), ("denied", "allow_blocked"), ("shadowed_rules", "shadowed"), ("least_privilege", "least_privilege"), ("dead_routes", "dead_routes"),
                        ("mismatch", "schema"), ("invalid", "schema"), ("exceeds", "schema")):
        if needle in text:
            return tag
    return "other"


def build_group(task: dict[str, Any], samples: list[str | None]) -> tuple[dict[str, Any] | None, Counter]:
    """(group or None, tags of the distinct real failures seen). The group is None when no sample failed or fewer than 4 distinct answers exist."""
    wins: list[tuple[str, str]] = []
    misses: dict[str, tuple[float, str]] = {}
    for text in samples:
        block = policy_block(text) if text else None
        if block is None or len(block) > MAX_COMPLETION_CHARS:
            continue
        verdict = verify_completion(block, task)
        if verdict["passed"]:
            if all(block != w for w, _ in wins):
                wins.append((block, "onpolicy_winner"))
        else:
            misses.setdefault(block, (float(verdict["reward"]), failure_tag(verdict["failures"])))
    tags = Counter(tag for _, tag in misses.values())
    if not misses:
        return None, tags
    if all(task["gold_completion"] != w for w, _ in wins):
        wins.append((task["gold_completion"], "gold"))
    order = sorted(misses, key=lambda b: (-misses[b][0], len(b), b))  # the closest misses first: the hardest contrast
    n_miss = min(len(order), GROUP_SIZE // 2)
    n_win = min(len(wins), GROUP_SIZE - n_miss)
    n_miss = min(len(order), GROUP_SIZE - n_win)
    if n_win < 1 or n_miss < 1 or n_win + n_miss < GROUP_SIZE:
        return None, tags
    picked = wins[:n_win] + [(m, "onpolicy_failure") for m in order[:n_miss]]
    verdicts = [verify_completion(t, task) for t, _ in picked]
    return {
        "task_id": task["task_id"], "family": task["family"], "prompt_hash": task["prompt_hash"], "prompt": task["prompt"],
        "completions": [[{"role": "assistant", "content": t}] for t, _ in picked],
        # Strict binary pass/fail rewards guarantee 0% positive advantage on passed == False under both z_norm and quantile_norm;
        # raw partial-credit simulator scores stay in raw_rewards for diagnostics.
        "rewards": [1.0 if v["passed"] else 0.0 for v in verdicts],
        "raw_rewards": [round(float(v["reward"]), 6) for v in verdicts],
        "sources": [src for _, src in picked],
    }, tags


def harvest(tasks: list[dict[str, Any]], sample: Callable[[list[dict[str, str]], float, int], str | None], *, k: int = K_SAMPLES, temperature: float = TEMPERATURE,
            workers: int = 32) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """k samples per task through `sample(messages, temperature, seed)`; returns the groups and the receipt body."""
    def one(job: tuple[int, int]) -> tuple[int, str | None]:
        ti, j = job
        return ti, sample(tasks[ti]["prompt"], temperature, 1000 * (ti + 1) + j)

    drawn: dict[int, list[str | None]] = {i: [] for i in range(len(tasks))}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for ti, text in pool.map(one, [(i, j) for i in range(len(tasks)) for j in range(k)]):
            drawn[ti].append(text)
    groups, tags, solved, per_family = [], Counter(), 0, Counter()
    for i, task in enumerate(tasks):
        verdicts = [verify_completion(t, task)["passed"] if t else False for t in drawn[i]]
        solved += all(verdicts) and len(verdicts) == k
        group, t = build_group(task, drawn[i])
        tags.update(t)
        if group:
            groups.append(group)
            per_family[task["family"]] += 1
    samples = [t for ts in drawn.values() for t in ts]
    passes = sum(verify_completion(t, tasks[i])["passed"] for i, ts in drawn.items() for t in ts if t)
    return groups, {
        "tasks": len(tasks), "k": k, "temperature": temperature, "samples": len(samples), "empty_samples": sum(1 for t in samples if not t), "sample_pass_rate": round(passes / max(1, len(samples)), 4),
        "tasks_solved_all_k": solved, "groups": len(groups), "groups_per_family": dict(sorted(per_family.items())), "failure_tags": dict(sorted(tags.items())),
        "group_sources": dict(sorted(Counter(s for g in groups for s in g["sources"]).items())),
    }


def validate_r5_grpo(groups_path: Path, tasks_path: Path, forbidden: set[str], sft_hashes: set[str] = frozenset()) -> dict[str, Any]:
    """Proves every group again before it is trained on: its prompt is a GRPO task, outside every frozen split and the SFT corpus, 4 distinct policy blocks,
    every reward the simulator's, at least one pass and one failure, and each failure is a real on-policy sample."""
    by_id = {t["task_id"]: t for t in read_jsonl(tasks_path)}
    rows = read_jsonl(groups_path)
    assert rows, f"{groups_path.name} has no groups"
    counts: Counter = Counter()
    for n, row in enumerate(rows, 1):
        where = f"{groups_path.name}:{n} {row.get('task_id')}"
        task = by_id.get(row["task_id"])
        assert task is not None and task["split"] == "grpo_r5", f"{where}: not a GRPO task"
        assert row["prompt"] == task["prompt"] and row["prompt_hash"] == task["prompt_hash"] == prompt_sha256(row["prompt"]), f"{where}: prompt mismatch"
        assert row["prompt_hash"] not in forbidden and row["prompt_hash"] not in sft_hashes, f"{where}: prompt overlaps a frozen split or the SFT corpus"
        texts = [c[0]["content"] for c in row["completions"]]
        assert len(texts) == len(row["rewards"]) == len(row["sources"]) == GROUP_SIZE and len(set(texts)) == GROUP_SIZE, f"{where}: not {GROUP_SIZE} distinct answers"
        verdicts = [verify_completion(t, task) for t in texts]
        assert all(float(r) == (1.0 if v["passed"] else 0.0) for v, r in zip(verdicts, row["rewards"])), f"{where}: reward must be strict binary 1.0/0.0 by passed"
        if "raw_rewards" in row:
            assert all(abs(float(v["reward"]) - float(r)) < 1e-5 for v, r in zip(verdicts, row["raw_rewards"])), f"{where}: raw_reward is not the simulator's"
        mean_r = sum(float(r) for r in row["rewards"]) / len(row["rewards"])
        assert all(float(r) - mean_r <= 0.0 for v, r in zip(verdicts, row["rewards"]) if not v["passed"]), f"{where}: strict fail got positive advantage"
        assert any(v["passed"] for v in verdicts) and not all(v["passed"] for v in verdicts) and max(row["rewards"]) > min(row["rewards"]), f"{where}: degenerate group"
        assert all(s in SOURCES and (s == "onpolicy_failure") == (not v["passed"]) for s, v in zip(row["sources"], verdicts)), f"{where}: source"
        assert all(is_policy_only(t) for t in texts), f"{where}: an answer is not the policy block alone"
        counts.update(f"source_{s}" for s in row["sources"])
        counts.update(f"failure_{failure_tag(v['failures'])}" for s, v in zip(row["sources"], verdicts) if s == "onpolicy_failure")
    return {"groups": len(rows), "distinct_prompts": len({r["prompt_hash"] for r in rows}), "completions": GROUP_SIZE * len(rows), "degenerate_groups": 0, "synthetic_negatives": 0,
            "overlap_count": 0, "simulator_mismatches": 0, "sha256": hashlib.sha256(groups_path.read_bytes()).hexdigest(), **dict(sorted(counts.items()))}


def main() -> int:
    from harvest_r3_winners_netpolicy import VLLM_URL, VllmSampler, serve_adapter, stop_server, wait_health  # noqa: PLC0415

    ap = argparse.ArgumentParser(description="Sample the Stage-1 adapter on the GRPO tasks and write verified contrast groups.")
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, default=HERE / "grpo_prompts_r5.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=3072)
    args = ap.parse_args()

    tasks = read_jsonl(args.tasks)
    started = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    served = args.work_dir / "stage1_sft"
    shutil.copytree(args.adapter_dir, served, dirs_exist_ok=True)
    log = args.work_dir / "vllm_onpolicy_r5.log"
    server, command = serve_adapter("stage1_sft", served, log)
    try:
        healthy_s = wait_health(server, log)
        sampler = VllmSampler(f"{VLLM_URL}/v1", "stage1_sft", args.max_tokens, 600)
        groups, body = harvest(tasks, sampler, workers=args.workers)
    finally:
        stop_server(server)
    write_jsonl(args.out, groups)
    receipt = {"round": "r5", "stage": "onpolicy_harvest", "serve_command": command, "server_healthy_seconds": healthy_s, "wall_seconds": round(time.time() - started, 1),
               "sampler": dict(sampler.stats), "usd_modal": 0.0, **body}
    (args.receipt or args.out.with_name("onpolicy_receipt_r5.json")).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0  # fewer than MIN_GROUPS groups is not a failure: the train script reads the receipt and ships the Stage-1 adapter alone


if __name__ == "__main__":
    raise SystemExit(main())
