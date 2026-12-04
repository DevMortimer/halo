#!/usr/bin/env python3
"""Unified generator and integrity verifier for NetPolicy-Guard (15 disjoint families)."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from families_fresh import FRESH_FAMILIES, generate_fresh_tasks
from families_heldout import HELDOUT_FAMILIES, generate_heldout_tasks
from families_train import TRAIN_FAMILIES, generate_train_tasks
from verifier import verify_completion


def assert_disjoint_splits(
    train_tasks: list[dict[str, Any]],
    heldout_tasks: list[dict[str, Any]],
    fresh_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assert 0% family, task_id, and prompt_hash overlap across train, heldout, and fresh."""
    assert set(TRAIN_FAMILIES).isdisjoint(HELDOUT_FAMILIES)
    assert set(TRAIN_FAMILIES).isdisjoint(FRESH_FAMILIES)
    assert set(HELDOUT_FAMILIES).isdisjoint(FRESH_FAMILIES)
    assert len(TRAIN_FAMILIES) == 7
    assert len(HELDOUT_FAMILIES) == 5
    assert len(FRESH_FAMILIES) == 3

    tr_fams = {t["family"] for t in train_tasks}
    ho_fams = {t["family"] for t in heldout_tasks}
    fr_fams = {t["family"] for t in fresh_tasks}
    assert tr_fams.isdisjoint(ho_fams) and tr_fams.isdisjoint(fr_fams) and ho_fams.isdisjoint(fr_fams)

    tr_h = {t["prompt_hash"] for t in train_tasks}
    ho_h = {t["prompt_hash"] for t in heldout_tasks}
    fr_h = {t["prompt_hash"] for t in fresh_tasks}
    assert tr_h.isdisjoint(ho_h) and tr_h.isdisjoint(fr_h) and ho_h.isdisjoint(fr_h)

    all_ids = [t["task_id"] for t in train_tasks + heldout_tasks + fresh_tasks]
    assert len(all_ids) == len(set(all_ids)), "duplicate task_id across splits"

    times_ms: list[float] = []
    for t in train_tasks + heldout_tasks + fresh_tasks:
        rg = verify_completion(t["gold_completion"], t)
        assert rg["passed"] and rg["reward"] == 1.0, f"gold failed {t['task_id']}: {rg}"
        times_ms.append(rg["elapsed_ms"])
        rb = verify_completion(t["broken_config"], t)
        assert not rb["passed"], f"broken passed {t['task_id']}"

    return {
        "train_count": len(train_tasks),
        "heldout_count": len(heldout_tasks),
        "fresh_count": len(fresh_tasks),
        "total_families": len(tr_fams | ho_fams | fr_fams),
        "median_verify_ms": round(statistics.median(times_ms), 3),
        "max_verify_ms": round(max(times_ms), 3),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate NetPolicy-Guard splits.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--sft-count", type=int, default=600)
    ap.add_argument("--grpo-count", type=int, default=250)
    ap.add_argument("--heldout-per-family", type=int, default=30)
    ap.add_argument("--fresh-per-family", type=int, default=10)
    ap.add_argument("--fresh-seed", type=int, default=999)
    args = ap.parse_args()

    sft_tasks = generate_train_tasks(total=args.sft_count, seed=1001, split="train_sft", idx_offset=0)
    grpo_tasks = generate_train_tasks(total=args.grpo_count, seed=2002, split="train_grpo", idx_offset=5000)
    # Guarantee 0% prompt overlap between sft_tasks and grpo_tasks as well
    sft_hashes = {t["prompt_hash"] for t in sft_tasks}
    assert sft_hashes.isdisjoint({t["prompt_hash"] for t in grpo_tasks}), "sft/grpo overlap"

    heldout_tasks = generate_heldout_tasks(per_family=args.heldout_per_family, seed=202612)
    fresh_tasks = generate_fresh_tasks(per_family=args.fresh_per_family, seed=args.fresh_seed)

    summary = assert_disjoint_splits(sft_tasks + grpo_tasks, heldout_tasks, fresh_tasks)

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
    write_jsonl(args.out_dir / f"eval_fresh_seed{args.fresh_seed}.jsonl", fresh_tasks)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
