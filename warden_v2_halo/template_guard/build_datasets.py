#!/usr/bin/env python3
"""Build all deterministic TemplateGuard splits (600 SFT, 250 GRPO tasks, 30 val, 150 heldout, 30 fresh-999)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))

from families_fresh import FRESH_GENERATORS
from families_heldout import HELDOUT_GENERATORS
from families_train import TRAIN_GENERATORS
from generator import assert_disjoint_splits, generate_split, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description="Build deterministic TemplateGuard datasets.")
    ap.add_argument("--out-dir", type=Path, default=PKG_DIR)
    ap.add_argument("--sft-count", type=int, default=600)
    ap.add_argument("--grpo-count", type=int, default=250)
    ap.add_argument("--val-count", type=int, default=30)
    ap.add_argument("--heldout-count", type=int, default=150)
    ap.add_argument("--fresh-count", type=int, default=30)
    args = ap.parse_args()

    used_hashes: set[str] = set()

    sft_tasks = generate_split(
        TRAIN_GENERATORS,
        total_count=args.sft_count,
        split_name="train_sft",
        seed=1001,
        idx_offset=0,
        forbidden_hashes=used_hashes,
    )
    used_hashes.update(t["prompt_hash"] for t in sft_tasks)

    grpo_tasks = generate_split(
        TRAIN_GENERATORS,
        total_count=args.grpo_count,
        split_name="train_grpo",
        seed=2002,
        idx_offset=5000,
        forbidden_hashes=used_hashes,
    )
    used_hashes.update(t["prompt_hash"] for t in grpo_tasks)

    val_tasks = generate_split(
        TRAIN_GENERATORS,
        total_count=args.val_count,
        split_name="val_s777",
        seed=777,
        idx_offset=9000,
        forbidden_hashes=used_hashes,
    )
    used_hashes.update(t["prompt_hash"] for t in val_tasks)

    heldout_tasks = generate_split(
        HELDOUT_GENERATORS,
        total_count=args.heldout_count,
        split_name="heldout",
        seed=202612,
        idx_offset=10000,
        forbidden_hashes=used_hashes,
    )
    used_hashes.update(t["prompt_hash"] for t in heldout_tasks)

    fresh_tasks = generate_split(
        FRESH_GENERATORS,
        total_count=args.fresh_count,
        split_name="fresh_s999",
        seed=999,
        idx_offset=99900,
        forbidden_hashes=used_hashes,
    )

    summary = assert_disjoint_splits(sft_tasks + grpo_tasks + val_tasks, heldout_tasks, fresh_tasks)

    sft_rows = [
        {
            "task_id": t["task_id"],
            "family": t["family"],
            "protocol_tokens": t["protocol_tokens"],
            "prompt_hash": t["prompt_hash"],
            "messages": t["prompt"] + [{"role": "assistant", "content": t["gold_completion"]}],
        }
        for t in sft_tasks
    ]

    write_jsonl(args.out_dir / "sft.jsonl", sft_rows)
    write_jsonl(args.out_dir / "grpo_tasks.jsonl", grpo_tasks)
    write_jsonl(args.out_dir / "val_train_seed777.jsonl", val_tasks)
    write_jsonl(args.out_dir / "eval_heldout.jsonl", heldout_tasks)
    write_jsonl(args.out_dir / "eval_fresh_seed999.jsonl", fresh_tasks)

    print("Built TemplateGuard splits:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
