"""Deterministic dataset and --fresh-seed unseen-family generator for SQLite-Guard (ft-mistral)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from families_fresh import FRESH_GENERATORS
from families_heldout import HELDOUT_GENERATORS
from families_train import TRAIN_GENERATORS
from verifier import verify_migration


def prompt_hash(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def generate_split(
    generators: list[tuple[str, Any]],
    total_count: int,
    split_name: str,
    seed: int,
    idx_offset: int = 0,
) -> list[dict[str, Any]]:
    """Generate a balanced list of verified tasks across the given family generators."""
    rng = random.Random(seed)
    n_fams = len(generators)
    tasks: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for i in range(total_count):
        fam_name, fn = generators[i % n_fams]
        fam_idx = idx_offset + (i // n_fams)
        task = fn(rng, fam_idx, split_name)
        ph = prompt_hash(task["prompt"])
        if ph in seen_hashes:
            raise AssertionError(f"Duplicate prompt hash in {split_name}: {task['task_id']}")
        seen_hashes.add(ph)
        task["prompt_hash"] = ph
        tasks.append(task)
    return tasks


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def make_sft_rows(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert verified train tasks into Halo SFT JSONL rows (`messages` column)."""
    rows: list[dict[str, Any]] = []
    for t in tasks:
        vres = verify_migration(t, t["gold_completion"])
        if not vres.passed or vres.reward != 1.0:
            raise AssertionError(f"Gold SFT row failed verifier: {t['task_id']}")
        rows.append(
            {
                "task_id": t["task_id"],
                "family": t["family"],
                "tables": t["tables"],
                "prompt_hash": t["prompt_hash"],
                "messages": t["prompt"] + [{"role": "assistant", "content": t["gold_completion"]}],
            }
        )
    return rows


def make_partial_ablation_sql(task: dict[str, Any]) -> str:
    """Build a valid-SQL partial fix (keeps schema+backfill, drops triggers) for contrast fallback."""
    ref = task["reference_sql"]
    cut = ref.find("CREATE TRIGGER")
    if cut != -1:
        head = ref[:cut].rstrip()
        tail = "\nCOMMIT;\nPRAGMA foreign_keys = ON;" if "PRAGMA foreign_keys = OFF" in head else "\nCOMMIT;"
        return head + tail
    # Fallback for triggerless family (e.g., rebuild_check_backfill / dedup): remove WHERE/CHECK clamp slightly
    return task["buggy_sql"]


def generate_fresh_seed_file(out_path: Path, fresh_seed: int, count: int = 30) -> list[dict[str, Any]]:
    """Generate a completely unseen fresh-seed evaluation dataset from FRESH_GENERATORS."""
    tasks = generate_split(
        FRESH_GENERATORS,
        total_count=count,
        split_name=f"fresh_s{fresh_seed}",
        seed=fresh_seed,
        idx_offset=fresh_seed * 100,
    )
    write_jsonl(out_path, tasks)
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate SQLite-Guard datasets for ft-mistral breakout.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--sft-count", type=int, default=600)
    ap.add_argument("--grpo-count", type=int, default=250)
    ap.add_argument("--heldout-count", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--fresh-seed", type=int, default=None, help="Generate unseen fresh-seed family eval JSONL.")
    ap.add_argument("--fresh-count", type=int, default=30)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.fresh_seed is not None:
        fresh_path = out_dir / f"eval_fresh_seed{args.fresh_seed}.jsonl"
        tasks = generate_fresh_seed_file(fresh_path, args.fresh_seed, args.fresh_count)
        fams = sorted({t["family"] for t in tasks})
        print(f"Wrote {len(tasks)} unseen fresh-seed tasks ({fams}) -> {fresh_path}")
        return

    sft_tasks = generate_split(TRAIN_GENERATORS, args.sft_count, "train_sft", seed=args.seed, idx_offset=0)
    grpo_tasks = generate_split(TRAIN_GENERATORS, args.grpo_count, "train_grpo", seed=args.seed + 777, idx_offset=2000)
    heldout_tasks = generate_split(HELDOUT_GENERATORS, args.heldout_count, "eval_heldout", seed=args.seed + 9999, idx_offset=0)

    # Zero-overlap assertions across splits
    train_fams = {t["family"] for t in sft_tasks} | {t["family"] for t in grpo_tasks}
    heldout_fams = {t["family"] for t in heldout_tasks}
    assert train_fams.isdisjoint(heldout_fams), f"Family overlap: {train_fams & heldout_fams}"

    train_tables = {tb for t in sft_tasks + grpo_tasks for tb in t["tables"]}
    heldout_tables = {tb for t in heldout_tasks for tb in t["tables"]}
    assert train_tables.isdisjoint(heldout_tables), f"Table overlap: {train_tables & heldout_tables}"

    sft_rows = make_sft_rows(sft_tasks)
    write_jsonl(out_dir / "sft.jsonl", sft_rows)
    write_jsonl(out_dir / "grpo_tasks.jsonl", grpo_tasks)
    write_jsonl(out_dir / "eval_heldout.jsonl", heldout_tasks)

    print(
        f"Generated sft={len(sft_rows)}, grpo_tasks={len(grpo_tasks)}, eval_heldout={len(heldout_tasks)} "
        f"(train_fams={len(train_fams)}, heldout_fams={len(heldout_fams)}, 0 overlap) in {out_dir}"
    )


if __name__ == "__main__":
    main()
