"""Deterministic split generator and strict disjointness validator for TemplateGuard."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

from verifier import verify_template


def generate_split(
    generators: list[tuple[str, Callable[[random.Random, str, str], dict[str, Any]]]],
    *,
    total_count: int,
    split_name: str,
    seed: int,
    idx_offset: int = 0,
    forbidden_hashes: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate a balanced split across families with 100% gold pass and 0% buggy pass."""
    rng = random.Random(seed)
    seen_hashes: set[str] = set(forbidden_hashes or ())
    tasks: list[dict[str, Any]] = []
    n_fam = len(generators)

    for i in range(total_count):
        fam_name, fn = generators[i % n_fam]
        task_id = f"tg_{split_name}_{idx_offset + i:05d}_{fam_name}"
        task: dict[str, Any] | None = None

        for attempt in range(40):
            sub_rng = random.Random(rng.randrange(1 << 60))
            cand = fn(sub_rng, task_id, split_name)
            if cand["prompt_hash"] in seen_hashes:
                continue
            g_res = verify_template(cand, cand["gold_completion"])
            if not g_res.passed:
                raise RuntimeError(
                    f"Gold template failed verification for {task_id}: {g_res.failure_reasons}"
                )
            b_res = verify_template(cand, f"```jinja\n{cand['buggy_template']}\n```")
            if b_res.passed:
                continue
            task = cand
            break

        if task is None:
            raise RuntimeError(f"Could not generate unique valid task for {task_id} after 40 attempts")

        seen_hashes.add(task["prompt_hash"])
        tasks.append(task)

    return tasks


def assert_disjoint_splits(
    train_tasks: list[dict[str, Any]],
    heldout_tasks: list[dict[str, Any]],
    fresh_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assert 0% overlap in families, protocol tokens, and prompt hashes across splits."""
    train_fams = {t["family"] for t in train_tasks}
    held_fams = {t["family"] for t in heldout_tasks}
    fresh_fams = {t["family"] for t in fresh_tasks}
    assert train_fams.isdisjoint(held_fams), f"Train/heldout family overlap: {train_fams & held_fams}"
    assert train_fams.isdisjoint(fresh_fams), f"Train/fresh family overlap: {train_fams & fresh_fams}"
    assert held_fams.isdisjoint(fresh_fams), f"Heldout/fresh family overlap: {held_fams & fresh_fams}"

    train_toks = {tok for t in train_tasks for tok in t["protocol_tokens"]}
    held_toks = {tok for t in heldout_tasks for tok in t["protocol_tokens"]}
    fresh_toks = {tok for t in fresh_tasks for tok in t["protocol_tokens"]}
    assert train_toks.isdisjoint(held_toks), f"Train/heldout token overlap: {train_toks & held_toks}"
    assert train_toks.isdisjoint(fresh_toks), f"Train/fresh token overlap: {train_toks & fresh_toks}"
    assert held_toks.isdisjoint(fresh_toks), f"Heldout/fresh token overlap: {held_toks & fresh_toks}"

    train_h = {t["prompt_hash"] for t in train_tasks}
    held_h = {t["prompt_hash"] for t in heldout_tasks}
    fresh_h = {t["prompt_hash"] for t in fresh_tasks}
    assert len(train_h) == len(train_tasks), "Duplicate prompt_hash inside train split"
    assert len(held_h) == len(heldout_tasks), "Duplicate prompt_hash inside heldout split"
    assert len(fresh_h) == len(fresh_tasks), "Duplicate prompt_hash inside fresh split"
    assert train_h.isdisjoint(held_h)
    assert train_h.isdisjoint(fresh_h)
    assert held_h.isdisjoint(fresh_h)

    return {
        "train_count": len(train_tasks),
        "heldout_count": len(heldout_tasks),
        "fresh_count": len(fresh_tasks),
        "train_families": sorted(train_fams),
        "heldout_families": sorted(held_fams),
        "fresh_families": sorted(fresh_fams),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
