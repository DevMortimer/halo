"""Split integrity assertions and JSONL writer for ChronoPlan-Guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from verifier import verify_completion


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def assert_disjoint_splits(
    train_tasks: list[dict[str, Any]],
    heldout_tasks: list[dict[str, Any]],
    fresh_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify 15 disjoint families (7/5/3), 0% hash/spec overlap, 100% gold pass, 0% broken pass."""
    f_train = {t["family"] for t in train_tasks}
    f_held = {t["family"] for t in heldout_tasks}
    f_fresh = {t["family"] for t in fresh_tasks}

    assert len(f_train) == 7, f"expected 7 train families, got {len(f_train)}"
    assert len(f_held) == 5, f"expected 5 heldout families, got {len(f_held)}"
    assert len(f_fresh) == 3, f"expected 3 fresh families, got {len(f_fresh)}"
    assert f_train.isdisjoint(f_held), f"train/heldout overlap: {f_train & f_held}"
    assert f_train.isdisjoint(f_fresh), f"train/fresh overlap: {f_train & f_fresh}"
    assert f_held.isdisjoint(f_fresh), f"heldout/fresh overlap: {f_held & f_fresh}"

    h_train = {t["prompt_hash"] for t in train_tasks}
    h_held = {t["prompt_hash"] for t in heldout_tasks}
    h_fresh = {t["prompt_hash"] for t in fresh_tasks}
    assert h_train.isdisjoint(h_held), "prompt_hash overlap train vs heldout"
    assert h_train.isdisjoint(h_fresh), "prompt_hash overlap train vs fresh"
    assert h_held.isdisjoint(h_fresh), "prompt_hash overlap heldout vs fresh"

    s_train = {t["spec_fingerprint"] for t in train_tasks}
    s_held = {t["spec_fingerprint"] for t in heldout_tasks}
    s_fresh = {t["spec_fingerprint"] for t in fresh_tasks}
    assert s_train.isdisjoint(s_held), "spec_fingerprint overlap train vs heldout"
    assert s_train.isdisjoint(s_fresh), "spec_fingerprint overlap train vs fresh"
    assert s_held.isdisjoint(s_fresh), "spec_fingerprint overlap heldout vs fresh"

    for split_name, tasks in (("train", train_tasks), ("heldout", heldout_tasks), ("fresh", fresh_tasks)):
        for t in tasks:
            vg = verify_completion(t["gold_completion"], t)
            assert vg["passed"] and vg["reward"] == 1.0, f"gold failed in {split_name} {t['task_id']}: {vg}"
            vb = verify_completion({"schedule": t["broken_schedule"]}, t)
            assert not vb["passed"], f"broken passed in {split_name} {t['task_id']}"

    return {
        "train_families": sorted(f_train),
        "heldout_families": sorted(f_held),
        "fresh_families": sorted(f_fresh),
        "total_families": len(f_train | f_held | f_fresh),
        "train_count": len(train_tasks),
        "heldout_count": len(heldout_tasks),
        "fresh_count": len(fresh_tasks),
        "family_overlap": 0,
        "prompt_hash_overlap": 0,
        "spec_fingerprint_overlap": 0,
    }
