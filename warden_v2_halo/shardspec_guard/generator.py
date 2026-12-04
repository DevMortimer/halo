"""Core task finalizer and deterministic multi-family generator for ShardSpec-Guard."""

from __future__ import annotations

import copy
from typing import Any

from common import (
    MESH_AXES,
    build_task_messages,
    compute_prompt_hash,
    compute_spec_fingerprint,
    format_gold_completion,
    normalize_placement,
    normalize_placement_ints,
)
from verifier import verify_completion


def make_step(
    op_id: str,
    pre: str = "none",
    wp: dict[str, str] | None = None,
    post: str = "none",
) -> dict[str, Any]:
    return {
        "op_id": op_id,
        "pre_collective": pre,
        "weight_placement": normalize_placement(wp) if wp is not None else None,
        "post_collective": post,
    }


def pdict(**kwargs: str) -> dict[str, str]:
    base = {a: "R" for a in MESH_AXES}
    base.update(kwargs)
    return base


def finalize_task(
    task_id: str,
    family: str,
    spec_base: dict[str, Any],
    gold_plan: list[dict[str, Any]],
    broken_plan: list[dict[str, Any]],
    *,
    hbm_slack: float = 1.04,
    comm_slack: float = 1.02,
) -> dict[str, Any]:
    """Compute tight exact HBM/comm budgets from gold_plan, verify gold passes (Tier 5) & broken fails."""
    spec = copy.deepcopy(spec_base)
    spec["mesh"] = normalize_placement_ints(spec["mesh"])
    spec["input_placement"] = normalize_placement(spec["input_placement"])
    spec["required_out_placement"] = normalize_placement(spec["required_out_placement"])
    spec["elem_bytes"] = int(spec.get("elem_bytes", 2))
    spec["hbm_cap_bytes"] = 10**15
    spec["comm_budget_bytes"] = 10**15

    gold_text = format_gold_completion(gold_plan)
    probe = verify_completion(gold_text, {"spec": spec})
    if not probe["passed"]:
        raise AssertionError(f"Gold plan failed probe for {task_id} ({family}): {probe['failures']}")
    if probe.get("numerical_check") != "exact_match":
        raise AssertionError(f"Gold plan numerical check was {probe.get('numerical_check')} for {task_id}")

    gold_hbm = int(probe["peak_hbm_bytes"])
    gold_comm = int(probe["total_comm_bytes"])
    spec["hbm_cap_bytes"] = max(gold_hbm, int(gold_hbm * hbm_slack))
    spec["comm_budget_bytes"] = max(gold_comm, int(gold_comm * comm_slack))

    gold_check = verify_completion(gold_text, {"spec": spec})
    assert gold_check["passed"] and gold_check["tier"] == 5, f"Gold re-check failed for {task_id}: {gold_check}"

    broken_text = format_gold_completion(broken_plan)
    broken_check = verify_completion(broken_text, {"spec": spec})
    if broken_check["passed"]:
        raise AssertionError(f"Broken plan unexpectedly PASSED for {task_id} ({family})!")

    messages = build_task_messages(spec, broken_plan)
    return {
        "task_id": task_id,
        "family": family,
        "spec": spec,
        "broken_plan": broken_plan,
        "gold_plan": gold_plan,
        "gold_completion": gold_text,
        "gold_metrics": {
            "peak_hbm_bytes": gold_hbm,
            "total_comm_bytes": gold_comm,
            "verify_ms": round(gold_check["elapsed_ms"], 4),
        },
        "broken_tier": int(broken_check["tier"]),
        "broken_failures": broken_check["failures"][:4],
        "prompt": messages,
        "prompt_hash": compute_prompt_hash(messages),
        "spec_fingerprint": compute_spec_fingerprint(spec),
    }
