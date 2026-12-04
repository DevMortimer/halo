"""3 disjoint unseen fresh-seed families for ShardSpec-Guard (--fresh-seed 999)."""

from __future__ import annotations

import random
from typing import Any

from generator import finalize_task, make_step, pdict

FRESH_FAMILIES = (
    "fresh_looped_core_reentry",
    "fresh_dual_alltoall_attn_moe",
    "fresh_double_transpose_partial_trap",
)

UNITS = (128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 896, 1024)


def _gen_looped_core_reentry(rng: random.Random, idx: int) -> dict[str, Any]:
    """Inspired by Inkling-2-Mini's 3-pass looped core (layers 6-17): P+O re-entry -> SP norm -> QKV -> transpose -> view."""
    dp = rng.choice([2, 4])
    tp = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    qkv = 3 * h
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="O", tp="P"),
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "qkv_proj", "weight": {"name": "w_loop_qkv", "shape": [h, qkv]}},
            {"op_id": "op2", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op3", "op": "reshape", "params": {"shape": [b, qkv, s]}},
        ],
        "required_out_placement": pdict(dp="R", tp="S1"),
    }
    gold = [
        make_step("op0", "broadcast(dp);reduce_scatter(tp,1)", None, "all_gather(tp)"),
        make_step("op1", "none", pdict(tp="S1"), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "contiguous", None, "none"),
    ]
    broken = [
        make_step("op0", "all_reduce(tp)", None, "none"),
        make_step("op1", "none", pdict(tp="S1"), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", None, "none"),
    ]
    return finalize_task(f"fresh_looped_core_reentry_{idx:04d}", "fresh_looped_core_reentry", spec, gold, broken)


def _gen_dual_alltoall_attn_moe(rng: random.Random, idx: int) -> dict[str, Any]:
    cp = 2
    ep = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    e = ep * rng.choice([1, 2])
    t = max(cp, ep) * unit * rng.choice([1, 2])
    h = max(cp, ep) * unit
    ff = h * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": 1, "tp": 1, "cp": cp, "ep": ep},
        "elem_bytes": elem,
        "input_shape": [e, t, h],
        "input_placement": pdict(cp="S1", ep="S2"),
        "ops": [
            {"op_id": "op0", "op": "softmax"},
            {"op_id": "op1", "op": "swiglu_expert", "weight": {"name": "w_dual_moe", "shape": [e, h, ff]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_dual_out", "shape": [ff, h]}},
            {"op_id": "op3", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(cp="S1", ep="S0"),
    }
    gold = [
        make_step("op0", "all_to_all(ep,0)", None, "none"),
        make_step("op1", "none", pdict(ep="S0"), "none"),
        make_step("op2", "none", pdict(), "none"),
        make_step("op3", "none", None, "none"),
    ]
    broken = [
        make_step("op0", "all_gather(ep)", None, "none"),
        make_step("op1", "none", pdict(ep="R"), "none"),
        make_step("op2", "none", pdict(ep="S0"), "none"),
        make_step("op3", "none", None, "none"),
    ]
    return finalize_task(f"fresh_dual_alltoall_attn_moe_{idx:04d}", "fresh_dual_alltoall_attn_moe", spec, gold, broken)


def _gen_double_transpose_partial_trap(rng: random.Random, idx: int) -> dict[str, Any]:
    dp = rng.choice([1, 2])
    tp = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = max(2, dp * rng.choice([1, 2]))
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    d_out = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0" if dp > 1 else "R", tp="S2"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_row", "shape": [h, h]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op3", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op4", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op5", "op": "matmul", "weight": {"name": "w_col", "shape": [h, d_out]}},
            {"op_id": "op6", "op": "softmax"},
        ],
        "required_out_placement": pdict(dp="S0" if dp > 1 else "R", tp="S1"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S0"), "reduce_scatter(tp,1)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "contiguous", None, "none"),
        make_step("op4", "none", None, "all_gather(tp)"),
        make_step("op5", "none", pdict(tp="S1"), "all_to_all(tp,1)"),
        make_step("op6", "none", None, "none"),
    ]
    broken = [
        make_step("op0", "none", pdict(tp="S0"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", None, "none"),
        make_step("op5", "none", pdict(tp="S1"), "none"),
        make_step("op6", "none", None, "none"),
    ]
    return finalize_task(f"fresh_double_transpose_partial_trap_{idx:04d}", "fresh_double_transpose_partial_trap", spec, gold, broken)


_BUILDERS = {
    "fresh_looped_core_reentry": _gen_looped_core_reentry,
    "fresh_dual_alltoall_attn_moe": _gen_dual_alltoall_attn_moe,
    "fresh_double_transpose_partial_trap": _gen_double_transpose_partial_trap,
}


def generate_fresh_tasks(per_family: int = 10, seed: int = 999) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for fam in FRESH_FAMILIES:
        n_fam = 0
        idx = 0
        while n_fam < per_family:
            task = _BUILDERS[fam](rng, idx)
            idx += 1
            if task["prompt_hash"] in seen_hashes:
                continue
            seen_hashes.add(task["prompt_hash"])
            tasks.append(task)
            n_fam += 1
    return tasks
