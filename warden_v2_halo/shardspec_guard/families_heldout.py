"""5 disjoint held-out families for ShardSpec-Guard (calibrated difficulty gradient across unseen topologies)."""

from __future__ import annotations

import random
from typing import Any

from generator import finalize_task, make_step, pdict

HELDOUT_FAMILIES = (
    "heldout_sp_qkv_transpose_norm",
    "heldout_moe_ep_tp_hybrid",
    "heldout_cp_softmax_transpose_bridge",
    "heldout_owner0_broadcast_sp_cascade",
    "heldout_4d_mesh_hbm_squeeze",
)

UNITS = (128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 896, 1024)


def _gen_sp_qkv_transpose_norm(rng: random.Random, idx: int) -> dict[str, Any]:
    """2-bug unseen combo: transpose->contiguous->reshape view + row-parallel reduce_scatter(tp,1) -> rmsnorm."""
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
        "input_placement": pdict(dp="S0", tp="R"),
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, qkv]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "reshape", "params": {"shape": [b, qkv, s]}},
            {"op_id": "op3", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_out", "shape": [qkv, h]}},
            {"op_id": "op5", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "contiguous", None, "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", pdict(tp="S0"), "reduce_scatter(tp,1)"),
        make_step("op5", "none", None, "none"),
    ]
    broken = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", pdict(tp="S0"), "all_reduce(tp)"),
        make_step("op5", "none", None, "none"),
    ]
    return finalize_task(f"heldout_sp_qkv_transpose_norm_{idx:04d}", "heldout_sp_qkv_transpose_norm", spec, gold, broken)


def _gen_moe_ep_tp_hybrid(rng: random.Random, idx: int) -> dict[str, Any]:
    """2-bug unseen hybrid EP+TP: all_to_all(ep,0) dispatch + swiglu_expert + row-parallel reduce_scatter(tp,1)."""
    tp = rng.choice([2, 4])
    ep = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    e = ep * rng.choice([1, 2])
    t = max(tp, ep) * unit * rng.choice([1, 2])
    h = tp * unit
    ff = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": 1, "tp": tp, "cp": 1, "ep": ep},
        "elem_bytes": elem,
        "input_shape": [e, t, h],
        "input_placement": pdict(tp="R", ep="S1"),
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_exp_up", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_exp_dn", "shape": [ff, h]}},
            {"op_id": "op2", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(tp="S1", ep="S0"),
    }
    gold = [
        make_step("op0", "all_to_all(ep,0)", pdict(tp="S2", ep="S0"), "none"),
        make_step("op1", "none", pdict(tp="S0"), "reduce_scatter(tp,1)"),
        make_step("op2", "none", None, "none"),
    ]
    broken = [
        make_step("op0", "all_gather(ep)", pdict(tp="S2", ep="S0"), "none"),
        make_step("op1", "none", pdict(tp="S0"), "all_reduce(tp)"),
        make_step("op2", "none", None, "none"),
    ]
    return finalize_task(f"heldout_moe_ep_tp_hybrid_{idx:04d}", "heldout_moe_ep_tp_hybrid", spec, gold, broken)


def _gen_cp_softmax_transpose_bridge(rng: random.Random, idx: int) -> dict[str, Any]:
    """2-3 bug unseen CP+TP bridge: transpose->contiguous->reshape + unsharding last dim before softmax."""
    dp = rng.choice([1, 2])
    tp = rng.choice([2, 4])
    cp = 2
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = max(2, dp * rng.choice([1, 2]))
    s = max(tp, cp) * unit * rng.choice([1, 2])
    h = tp * unit
    k_dim = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0" if dp > 1 else "R", tp="R", cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_score", "shape": [h, k_dim]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "reshape", "params": {"shape": [b, k_dim, s]}},
            {"op_id": "op3", "op": "softmax"},
            {"op_id": "op4", "op": "transpose", "params": {"dims": [1, 2]}},
        ],
        "required_out_placement": pdict(dp="S0" if dp > 1 else "R", tp="S2", cp="R" if dp > 1 else "S1"),
    }
    if dp > 1:
        gold = [
            make_step("op0", "none", pdict(tp="S1"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "contiguous", None, "all_gather(cp)"),
            make_step("op3", "none", None, "none"),
            make_step("op4", "none", None, "none"),
        ]
        broken = [
            make_step("op0", "none", pdict(tp="S1"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", None, "none"),
            make_step("op3", "none", None, "none"),
            make_step("op4", "none", None, "none"),
        ]
    else:
        gold = [
            make_step("op0", "none", pdict(tp="S1"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "contiguous", None, "all_to_all(cp,0)"),
            make_step("op3", "none", None, "none"),
            make_step("op4", "none", None, "all_to_all(cp,1)"),
        ]
        broken = [
            make_step("op0", "none", pdict(tp="S1"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", None, "all_gather(cp)"),
            make_step("op3", "none", None, "none"),
            make_step("op4", "none", None, "none"),
        ]
    return finalize_task(f"heldout_cp_softmax_transpose_bridge_{idx:04d}", "heldout_cp_softmax_transpose_bridge", spec, gold, broken)


def _gen_owner0_broadcast_sp_cascade(rng: random.Random, idx: int) -> dict[str, Any]:
    """2-bug unseen Owner0 + Sequence-Parallel cascade: broadcast(dp) on op0 + reduce_scatter(tp,1) on op3."""
    dp = rng.choice([2, 4])
    tp = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    ff = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="O", tp="R"),
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_in", "shape": [h, ff]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_out", "shape": [ff, h]}},
            {"op_id": "op4", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="R", tp="S1"),
    }
    gold = [
        make_step("op0", "broadcast(dp)", None, "none"),
        make_step("op1", "none", pdict(tp="S1"), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", pdict(tp="S0"), "reduce_scatter(tp,1)"),
        make_step("op4", "none", None, "none"),
    ]
    broken = [
        make_step("op0", "none", None, "none"),
        make_step("op1", "none", pdict(tp="S1"), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", pdict(tp="S0"), "all_reduce(tp)"),
        make_step("op4", "none", None, "none"),
    ]
    return finalize_task(f"heldout_owner0_broadcast_sp_cascade_{idx:04d}", "heldout_owner0_broadcast_sp_cascade", spec, gold, broken)


def _gen_4d_mesh_hbm_squeeze(rng: random.Random, idx: int) -> dict[str, Any]:
    """Hard 4D-mesh (dp,tp,cp,ep) HBM & comm squeeze: compound broadcast(dp);all_to_all(ep,0) + TP+EP sharding."""
    dp = 2
    tp = 2
    cp = 2
    ep = 2
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    e = ep * rng.choice([1, 2])
    t = max(tp, cp) * unit * rng.choice([1, 2])
    h = tp * unit
    ff = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": ep},
        "elem_bytes": elem,
        "input_shape": [e, t, h],
        "input_placement": pdict(dp="O", tp="R", cp="S1", ep="S2"),
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_moe_up", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_moe_dn", "shape": [ff, h]}},
            {"op_id": "op2", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="R", tp="R", cp="S1", ep="S0"),
    }
    gold = [
        make_step("op0", "broadcast(dp);all_to_all(ep,0)", pdict(tp="S2", ep="S0"), "none"),
        make_step("op1", "none", pdict(tp="S0"), "all_reduce(tp)"),
        make_step("op2", "none", None, "none"),
    ]
    broken = [
        make_step("op0", "all_gather(ep)", pdict(tp="R", ep="R"), "none"),
        make_step("op1", "none", pdict(tp="R"), "none"),
        make_step("op2", "none", None, "none"),
    ]
    return finalize_task(f"heldout_4d_mesh_hbm_squeeze_{idx:04d}", "heldout_4d_mesh_hbm_squeeze", spec, gold, broken)


_BUILDERS = {
    "heldout_sp_qkv_transpose_norm": _gen_sp_qkv_transpose_norm,
    "heldout_moe_ep_tp_hybrid": _gen_moe_ep_tp_hybrid,
    "heldout_cp_softmax_transpose_bridge": _gen_cp_softmax_transpose_bridge,
    "heldout_owner0_broadcast_sp_cascade": _gen_owner0_broadcast_sp_cascade,
    "heldout_4d_mesh_hbm_squeeze": _gen_4d_mesh_hbm_squeeze,
}


def generate_heldout_tasks(per_family: int = 30, seed: int = 1337) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for fam in HELDOUT_FAMILIES:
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
