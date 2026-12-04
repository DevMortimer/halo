"""16 train families for ShardSpec-Guard v2: 4 kept from v1 plus 12 new op graphs, one op-name sequence each.

Every op-name sequence here differs from every held-out and fresh-999 sequence (checked by `topology` below and in the tests), so
no train graph is a held-out graph with other dimensions. Each generator returns a task whose gold plan and budgets were verified by
`finalize_task` and whose broken plan fails the verifier.
"""

from __future__ import annotations

import random
from typing import Any

from families_train import _BUILDERS as V1_BUILDERS
from generator import finalize_task, make_step, pdict

UNITS = (128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 896, 1024)
KEPT_V1 = (
    "train_qkv_transpose_view",
    "train_broadcast_init_rowpar",
    "train_ulysses_cp_alltoall",
    "train_softmax_lastdim_unshard",
)


def _gen_sp_two_layer_mlp(rng: random.Random, idx: int) -> dict[str, Any]:
    dp, tp, unit, elem = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    b, s, h = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit
    ff = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0", tp="S1"),
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_up", "shape": [h, ff]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op4", "op": "gelu"},
            {"op_id": "op5", "op": "matmul", "weight": {"name": "w_mix", "shape": [h, h]}},
            {"op_id": "op6", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1"),
    }
    gold = [
        make_step("op0", "none", None, "all_gather(tp)"),
        make_step("op1", "none", pdict(tp="S1"), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", pdict(tp="S0"), "reduce_scatter(tp,1)"),
        make_step("op4", "none", None, "none"),
        make_step("op5", "none", pdict(), "none"),
        make_step("op6", "none", None, "none"),
    ]
    fault = rng.choice([0, 1, 2])
    broken = [dict(st) for st in gold]
    if fault == 0:
        broken[0] = make_step("op0", "none", None, "none")
    elif fault == 1:
        broken[3] = make_step("op3", "none", pdict(tp="S0"), "all_reduce(tp)")
    else:
        broken[3] = make_step("op3", "none", pdict(tp="S0"), "none")
    return finalize_task(f"train_sp_two_layer_mlp_{idx:04d}", "train_sp_two_layer_mlp", spec, gold, broken)


def _gen_owner0_mm_norm_mm(rng: random.Random, idx: int) -> dict[str, Any]:
    dp, tp, unit, elem = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    b, s, h = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit
    ff = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="O", tp="R"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_in", "shape": [h, ff]}},
            {"op_id": "op1", "op": "rmsnorm"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_out", "shape": [ff, h]}},
        ],
        "required_out_placement": pdict(dp="R", tp="S1"),
    }
    gold = [
        make_step("op0", "broadcast(dp)", pdict(tp="S1"), "all_to_all(tp,1)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(), "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", pdict(tp="S1"), "all_to_all(tp,1)"), gold[1], gold[2]]
    elif fault == 1:
        broken = [make_step("op0", "broadcast(dp)", pdict(tp="S1"), "none"), gold[1], gold[2]]
    else:
        broken = [make_step("op0", "broadcast(dp)", pdict(tp="S1"), "all_gather(tp)"), gold[1], gold[2]]
    return finalize_task(f"train_owner0_mm_norm_mm_{idx:04d}", "train_owner0_mm_norm_mm", spec, gold, broken)


def _gen_cp_tp_qkv_softmax(rng: random.Random, idx: int) -> dict[str, Any]:
    tp, unit, elem = rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    cp = tp  # the verifier's micro-scale keeps dim 0 divisible only by dp*ep*cp, and tp shards dim 0 below
    b, s, h = tp * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), tp * unit
    spec = {
        "mesh": {"dp": 1, "tp": tp, "cp": cp, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op1", "op": "softmax"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_o", "shape": [3 * h, h]}},
            {"op_id": "op3", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(tp="S0", cp="S1"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "all_to_all(tp,0)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(), "none"),
        make_step("op3", "none", None, "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", pdict(tp="S1"), "none"), *gold[1:]]
    elif fault == 1:
        broken = [make_step("op0", "none", pdict(tp="S1"), "all_gather(tp)"), *gold[1:]]
    else:
        broken = [make_step("op0", "none", pdict(tp="S0"), "none"), *gold[1:]]
    return finalize_task(f"train_cp_tp_qkv_softmax_{idx:04d}", "train_cp_tp_qkv_softmax", spec, gold, broken)


def _gen_partial_gelu_trap(rng: random.Random, idx: int) -> dict[str, Any]:
    dp, tp, unit, elem = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    b, s, h = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit
    h2 = tp * unit * rng.choice([1, 2])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0", tp="S2"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_a", "shape": [h, h2]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_b", "shape": [h2, h]}},
            {"op_id": "op3", "op": "gelu"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S0"), "reduce_scatter(tp,1)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(), "none"),
        make_step("op3", "none", None, "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", pdict(tp="S0"), "none"), *gold[1:]]
    elif fault == 1:
        broken = [make_step("op0", "none", pdict(tp="S0"), "all_reduce(tp)"), *gold[1:]]
    else:
        broken = [make_step("op0", "none", pdict(tp="S0"), "reduce_scatter(tp,2)"), *gold[1:]]
    return finalize_task(f"train_partial_gelu_trap_{idx:04d}", "train_partial_gelu_trap", spec, gold, broken)


def _gen_ep_dispatch_norm(rng: random.Random, idx: int) -> dict[str, Any]:
    dp, ep, unit, elem = 2, rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    e, t, h = ep * rng.choice([1, 2]), dp * ep * unit, ep * unit
    ff = ep * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": 1, "ep": ep},
        "elem_bytes": elem,
        "input_shape": [e, t, h],
        "input_placement": pdict(dp="S1", ep="S2"),
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "swiglu_expert", "weight": {"name": "w_exp", "shape": [e, h, ff]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_proj", "shape": [ff, h]}},
        ],
        "required_out_placement": pdict(dp="S1", ep="S0"),
    }
    gold = [
        make_step("op0", "all_to_all(ep,0)", None, "none"),
        make_step("op1", "none", pdict(ep="S0"), "none"),
        make_step("op2", "none", pdict(), "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", None, "none"), *gold[1:]]
    elif fault == 1:
        broken = [gold[0], make_step("op1", "none", pdict(), "none"), gold[2]]
    else:
        broken = [make_step("op0", "all_gather(ep)", None, "none"), *gold[1:]]
    return finalize_task(f"train_ep_dispatch_norm_{idx:04d}", "train_ep_dispatch_norm", spec, gold, broken)


def _gen_moe_swiglu_gelu_down(rng: random.Random, idx: int) -> dict[str, Any]:
    tp, ep, unit, elem = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    e, t, h = ep * rng.choice([1, 2]), max(tp, ep) * unit, tp * unit
    ff = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": 1, "tp": tp, "cp": 1, "ep": ep},
        "elem_bytes": elem,
        "input_shape": [e, t, h],
        "input_placement": pdict(ep="S1"),
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
        ],
        "required_out_placement": pdict(ep="S0"),
    }
    gold = [
        make_step("op0", "all_to_all(ep,0)", pdict(tp="S2", ep="S0"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(tp="S0"), "all_reduce(tp)"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", pdict(tp="S2", ep="S0"), "none"), *gold[1:]]
    elif fault == 1:
        broken = [gold[0], gold[1], make_step("op2", "none", pdict(tp="S0"), "none")]
    else:
        broken = [gold[0], gold[1], make_step("op2", "none", pdict(tp="S0"), "reduce_scatter(tp,1)")]
    return finalize_task(f"train_moe_swiglu_gelu_down_{idx:04d}", "train_moe_swiglu_gelu_down", spec, gold, broken)


def _gen_partial_transpose_roundtrip(rng: random.Random, idx: int) -> dict[str, Any]:
    dp, tp, unit, elem = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    b, s, h = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0", tp="P"),
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op3", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op4", "op": "softmax"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1"),
    }
    gold = [
        make_step("op0", "reduce_scatter(tp,1)", None, "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "contiguous", None, "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", None, "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", None, "none"), *gold[1:]]
    elif fault == 1:
        broken = [gold[0], gold[1], make_step("op2", "none", None, "none"), *gold[3:]]
    else:
        broken = [make_step("op0", "all_reduce(tp)", None, "none"), *gold[1:]]
    return finalize_task(f"train_partial_transpose_roundtrip_{idx:04d}", "train_partial_transpose_roundtrip", spec, gold, broken)


def _gen_reshape_split_dim(rng: random.Random, idx: int) -> dict[str, Any]:
    tp, unit, elem = rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    cp = tp  # idle replica axis: the verifier's micro-scale keeps dim 0 divisible only by dp*ep*cp, and tp shards dim 0 below
    b, s, h = tp * rng.choice([1, 2]), unit * rng.choice([1, 2]), tp * unit
    ff = tp * unit * 2
    spec = {
        "mesh": {"dp": 1, "tp": tp, "cp": cp, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_wide", "shape": [h, ff]}},
            {"op_id": "op1", "op": "reshape", "params": {"shape": [b, 2 * s, ff // 2]}},
            {"op_id": "op2", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(tp="S0"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "all_to_all(tp,0)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", pdict(tp="S1"), "none"), *gold[1:]]
    elif fault == 1:
        broken = [make_step("op0", "none", pdict(tp="S1"), "all_to_all(tp,1)"), *gold[1:]]
    else:
        broken = [make_step("op0", "none", pdict(tp="S1"), "all_gather(tp)"), *gold[1:]]
    return finalize_task(f"train_reshape_split_dim_{idx:04d}", "train_reshape_split_dim", spec, gold, broken)


def _gen_mm_stack_reduce_scatter(rng: random.Random, idx: int) -> dict[str, Any]:
    dp, tp, unit, elem = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    b, s, h = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit
    ff = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_a", "shape": [h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_b", "shape": [ff, h]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_c", "shape": [h, h]}},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", pdict(tp="S0"), "reduce_scatter(tp,1)"),
        make_step("op2", "none", pdict(), "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [gold[0], make_step("op1", "none", pdict(tp="S0"), "none"), gold[2]]
    elif fault == 1:
        broken = [gold[0], make_step("op1", "none", pdict(tp="S0"), "all_reduce(tp)"), gold[2]]
    else:
        broken = [gold[0], make_step("op1", "none", pdict(tp="S0"), "reduce_scatter(tp,0)"), gold[2]]
    return finalize_task(f"train_mm_stack_reduce_scatter_{idx:04d}", "train_mm_stack_reduce_scatter", spec, gold, broken)


def _gen_cp_broadcast_softmax(rng: random.Random, idx: int) -> dict[str, Any]:
    dp, cp, unit, elem = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    b, s, h = dp * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), cp * unit
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": cp, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="O", cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "softmax"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_mix", "shape": [h, h]}},
            {"op_id": "op2", "op": "softmax"},
        ],
        "required_out_placement": pdict(dp="R", cp="S2"),
    }
    gold = [
        make_step("op0", "broadcast(dp)", None, "none"),
        make_step("op1", "none", pdict(), "none"),
        make_step("op2", "none", None, "all_to_all(cp,2)"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", None, "none"), *gold[1:]]
    elif fault == 1:
        broken = [gold[0], gold[1], make_step("op2", "none", None, "none")]
    else:
        broken = [gold[0], gold[1], make_step("op2", "none", None, "all_gather(cp)")]
    return finalize_task(f"train_cp_broadcast_softmax_{idx:04d}", "train_cp_broadcast_softmax", spec, gold, broken)


def _gen_ep_swiglu_pair(rng: random.Random, idx: int) -> dict[str, Any]:
    ep, unit, elem = rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    e, t, h = ep * rng.choice([1, 2]), ep * unit * rng.choice([1, 2]), ep * unit
    ff = ep * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": 1, "tp": 1, "cp": 1, "ep": ep},
        "elem_bytes": elem,
        "input_shape": [e, t, h],
        "input_placement": pdict(ep="S1"),
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_e1", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "swiglu_expert", "weight": {"name": "w_e2", "shape": [e, ff, h]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_head", "shape": [h, h]}},
        ],
        "required_out_placement": pdict(ep="S0"),
    }
    gold = [
        make_step("op0", "all_to_all(ep,0)", pdict(ep="S0"), "none"),
        make_step("op1", "none", pdict(ep="S0"), "none"),
        make_step("op2", "none", pdict(), "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [make_step("op0", "none", pdict(ep="S0"), "none"), *gold[1:]]
    elif fault == 1:
        broken = [gold[0], make_step("op1", "none", pdict(ep="S1"), "none"), gold[2]]
    else:
        broken = [make_step("op0", "all_gather(ep)", pdict(ep="R"), "none"), make_step("op1", "none", pdict(), "none"), gold[2]]
    return finalize_task(f"train_ep_swiglu_pair_{idx:04d}", "train_ep_swiglu_pair", spec, gold, broken)


def _gen_fsdp_norm_mlp_chain(rng: random.Random, idx: int) -> dict[str, Any]:
    dp, tp, unit, elem = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice(UNITS), rng.choice([2, 4])
    cp = 2
    b, s, h = dp * rng.choice([1, 2, 3]), max(tp, cp) * unit * rng.choice([2, 3]), tp * unit
    ff = tp * unit * rng.choice([2, 3, 4])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0", cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_fc1", "shape": [h, ff]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_fc2", "shape": [ff, h]}},
        ],
        "required_out_placement": pdict(dp="S0", cp="S1"),
    }
    gold = [
        make_step("op0", "none", None, "none"),
        make_step("op1", "none", pdict(tp="S1"), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", pdict(tp="S0"), "all_reduce(tp)"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [*gold[:3], make_step("op3", "none", pdict(tp="S0"), "none")]
    elif fault == 1:
        broken = [gold[0], make_step("op1", "none", pdict(tp="S0"), "none"), gold[2], gold[3]]
    else:
        broken = [*gold[:3], make_step("op3", "none", pdict(tp="S0"), "reduce_scatter(tp,1)")]
    return finalize_task(f"train_fsdp_norm_mlp_chain_{idx:04d}", "train_fsdp_norm_mlp_chain", spec, gold, broken)


_NEW_BUILDERS = {
    "train_sp_two_layer_mlp": _gen_sp_two_layer_mlp,
    "train_owner0_mm_norm_mm": _gen_owner0_mm_norm_mm,
    "train_cp_tp_qkv_softmax": _gen_cp_tp_qkv_softmax,
    "train_partial_gelu_trap": _gen_partial_gelu_trap,
    "train_ep_dispatch_norm": _gen_ep_dispatch_norm,
    "train_moe_swiglu_gelu_down": _gen_moe_swiglu_gelu_down,
    "train_partial_transpose_roundtrip": _gen_partial_transpose_roundtrip,
    "train_reshape_split_dim": _gen_reshape_split_dim,
    "train_mm_stack_reduce_scatter": _gen_mm_stack_reduce_scatter,
    "train_cp_broadcast_softmax": _gen_cp_broadcast_softmax,
    "train_ep_swiglu_pair": _gen_ep_swiglu_pair,
    "train_fsdp_norm_mlp_chain": _gen_fsdp_norm_mlp_chain,
}
_BUILDERS = {**{f: V1_BUILDERS[f] for f in KEPT_V1}, **_NEW_BUILDERS}
TRAIN_FAMILIES_V2 = tuple(_BUILDERS)


def topology(task: dict[str, Any]) -> tuple[str, ...]:
    """The op-name sequence is the graph topology; dimensions, meshes and placements do not make a new one."""
    return tuple(op["op"] for op in task["spec"]["ops"])


def generate_train_tasks_v2(count: int, seed: int, id_offset: int, exclude_specs: set[str] | None = None) -> list[dict[str, Any]]:
    """Round-robin over the families; a spec (hence its gold plan) never repeats within or across splits."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    seen = set(exclude_specs or ())
    idx = id_offset
    while len(tasks) < count:
        fam = TRAIN_FAMILIES_V2[len(tasks) % len(TRAIN_FAMILIES_V2)]
        task = _BUILDERS[fam](rng, idx)
        idx += 1
        if task["spec_fingerprint"] in seen:
            continue
        seen.add(task["spec_fingerprint"])
        tasks.append(task)
    return tasks
