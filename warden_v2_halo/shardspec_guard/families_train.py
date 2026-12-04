"""7 disjoint train families for ShardSpec-Guard (SFT + Offline GRPO)."""

from __future__ import annotations

import random
from typing import Any

from generator import finalize_task, make_step, pdict

TRAIN_FAMILIES = (
    "train_megatron_mlp_sp",
    "train_qkv_transpose_view",
    "train_broadcast_init_rowpar",
    "train_ulysses_cp_alltoall",
    "train_moe_ep_swiglu_dispatch",
    "train_softmax_lastdim_unshard",
    "train_fsdp_hbm_capped_chain",
)

UNITS = (128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 896, 1024)


def _gen_megatron_mlp_sp(rng: random.Random, idx: int) -> dict[str, Any]:
    dp = rng.choice([2, 4])
    tp = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = dp * rng.choice([1, 2, 3])
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    ff = tp * unit * rng.choice([2, 3, 4])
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
            {"op_id": "op4", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1"),
    }
    gold = [
        make_step("op0", "none", None, "all_gather(tp)"),
        make_step("op1", "none", pdict(tp="S1"), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", pdict(tp="S0"), "reduce_scatter(tp,1)"),
        make_step("op4", "none", None, "none"),
    ]
    fault = rng.choice([0, 1, 2])
    if fault == 0:
        broken = [
            make_step("op0", "none", None, "none"),
            make_step("op1", "none", pdict(tp="S1"), "none"),
            make_step("op2", "none", None, "none"),
            make_step("op3", "none", pdict(tp="S0"), "all_reduce(tp)"),
            make_step("op4", "none", None, "none"),
        ]
    elif fault == 1:
        broken = [
            make_step("op0", "none", None, "all_gather(tp)"),
            make_step("op1", "none", pdict(tp="R"), "none"),
            make_step("op2", "none", None, "none"),
            make_step("op3", "none", pdict(tp="R"), "none"),
            make_step("op4", "none", None, "none"),
        ]
    else:
        broken = [
            make_step("op0", "none", None, "all_gather(tp)"),
            make_step("op1", "none", pdict(tp="S1"), "none"),
            make_step("op2", "none", None, "none"),
            make_step("op3", "none", pdict(tp="S0"), "none"),
            make_step("op4", "none", None, "none"),
        ]
    return finalize_task(f"train_megatron_mlp_sp_{idx:04d}", "train_megatron_mlp_sp", spec, gold, broken)


def _gen_qkv_transpose_view(rng: random.Random, idx: int) -> dict[str, Any]:
    dp = rng.choice([1, 2, 4])
    tp = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = max(2, dp * rng.choice([1, 2, 3]))
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    qkv = 3 * h
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0" if dp > 1 else "R", tp="R"),
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, qkv]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "reshape", "params": {"shape": [b, qkv, s]}},
            {"op_id": "op3", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_o", "shape": [qkv, h]}},
        ],
        "required_out_placement": pdict(dp="S0" if dp > 1 else "R", tp="R"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "contiguous", None, "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", pdict(tp="S0"), "all_reduce(tp)"),
    ]
    fault = rng.choice([0, 1])
    if fault == 0:
        broken = [
            make_step("op0", "none", pdict(tp="S0"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", None, "none"),
            make_step("op3", "none", None, "none"),
            make_step("op4", "none", pdict(tp="R"), "none"),
        ]
    else:
        broken = [
            make_step("op0", "none", pdict(tp="S1"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", None, "none"),
            make_step("op3", "none", None, "none"),
            make_step("op4", "none", pdict(tp="S0"), "none"),
        ]
    return finalize_task(f"train_qkv_transpose_view_{idx:04d}", "train_qkv_transpose_view", spec, gold, broken)


def _gen_broadcast_init_rowpar(rng: random.Random, idx: int) -> dict[str, Any]:
    dp = rng.choice([2, 4])
    tp = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = dp * rng.choice([1, 2, 3])
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    d_mid = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="O", tp="S2"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w0", "shape": [h, d_mid]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w1", "shape": [d_mid, h]}},
            {"op_id": "op3", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="R", tp="S1"),
    }
    gold = [
        make_step("op0", "broadcast(dp)", pdict(tp="S0"), "all_reduce(tp)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(tp="S1"), "all_to_all(tp,1)"),
        make_step("op3", "none", None, "none"),
    ]
    fault = rng.choice([0, 1])
    if fault == 0:
        broken = [
            make_step("op0", "none", pdict(tp="S0"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", pdict(tp="S1"), "none"),
            make_step("op3", "none", None, "none"),
        ]
    else:
        broken = [
            make_step("op0", "broadcast(dp)", pdict(tp="S0"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", pdict(tp="S1"), "all_gather(tp)"),
            make_step("op3", "none", None, "none"),
        ]
    return finalize_task(f"train_broadcast_init_rowpar_{idx:04d}", "train_broadcast_init_rowpar", spec, gold, broken)


def _gen_ulysses_cp_alltoall(rng: random.Random, idx: int) -> dict[str, Any]:
    dp = rng.choice([1, 2, 4])
    cp = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = max(2, dp * rng.choice([1, 2, 3]))
    s = cp * unit * rng.choice([2, 3])
    h = cp * unit
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": cp, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0" if dp > 1 else "R", cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op3", "op": "softmax"},
            {"op_id": "op4", "op": "transpose", "params": {"dims": [1, 2]}},
        ],
        "required_out_placement": pdict(dp="S0" if dp > 1 else "R", cp="S1"),
    }
    gold = [
        make_step("op0", "none", None, "all_to_all(cp,2)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "contiguous", None, "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", None, "all_to_all(cp,1)"),
    ]
    fault = rng.choice([0, 1])
    if fault == 0:
        broken = [
            make_step("op0", "none", None, "all_gather(cp)"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", None, "none"),
            make_step("op3", "none", None, "none"),
            make_step("op4", "none", None, "none"),
        ]
    else:
        broken = [
            make_step("op0", "none", None, "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", None, "none"),
            make_step("op3", "none", None, "none"),
            make_step("op4", "none", None, "none"),
        ]
    return finalize_task(f"train_ulysses_cp_alltoall_{idx:04d}", "train_ulysses_cp_alltoall", spec, gold, broken)


def _gen_moe_ep_swiglu_dispatch(rng: random.Random, idx: int) -> dict[str, Any]:
    dp = rng.choice([1, 2])
    ep = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    e = ep * rng.choice([1, 2, 3])
    t = ep * unit * rng.choice([1, 2])
    h = ep * unit
    ff = ep * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": 1, "ep": ep},
        "elem_bytes": elem,
        "input_shape": [e, t, h],
        "input_placement": pdict(dp="S1" if dp > 1 else "R", ep="S1" if dp == 1 else "S2"),
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_exp", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_proj", "shape": [ff, h]}},
            {"op_id": "op2", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="S1" if dp > 1 else "R", ep="S1" if dp == 1 else "S0"),
    }
    post_combine = "all_to_all(ep,1)" if dp == 1 else "none"
    gold = [
        make_step("op0", "all_to_all(ep,0)", pdict(ep="S0"), "none"),
        make_step("op1", "none", pdict(), post_combine),
        make_step("op2", "none", None, "none"),
    ]
    fault = rng.choice([0, 1])
    if fault == 0:
        broken = [
            make_step("op0", "none", pdict(ep="R"), "none"),
            make_step("op1", "none", pdict(ep="S1"), "none"),
            make_step("op2", "none", None, "none"),
        ]
    else:
        broken = [
            make_step("op0", "all_gather(ep)", pdict(ep="R"), "none"),
            make_step("op1", "none", pdict(), "none"),
            make_step("op2", "none", None, "none"),
        ]
    return finalize_task(f"train_moe_ep_swiglu_dispatch_{idx:04d}", "train_moe_ep_swiglu_dispatch", spec, gold, broken)


def _gen_softmax_lastdim_unshard(rng: random.Random, idx: int) -> dict[str, Any]:
    dp = rng.choice([2, 4])
    tp = rng.choice([2, 4])
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = dp * rng.choice([1, 2, 3])
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    v = tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0", tp="R"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_logits", "shape": [h, v]}},
            {"op_id": "op1", "op": "softmax"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_val", "shape": [v, h]}},
            {"op_id": "op3", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "all_to_all(tp,1)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(), "none"),
        make_step("op3", "none", None, "none"),
    ]
    fault = rng.choice([0, 1])
    if fault == 0:
        broken = [
            make_step("op0", "none", pdict(tp="S1"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", pdict(tp="S0"), "all_reduce(tp)"),
            make_step("op3", "none", None, "none"),
        ]
    else:
        broken = [
            make_step("op0", "none", pdict(tp="S1"), "all_gather(tp)"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", pdict(), "none"),
            make_step("op3", "none", None, "none"),
        ]
    return finalize_task(f"train_softmax_lastdim_unshard_{idx:04d}", "train_softmax_lastdim_unshard", spec, gold, broken)


def _gen_fsdp_hbm_capped_chain(rng: random.Random, idx: int) -> dict[str, Any]:
    dp = rng.choice([2, 4])
    tp = rng.choice([2, 4])
    cp = 2
    unit = rng.choice(UNITS)
    elem = rng.choice([2, 4])
    b = dp * rng.choice([1, 2, 3])
    s = max(tp, cp) * unit * rng.choice([2, 3])
    h = tp * unit
    ff = tp * unit * rng.choice([2, 3, 4])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1},
        "elem_bytes": elem,
        "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0", tp="R", cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_fc1", "shape": [h, ff]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_fc2", "shape": [ff, h]}},
            {"op_id": "op3", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(dp="S0", tp="R", cp="S1"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(tp="S0"), "all_reduce(tp)"),
        make_step("op3", "none", None, "none"),
    ]
    fault = rng.choice([0, 1])
    if fault == 0:
        broken = [
            make_step("op0", "none", pdict(tp="R"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", pdict(tp="R"), "none"),
            make_step("op3", "none", None, "none"),
        ]
    else:
        broken = [
            make_step("op0", "none", pdict(tp="S1"), "none"),
            make_step("op1", "none", None, "none"),
            make_step("op2", "none", pdict(tp="S0"), "none"),
            make_step("op3", "none", None, "none"),
        ]
    return finalize_task(f"train_fsdp_hbm_capped_chain_{idx:04d}", "train_fsdp_hbm_capped_chain", spec, gold, broken)


_BUILDERS = {
    "train_megatron_mlp_sp": _gen_megatron_mlp_sp,
    "train_qkv_transpose_view": _gen_qkv_transpose_view,
    "train_broadcast_init_rowpar": _gen_broadcast_init_rowpar,
    "train_ulysses_cp_alltoall": _gen_ulysses_cp_alltoall,
    "train_moe_ep_swiglu_dispatch": _gen_moe_ep_swiglu_dispatch,
    "train_softmax_lastdim_unshard": _gen_softmax_lastdim_unshard,
    "train_fsdp_hbm_capped_chain": _gen_fsdp_hbm_capped_chain,
}


def generate_train_tasks(count: int, seed: int = 42, id_offset: int = 0, exclude_hashes: set[str] | None = None) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    seen_hashes: set[str] = set(exclude_hashes or ())
    idx = id_offset
    while len(tasks) < count:
        fam = TRAIN_FAMILIES[len(tasks) % len(TRAIN_FAMILIES)]
        task = _BUILDERS[fam](rng, idx)
        idx += 1
        if task["prompt_hash"] in seen_hashes:
            continue
        seen_hashes.add(task["prompt_hash"])
        tasks.append(task)
    return tasks
