"""Canonical op0..opN train-only structural-law families for ft-inkling-r6.

Covers the four algebraic laws left absent or thin in sft_r4.jsonl using 16 clean compact
train topologies (4 per structural law, 30 rows each = 480 rows) and 8 disjoint compact
validation-only structural topologies (2 per law = 30 rows) for val_canonical_train_r6.jsonl:
  1. tp=1 inactive axis (axis_tp_size1_must_be_R and no all_reduce on size-1 axis)
  2. S2-initialized inputs (immediate row-parallel op0 or pre-bridge before norm/softmax)
  3. Non-adjacent contiguous=False propagation (transpose -> gelu -> [transpose] -> contiguous -> reshape)
  4. Dim-0-occupied all_gather and owner-0 broadcast / sequence-parallel cascades

Every op_id is strictly canonical op0..opN (zero st/blk/n/k prefix randomization).
Every task repairs 2 to 4 individually verifier-proven faults and passes verify_v2 at Tier 5.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
TOURN = HERE.parent
PKG_DIR = TOURN / "hf-cloud-results/ft_inkling_shardspec_guard/pkg/warden_v2_halo/shardspec_guard"
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from common import format_gold_completion  # noqa: E402
from generator import finalize_task, make_step, pdict  # noqa: E402
from verifier import verify_completion  # noqa: E402

UNITS = (64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768)
Cell = tuple[int, str]
TYPO = "broadcast O>R"
FAULT_COUNTS, FAULT_WEIGHTS = (2, 3, 4), (3.0, 4.5, 2.5)
HELDOUT_MESH_4D = (2, 2, 2, 2)
SIMULATOR_ERRORS = (IndexError, KeyError, ValueError)


class Retry(Exception):
    """Draw could not hold 2+ individually failing faults or hit micro-scale oversize."""


@dataclass
class Draft:
    spec: dict[str, Any]
    gold: list[dict[str, Any]]
    alts: dict[Cell, list[Any]]
    core: tuple[Cell, ...] = ()
    hbm_slack: float = 1.04
    comm_slack: float = 1.02
    typo: bool = True


def topology_of(task: dict[str, Any]) -> tuple[str, ...]:
    return tuple(op["op"] for op in task["spec"]["ops"])


def _step(plan: list[dict[str, Any]], edits: dict[Cell, Any]) -> list[dict[str, Any]]:
    out = [dict(s) for s in plan]
    for (i, f), v in edits.items():
        s = out[i]
        out[i] = make_step(
            s["op_id"],
            v if f == "pre" else s["pre_collective"],
            v if f == "w" else s["weight_placement"],
            v if f == "post" else s["post_collective"],
        )
    return out


def _cell_value(step: dict[str, Any], f: str) -> Any:
    return {"pre": step["pre_collective"], "w": step["weight_placement"], "post": step["post_collective"]}[f]


def _row_post(want_s1: bool) -> str:
    return "reduce_scatter(tp,1)" if want_s1 else "all_reduce(tp)"


def _row_post_alts(want_s1: bool) -> list[str]:
    if want_s1:
        return ["none", "all_reduce(tp)", "reduce_scatter(tp,2)", "reduce_scatter(tp,0)"]
    return ["none", "reduce_scatter(tp,1)", "all_gather(tp)"]


def _finish(task_id: str, family: str, d: Draft, rng: random.Random) -> dict[str, Any]:
    """Compute tight budgets from gold, then inject 2 to 4 individually failing faults."""
    gold = d.gold
    try:
        base = finalize_task(
            task_id, family, d.spec, gold, _step(gold, {(0, "pre"): TYPO}),
            hbm_slack=d.hbm_slack, comm_slack=d.comm_slack,
        )
    except (AssertionError, *SIMULATOR_ERRORS) as exc:
        raise Retry(f"gold finalize failed: {exc!r}") from exc
    spec = base["spec"]

    def value(cell: Cell, v: Any) -> Any:
        return _cell_value(_step(gold, {cell: v})[cell[0]], cell[1])

    valid: dict[Cell, list[Any]] = {}
    for cell, values in d.alts.items():
        for v in values:
            if value(cell, v) == _cell_value(gold[cell[0]], cell[1]) or v in valid.get(cell, ()):
                continue
            try:
                failing = not verify_completion(format_gold_completion(_step(gold, {cell: v})), {"spec": spec})["passed"]
            except SIMULATOR_ERRORS:
                continue
            if failing:
                valid.setdefault(cell, []).append(v)

    typo_cells = [(i, "pre") for i, st in enumerate(gold) if d.typo and "broadcast(dp)" in st["pre_collective"]]
    breakable = set(valid) | set(typo_cells)
    missing = [c for c in d.core if c not in breakable]
    if missing:
        raise Retry(f"core cell without failing alt: {missing}")
    others = sorted(breakable - set(d.core))
    if len(d.core) + len(others) < 2:
        raise Retry("fewer than 2 breakable cells")
    rng.shuffle(others)
    k = max(len(d.core), rng.choices(FAULT_COUNTS, FAULT_WEIGHTS)[0])
    edits: dict[Cell, Any] = {}
    for cell in [*d.core, *others[: max(0, k - len(d.core))]]:
        if cell in typo_cells and (rng.random() < 0.35 or cell not in valid):
            edits[cell] = gold[cell[0]]["pre_collective"].replace("broadcast(dp)", TYPO, 1)
        else:
            edits[cell] = rng.choice(valid[cell])
    try:
        return finalize_task(
            task_id, family, d.spec, gold, _step(gold, edits),
            hbm_slack=d.hbm_slack, comm_slack=d.comm_slack,
        )
    except (AssertionError, *SIMULATOR_ERRORS) as exc:
        raise Retry(f"combined faults failed finalize: {exc!r}") from exc


# ==================== Group 1: tp=1 inactive axis (4 train families) ====================

def _gen_tp1_expert_down_gelu_norm_mm(rng: random.Random, idx: int) -> Draft:
    """E, M, G, N, M with tp=1: expert dispatches ep->S0, weights keep tp=R, no all_reduce(tp)."""
    dp, cp, ep = rng.choice([1, 2]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e = ep * rng.choice([1, 2])
    t = cp * unit * rng.choice([1, 2])
    h = unit * rng.choice([1, 2])
    ff = unit * rng.choice([2, 3])
    m = unit * rng.choice([1, 2])
    in_ep = rng.choice(["S2", "S0"])
    if dp > 1:
        inp = pdict(dp="O", cp="S1", ep=in_ep)
        pre0 = "broadcast(dp);all_to_all(ep,0)" if in_ep == "S2" else "broadcast(dp)"
    else:
        inp = pdict(cp="S1", ep=in_ep)
        pre0 = "all_to_all(ep,0)" if in_ep == "S2" else "none"
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "rmsnorm"},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_out", "shape": [h, m]}},
        ],
        "required_out_placement": pdict(cp="S1", ep="S0"),
    }
    gold = [
        make_step("op0", pre0, pdict(ep="S0"), "none"),
        make_step("op1", "none", pdict(), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", pdict(), "none"),
    ]
    alts: dict[Cell, list[Any]] = {
        (0, "w"): [pdict(tp="S2", ep="S0"), pdict(), pdict(tp="S2")],
        (1, "w"): [pdict(tp="S0"), pdict(ep="S0"), pdict(cp="S1")],
        (1, "post"): ["all_reduce(tp)", "reduce_scatter(tp,1)", "all_gather(ep)"],
        (4, "w"): [pdict(tp="S1"), pdict(ep="S0")],
    }
    if pre0 != "none":
        alts[(0, "pre")] = ["none", "all_gather(ep)"]
    return Draft(spec, gold, alts, core=((0, "w"), (1, "post")))


def _gen_tp1_qkv_gelu_expert_down(rng: random.Random, idx: int) -> Draft:
    """Q, G, E, M with tp=1: QKV stays tp=R, expert dispatches ep->S0 with tp=R, down matmul emits no tp collective."""
    dp, cp, ep = rng.choice([1, 2]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e = ep * rng.choice([1, 2])
    t = cp * unit * rng.choice([1, 2])
    h = unit * rng.choice([1, 2])
    ff = unit * rng.choice([2, 3])
    use_o = dp > 1
    inp = pdict(dp="O", cp="S1", ep="S2") if use_o else pdict(cp="S1", ep="S2")
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, 3 * h, ff]}},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
        ],
        "required_out_placement": pdict(cp="S1", ep="S0"),
    }
    pre0 = "broadcast(dp);all_to_all(ep,0)" if use_o else "all_to_all(ep,0)"
    gold = [
        make_step("op0", pre0, pdict(), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(ep="S0"), "none"),
        make_step("op3", "none", pdict(), "none"),
    ]
    alts = {
        (0, "pre"): ["none", "broadcast(dp)", "all_gather(ep)"],
        (0, "w"): [pdict(tp="S1"), pdict(ep="S0"), pdict(cp="S1")],
        (2, "w"): [pdict(tp="S2", ep="S0"), pdict(), pdict(tp="S2")],
        (3, "w"): [pdict(tp="S0"), pdict(ep="S0")],
        (3, "post"): ["all_reduce(tp)", "reduce_scatter(tp,1)", "all_gather(cp)"],
    }
    return Draft(spec, gold, alts, core=((2, "w"), (3, "post")))


def _gen_tp1_gelu_sm_expert_down(rng: random.Random, idx: int) -> Draft:
    """G, S, E, M with tp=1: dim-2 shard bridged before softmax, expert keeps tp=R, down matmul emits no tp collective."""
    cp, ep = rng.choice([2, 4]), rng.choice([2, 4])
    dp = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e = ep * rng.choice([1, 2])
    t = cp * unit * rng.choice([1, 2])
    h = ep * unit
    ff = unit * rng.choice([2, 3])
    inp = pdict(dp="O", cp="S1", ep="S2") if dp > 1 else pdict(cp="S1", ep="S2")
    pre0 = "broadcast(dp)" if dp > 1 else "none"
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "softmax"},
            {"op_id": "op2", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
        ],
        "required_out_placement": pdict(cp="S1", ep="S0"),
    }
    gold = [
        make_step("op0", pre0, None, "none"),
        make_step("op1", "all_to_all(ep,0)", None, "none"),
        make_step("op2", "none", pdict(ep="S0"), "none"),
        make_step("op3", "none", pdict(), "none"),
    ]
    alts: dict[Cell, list[Any]] = {
        (1, "pre"): ["none", "all_gather(ep)", "all_to_all(ep,1)"],
        (2, "w"): [pdict(tp="S2", ep="S0"), pdict(), pdict(tp="S2")],
        (3, "w"): [pdict(tp="S0"), pdict(ep="S0")],
        (3, "post"): ["all_reduce(tp)", "reduce_scatter(tp,1)"],
    }
    if dp > 1:
        alts[(0, "pre")] = ["none", "all_reduce(tp)"]
    return Draft(spec, gold, alts, core=((1, "pre"), (2, "w"), (3, "post")))


def _gen_tp1_qkv_norm_mm_gelu_mm(rng: random.Random, idx: int) -> Draft:
    """Q, N, M, G, M with tp=1 and active dp+cp(+ep): no tp sharding or all_reduce(tp) allowed anywhere."""
    dp, cp = rng.choice([2, 4]), rng.choice([2, 4])
    ep = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = cp * unit * rng.choice([1, 2])
    h = ep * unit * rng.choice([1, 2])
    ff = ep * unit * rng.choice([2, 3])
    use_o = rng.random() < 0.5
    inp = pdict(dp="O" if use_o else "S0", cp="S1")
    pre0 = "broadcast(dp)" if use_o else "none"
    want_ep_s2 = ep > 1 and rng.random() < 0.6
    w0 = pdict()
    w2 = pdict(ep="S1") if want_ep_s2 else pdict()
    w4 = pdict(ep="S0") if want_ep_s2 else pdict()
    post4 = "all_reduce(ep)" if want_ep_s2 else "none"
    req = pdict(dp="R" if use_o else "S0", cp="S1")
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op1", "op": "rmsnorm"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_up", "shape": [3 * h, ff]}},
            {"op_id": "op3", "op": "gelu"},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", pre0, w0, "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", w2, "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", w4, post4),
    ]
    alts: dict[Cell, list[Any]] = {
        (0, "w"): [pdict(tp="S1"), pdict(cp="S1")],
        (2, "w"): [pdict(tp="S1"), pdict(tp="S0"), pdict() if want_ep_s2 else pdict(dp="S0")],
        (4, "w"): [pdict(tp="S0"), pdict(tp="S1")],
        (4, "post"): ["all_reduce(tp)", "reduce_scatter(tp,1)"] + (["none", "all_gather(ep)"] if want_ep_s2 else ["all_gather(cp)"]),
    }
    if use_o:
        alts[(0, "pre")] = ["none", "all_reduce(tp)"]
    return Draft(spec, gold, alts, core=((2, "w"), (4, "post")))


# ==================== Group 2: S2-initialized inputs (4 train families) ====================

def _gen_s2init_rowpar_norm_colpar_sm(rng: random.Random, idx: int) -> Draft:
    """M, N, M, S starting with tp=S2: op0 is immediately row-parallel (W tp=S0), not col-parallel."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    cp = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = max(tp, cp) * unit * rng.choice([1, 2])
    h = tp * unit * rng.choice([1, 2])
    h2 = tp * unit * rng.choice([1, 2])
    want_s1 = (cp == 1) and (rng.random() < 0.65)
    inp = pdict(dp="S0", tp="S2", cp="S1" if cp > 1 else "R")
    post0 = _row_post(want_s1)
    # After op1 rmsnorm: if tp=R, op2 is col-par (tp=S1 -> S2) and op3 softmax bridges S2 -> R or S1.
    if want_s1:
        w2 = pdict()
        pre3 = "none"
        req = pdict(dp="S0", tp="S1")
    else:
        w2 = pdict(tp="S1")
        pre3 = "all_gather(tp)" if cp > 1 else "all_to_all(tp,1)"
        req = pdict(dp="S0", cp="S1") if cp > 1 else pdict(dp="S0", tp="S1")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_row", "shape": [h, h]}},
            {"op_id": "op1", "op": "rmsnorm"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_proj", "shape": [h, h2]}},
            {"op_id": "op3", "op": "softmax"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", "none", pdict(tp="S0"), post0),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", w2, "none"),
        make_step("op3", pre3, None, "none"),
    ]
    alts: dict[Cell, list[Any]] = {
        (0, "w"): [pdict(tp="S1"), pdict()],
        (0, "post"): _row_post_alts(want_s1),
        (2, "w"): [pdict(tp="S0"), pdict() if not want_s1 else pdict(tp="S1")],
    }
    if pre3 != "none":
        alts[(3, "pre")] = ["none", "all_to_all(tp,0)"] + (["all_to_all(tp,1)"] if cp > 1 else ["all_gather(tp)"])
    return Draft(spec, gold, alts, core=((0, "w"), (0, "post")), hbm_slack=1.0)


def _gen_s2init_rowpar_gelu_qkv(rng: random.Random, idx: int) -> Draft:
    """M, G, Q, S starting with tp=S2 (and optional dp=O): op0 row-parallel -> gelu -> col-par QKV -> pre-softmax bridge."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    use_o = rng.random() < 0.5
    inp = pdict(dp="O" if use_o else "S0", tp="S2")
    pre0 = "broadcast(dp)" if use_o else "none"
    pre3 = "all_to_all(tp,1)" if rng.random() < 0.6 else "all_gather(tp)"
    req_dp = "R" if use_o else "S0"
    req_tp = "S1" if pre3 == "all_to_all(tp,1)" else "R"
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_down", "shape": [h, h]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op3", "op": "softmax"},
        ],
        "required_out_placement": pdict(dp=req_dp, tp=req_tp),
    }
    gold = [
        make_step("op0", pre0, pdict(tp="S0"), "all_reduce(tp)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(tp="S1"), "none"),
        make_step("op3", pre3, None, "none"),
    ]
    alts: dict[Cell, list[Any]] = {
        (0, "w"): [pdict(tp="S1"), pdict()],
        (0, "post"): ["none", "reduce_scatter(tp,1)", "all_gather(tp)"],
        (2, "w"): [pdict(tp="S0"), pdict()],
        (3, "pre"): ["none", "all_to_all(tp,0)", "all_gather(tp)" if pre3 != "all_gather(tp)" else "all_to_all(tp,1)"],
    }
    if use_o:
        alts[(0, "pre")] = ["none", "all_gather(dp)"]
    return Draft(spec, gold, alts, core=((0, "w"), (0, "post"), (3, "pre")))


def _gen_s2init_gelu_rowpar_mm_norm(rng: random.Random, idx: int) -> Draft:
    """G, M, M, N starting with tp=S2: gelu keeps tp=S2, op1 is row-parallel, op2 is col-par or replicated, op3 norm."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    cp = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = max(tp, cp) * unit * rng.choice([1, 2])
    h = tp * unit * rng.choice([1, 2])
    h2 = tp * unit * rng.choice([1, 2])
    use_o = rng.random() < 0.45
    want_s1 = (cp == 1) and (rng.random() < 0.6)
    inp = pdict(dp="O" if use_o else "S0", tp="S2", cp="S1" if cp > 1 else "R")
    pre0 = "broadcast(dp)" if use_o else "none"
    req_dp = "R" if use_o else "S0"
    post1 = _row_post(want_s1)
    if want_s1:
        w2, pre3 = pdict(), "none"
        req = pdict(dp=req_dp, tp="S1")
    else:
        w2 = pdict(tp="S1")
        pre3 = "all_gather(tp)" if cp > 1 else "all_to_all(tp,1)"
        req = pdict(dp=req_dp, cp="S1") if cp > 1 else pdict(dp=req_dp, tp="S1")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_row", "shape": [h, h]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_proj", "shape": [h, h2]}},
            {"op_id": "op3", "op": "rmsnorm"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", pre0, None, "none"),
        make_step("op1", "none", pdict(tp="S0"), post1),
        make_step("op2", "none", w2, "none"),
        make_step("op3", pre3, None, "none"),
    ]
    alts: dict[Cell, list[Any]] = {
        (1, "w"): [pdict(tp="S1"), pdict()],
        (1, "post"): _row_post_alts(want_s1),
        (2, "w"): [pdict(tp="S0"), pdict() if not want_s1 else pdict(tp="S1")],
    }
    if pre0 != "none":
        alts[(0, "pre")] = ["none", "all_gather(tp)"]
    if pre3 != "none":
        alts[(3, "pre")] = ["none", "all_to_all(tp,0)"]
    return Draft(spec, gold, alts, core=((1, "w"), (1, "post")), hbm_slack=1.0)


def _gen_s2init_softmax_mm_gelu_mm_g(rng: random.Random, idx: int) -> Draft:
    """S, M, G, M, G starting with cp=S2: op0 softmax bridges S2 (all_gather when dp=S0, all_to_all(cp,0) when dp=1)."""
    tp, cp = rng.choice([2, 4]), rng.choice([2, 4])
    dp = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = (dp if dp > 1 else cp) * rng.choice([1, 2])
    s = tp * unit * rng.choice([1, 2])
    h = max(tp, cp) * unit
    ff = tp * unit * rng.choice([2, 3])
    want_s1 = rng.random() < 0.55
    inp = pdict(dp="S0" if dp > 1 else "R", tp="S1", cp="S2")
    pre0 = "all_gather(cp)" if dp > 1 else "all_to_all(cp,0)"
    wrong_pre0 = "all_to_all(cp,0)" if dp > 1 else "all_gather(cp)"
    req = pdict(dp="S0" if dp > 1 else "R", tp="S1" if want_s1 else "R", cp="R" if dp > 1 else "S0")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "softmax"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_up", "shape": [h, ff]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op4", "op": "gelu"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", pre0, None, "none"),
        make_step("op1", "all_gather(tp)", pdict(tp="S1"), "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", pdict(tp="S0"), _row_post(want_s1)),
        make_step("op4", "none", None, "none"),
    ]
    alts = {
        (0, "pre"): ["none", wrong_pre0, "all_to_all(cp,1)"],
        (1, "pre"): ["none", "all_to_all(tp,2)"],
        (1, "w"): [pdict(), pdict(tp="S0")],
        (3, "w"): [pdict(), pdict(tp="S1")],
        (3, "post"): _row_post_alts(want_s1),
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (3, "post")), hbm_slack=1.0)


# ==================== Group 3: Non-adjacent contiguous=False (4 train families) ====================

def _gen_nonadj_mm_t_gelu_reshape_mm(rng: random.Random, idx: int) -> Draft:
    """M, T, G, R, M: transpose sets contig=False, gelu preserves contig=False, reshape MUST emit contiguous."""
    dp, tp, cp = rng.choice([1, 2]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = (dp if dp > 1 else cp) * rng.choice([1, 2])
    s = cp * unit * rng.choice([1, 2])
    h = tp * unit
    h2 = tp * unit * rng.choice([1, 2])
    inp = pdict(dp="S0" if dp > 1 else "R", cp="S1")
    # op0 matmul col-par -> tp=S2, cp=S1; op1 transpose -> tp=S1, cp=S2, contig=False;
    # op2 gelu -> contig=False; op3 reshape -> pre="contiguous", post="all_gather(cp)" (dp>1) or "all_to_all(cp,0)" (dp=1)
    # op4 matmul -> W(R) since input tp=S1, cp=R/S0.
    post3 = "all_gather(cp)" if dp > 1 else "all_to_all(cp,0)"
    wrong_post3 = "all_to_all(cp,0)" if dp > 1 else "all_gather(cp)"
    req = pdict(dp="S0" if dp > 1 else "R", tp="S1", cp="R" if dp > 1 else "S0")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_in", "shape": [h, h]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_out", "shape": [s, h2]}},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "contiguous", None, post3),
        make_step("op4", "none", pdict(), "none"),
    ]
    alts = {
        (0, "w"): [pdict(), pdict(tp="S0")],
        (3, "pre"): ["none"],
        (3, "post"): ["none", wrong_post3, "all_to_all(cp,1)"],
        (4, "w"): [pdict(tp="S1"), pdict(tp="S0")],
    }
    return Draft(spec, gold, alts, core=((3, "pre"), (3, "post")))


def _gen_nonadj_qkv_t_gelu_reshape_sm(rng: random.Random, idx: int) -> Draft:
    """Q, T, G, R, S: transpose -> gelu -> reshape requires contiguous + dim-2 unshard before softmax."""
    dp, tp, cp = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = cp * unit * rng.choice([1, 2])
    h = tp * unit
    use_o = rng.random() < 0.45
    inp = pdict(dp="O" if use_o else "S0", cp="S1")
    pre0 = "broadcast(dp)" if use_o else "none"
    # After op1 transpose: tp=S1, cp=S2, contig=False. op2 gelu preserves contig=False.
    # op3 reshape: contiguous required; if dp=S0 dim 0 is occupied -> all_gather(cp); if dp=R (after broadcast) -> all_to_all(cp,0)!
    post3 = "all_to_all(cp,0)" if use_o else "all_gather(cp)"
    wrong_post3 = "all_gather(cp)" if use_o else "all_to_all(cp,0)"
    req = pdict(dp="R" if use_o else "S0", tp="S1", cp="S0" if use_o else "R")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "reshape", "params": {"shape": [b, 3 * h, s]}},
            {"op_id": "op4", "op": "softmax"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", pre0, pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "contiguous", None, post3),
        make_step("op4", "none", None, "none"),
    ]
    alts: dict[Cell, list[Any]] = {
        (0, "w"): [pdict(), pdict(tp="S0")],
        (3, "pre"): ["none"],
        (3, "post"): ["none", wrong_post3, "all_to_all(cp,1)"],
        (4, "pre"): ["all_gather(tp)"],
    }
    if use_o:
        alts[(0, "pre")] = ["none", "all_gather(cp)"]
    return Draft(spec, gold, alts, core=((3, "pre"), (3, "post")))


def _gen_nonadj_norm_t_gelu_reshape_mm_g(rng: random.Random, idx: int) -> Draft:
    """N, T, G, R, M, G (6-op chain): non-adjacent transpose -> gelu -> contiguous -> reshape -> col/row matmul -> gelu."""
    dp, tp, cp = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = cp * unit * rng.choice([1, 2])
    h = tp * unit * rng.choice([1, 2])
    h2 = tp * unit * rng.choice([1, 2])
    inp = pdict(dp="S0", cp="S1")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_out", "shape": [s, h2]}},
            {"op_id": "op5", "op": "gelu"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S2"),
    }
    gold = [
        make_step("op0", "none", None, "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "contiguous", None, "all_gather(cp)"),
        make_step("op4", "none", pdict(tp="S1"), "none"),
        make_step("op5", "none", None, "none"),
    ]
    alts = {
        (0, "pre"): ["all_gather(cp)"],
        (3, "pre"): ["none"],
        (3, "post"): ["none", "all_to_all(cp,0)", "all_to_all(cp,1)"],
        (4, "w"): [pdict(), pdict(tp="S0")],
        (5, "post"): ["all_gather(tp)"],
    }
    return Draft(spec, gold, alts, core=((3, "pre"), (3, "post")))


def _gen_nonadj_t_gelu_t_reshape_mm(rng: random.Random, idx: int) -> Draft:
    """T, G, T, R, M, N (6-op double-transpose + non-adjacent gelu): both transposes leave contig=False; reshape still requires contiguous."""
    dp, tp, cp = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = cp * unit * rng.choice([1, 2])
    h = tp * unit * rng.choice([1, 2])
    h2 = tp * unit * rng.choice([1, 2])
    s2_tp = rng.random() < 0.55
    inp = pdict(dp="S0", tp="S2" if s2_tp else "R", cp="S1")
    if s2_tp:
        w4, post4 = pdict(tp="S0"), "all_reduce(tp)"
        req = pdict(dp="S0", cp="S1")
    else:
        w4, post4 = pdict(tp="S1"), "all_gather(tp)"
        req = pdict(dp="S0", cp="S1")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op3", "op": "reshape", "params": {"shape": [b, s, h]}},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_proj", "shape": [h, h2]}},
            {"op_id": "op5", "op": "rmsnorm"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", "none", None, "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "contiguous", None, "none"),
        make_step("op4", "none", w4, post4),
        make_step("op5", "none", None, "none"),
    ]
    alts = {
        (3, "pre"): ["none"],
        (3, "post"): ["all_gather(cp)", "all_to_all(cp,0)"],
        (4, "w"): [pdict(tp="S1"), pdict()] if s2_tp else [pdict(tp="S0"), pdict()],
        (4, "post"): ["none", "reduce_scatter(tp,1)", "all_gather(tp)"] if s2_tp else ["none", "all_to_all(tp,0)"],
    }
    return Draft(spec, gold, alts, core=((3, "pre"), (4, "post")))


# ==================== Group 4: Dim-0-occupied all_gather / broadcast cascades (4 train families) ====================

def _gen_occ0_mm_t_softmax_mm(rng: random.Random, idx: int) -> Draft:
    """M, T, S, M, G: dim-0 occupancy law after transpose (dp=S0 -> all_gather(cp); dp=1 -> all_to_all(cp,0))."""
    tp, cp = rng.choice([2, 4]), rng.choice([2, 4])
    dp = rng.choice([1, 2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = (dp if dp > 1 else cp) * rng.choice([1, 2])
    s = cp * unit * rng.choice([1, 2])
    h = tp * unit
    h2 = tp * unit * rng.choice([1, 2])
    inp = pdict(dp="S0" if dp > 1 else "R", cp="S1")
    bridge = "all_gather(cp)" if dp > 1 else "all_to_all(cp,0)"
    wrong_bridge = "all_to_all(cp,0)" if dp > 1 else "all_gather(cp)"
    req = pdict(dp="S0" if dp > 1 else "R", tp="S1", cp="R" if dp > 1 else "S0")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_in", "shape": [h, h]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "softmax"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_out", "shape": [s, h2]}},
            {"op_id": "op4", "op": "gelu"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", bridge, None, "none"),
        make_step("op3", "none", pdict(), "none"),
        make_step("op4", "none", None, "none"),
    ]
    alts = {
        (0, "w"): [pdict(), pdict(tp="S0")],
        (1, "post"): ["all_to_all(cp,0)"] if dp > 1 else ["all_gather(cp)"],
        (2, "pre"): ["none", wrong_bridge, "all_to_all(cp,1)"],
        (3, "w"): [pdict(tp="S1"), pdict(tp="S0")],
    }
    return Draft(spec, gold, alts, core=((2, "pre"),))


def _gen_occ0_bcast_sp_gelu_norm_mm_g_mm(rng: random.Random, idx: int) -> Draft:
    """G, N, M, G, M: owner-0 broadcast cascade into sequence-parallel all_gather + row-parallel reduce_scatter/all_reduce."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    ep = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = max(dp, ep) * rng.choice([1, 2])
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    ff = tp * unit * rng.choice([2, 3])
    want_s1 = rng.random() < 0.70
    bcast_ax = "dp" if ep == 1 or rng.random() < 0.65 else "ep"
    if bcast_ax == "dp":
        inp = pdict(dp="O", tp="S1", ep="S0" if ep > 1 else "R")
        req = pdict(tp="S1" if want_s1 else "R", ep="S0" if ep > 1 else "R")
    else:
        inp = pdict(dp="S0", tp="S1", ep="O")
        req = pdict(dp="S0", tp="S1" if want_s1 else "R")
    pre0 = f"broadcast({bcast_ax})"
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": ep}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "rmsnorm"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_up", "shape": [h, ff]}},
            {"op_id": "op3", "op": "gelu"},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", pre0, None, "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "all_gather(tp)", pdict(tp="S1"), "none"),
        make_step("op3", "none", None, "none"),
        make_step("op4", "none", pdict(tp="S0"), _row_post(want_s1)),
    ]
    alts = {
        (0, "pre"): ["none", f"all_gather({bcast_ax})", f"all_reduce({bcast_ax})"],
        (2, "pre"): ["none", "all_to_all(tp,0)", "all_to_all(tp,2)"],
        (2, "w"): [pdict(), pdict(tp="S0")],
        (4, "w"): [pdict(), pdict(tp="S1")],
        (4, "post"): _row_post_alts(want_s1),
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (2, "pre"), (4, "post")), hbm_slack=1.0)


def _gen_occ0_bcast_qkv_mm_norm(rng: random.Random, idx: int) -> Draft:
    """Q, M, N, G: compound owner-0 broadcast + sequence-parallel all_gather on op0, then row-parallel matmul + norm."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    ep = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = max(dp, ep) * rng.choice([1, 2])
    s = tp * unit * rng.choice([1, 2])
    h = tp * unit
    want_s1 = rng.random() < 0.70
    if ep > 1 and rng.random() < 0.5:
        bcast_ax = "ep"
        inp = pdict(dp="S0", tp="S1", ep="O")
        req = pdict(dp="S0", tp="S1" if want_s1 else "R")
    else:
        bcast_ax = "dp"
        inp = pdict(dp="O", tp="S1", ep="S0" if ep > 1 else "R")
        req = pdict(tp="S1" if want_s1 else "R", ep="S0" if ep > 1 else "R")
    pre0 = f"broadcast({bcast_ax});all_gather(tp)"
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": ep}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_out", "shape": [3 * h, h]}},
            {"op_id": "op2", "op": "rmsnorm"},
            {"op_id": "op3", "op": "gelu"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", pre0, pdict(tp="S1"), "none"),
        make_step("op1", "none", pdict(tp="S0"), _row_post(want_s1)),
        make_step("op2", "none", None, "none"),
        make_step("op3", "none", None, "none"),
    ]
    alts = {
        (0, "pre"): ["none", f"broadcast({bcast_ax})", "all_gather(tp)", f"broadcast({bcast_ax});all_to_all(tp,0)"],
        (0, "w"): [pdict(), pdict(tp="S0")],
        (1, "w"): [pdict(), pdict(tp="S1")],
        (1, "post"): _row_post_alts(want_s1),
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (1, "post")), hbm_slack=1.0)


def _gen_occ0_bcast_t_norm_mm_sm(rng: random.Random, idx: int) -> Draft:
    """N, T, N, M, S: owner-0 broadcast on tp/ep + dim-0 occupied by dp=S0 forces all_gather(cp) after transpose."""
    dp, tp, cp = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = dp * rng.choice([1, 2])
    s = cp * unit * rng.choice([1, 2])
    h = tp * unit * rng.choice([1, 2])
    h2 = tp * unit * rng.choice([1, 2])
    inp = pdict(dp="S0", tp="O", cp="S1")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "rmsnorm"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_proj", "shape": [s, h2]}},
            {"op_id": "op4", "op": "softmax"},
        ],
        "required_out_placement": pdict(dp="S0"),
    }
    gold = [
        make_step("op0", "broadcast(tp)", None, "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "all_gather(cp)", None, "none"),
        make_step("op3", "none", pdict(tp="S1"), "none"),
        make_step("op4", "all_gather(tp)", None, "none"),
    ]
    alts = {
        (0, "pre"): ["none", "all_reduce(tp)", "all_gather(tp)"],
        (2, "pre"): ["none", "all_to_all(cp,0)", "all_to_all(cp,1)"],
        (3, "w"): [pdict(), pdict(tp="S0")],
        (4, "pre"): ["none", "all_to_all(tp,0)"],
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (2, "pre"), (4, "pre")))


# ==================== Disjoint Val-Only Structural Families (8 families -> 30 val tasks) ====================

def _gen_val_tp1_norm_expert_down_sm(rng: random.Random, idx: int) -> Draft:
    """Val tp=1 #1: N, E, M, S with tp=1."""
    dp, cp, ep = rng.choice([1, 2]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e, t, h, ff = ep * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), unit * rng.choice([1, 2]), unit * rng.choice([2, 3])
    inp = pdict(dp="O", cp="S1", ep="S2") if dp > 1 else pdict(cp="S1", ep="S2")
    pre0 = "broadcast(dp);all_to_all(ep,0)" if dp > 1 else "all_to_all(ep,0)"
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op3", "op": "softmax"},
        ],
        "required_out_placement": pdict(cp="S1", ep="S0"),
    }
    gold = [
        make_step("op0", pre0, None, "none"),
        make_step("op1", "none", pdict(ep="S0"), "none"),
        make_step("op2", "none", pdict(), "none"),
        make_step("op3", "none", None, "none"),
    ]
    alts = {
        (0, "pre"): ["none", "all_gather(ep)"],
        (1, "w"): [pdict(tp="S2", ep="S0"), pdict(), pdict(tp="S2")],
        (2, "w"): [pdict(tp="S0"), pdict(ep="S0")],
        (2, "post"): ["all_reduce(tp)", "reduce_scatter(tp,1)"],
    }
    return Draft(spec, gold, alts, core=((1, "w"), (2, "post")))


def _gen_val_tp1_mm_gelu_expert_down(rng: random.Random, idx: int) -> Draft:
    """Val tp=1 #2: M, G, E, M with tp=1."""
    dp, cp, ep = rng.choice([1, 2]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e, t, h, ff = ep * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), unit * rng.choice([1, 2]), unit * rng.choice([2, 3])
    inp = pdict(dp="O", cp="S1", ep="S0") if dp > 1 else pdict(cp="S1", ep="S0")
    pre0 = "broadcast(dp)" if dp > 1 else "none"
    spec = {
        "mesh": {"dp": dp, "tp": 1, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_in", "shape": [h, h]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
        ],
        "required_out_placement": pdict(cp="S1", ep="S0"),
    }
    gold = [
        make_step("op0", pre0, pdict(), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(ep="S0"), "none"),
        make_step("op3", "none", pdict(), "none"),
    ]
    alts: dict[Cell, list[Any]] = {
        (0, "w"): [pdict(tp="S1"), pdict(ep="S0")],
        (2, "w"): [pdict(tp="S2", ep="S0"), pdict(), pdict(tp="S2")],
        (3, "w"): [pdict(tp="S0"), pdict(ep="S0")],
        (3, "post"): ["all_reduce(tp)", "reduce_scatter(tp,1)"],
    }
    if dp > 1:
        alts[(0, "pre")] = ["none", "all_reduce(tp)"]
    return Draft(spec, gold, alts, core=((2, "w"), (3, "post")))


def _gen_val_s2init_rowpar_sm_qkv(rng: random.Random, idx: int) -> Draft:
    """Val S2-init #1: M, S, Q, G starting with tp=S2."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit
    inp = pdict(dp="S0", tp="S2")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_row", "shape": [h, h]}},
            {"op_id": "op1", "op": "softmax"},
            {"op_id": "op2", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op3", "op": "gelu"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S2"),
    }
    gold = [
        make_step("op0", "none", pdict(tp="S0"), "all_reduce(tp)"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", pdict(tp="S1"), "none"),
        make_step("op3", "none", None, "none"),
    ]
    alts = {
        (0, "w"): [pdict(tp="S1"), pdict()],
        (0, "post"): ["none", "reduce_scatter(tp,1)", "all_gather(tp)"],
        (2, "w"): [pdict(tp="S0"), pdict()],
        (3, "post"): ["all_gather(tp)"],
    }
    return Draft(spec, gold, alts, core=((0, "w"), (0, "post")))


def _gen_val_s2init_norm_mm_mm_sm(rng: random.Random, idx: int) -> Draft:
    """Val S2-init #2: N, M, M, S starting with cp=S2 and dp=S0 (or dp=1)."""
    tp, cp = rng.choice([2, 4]), rng.choice([2, 4])
    dp = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = (dp if dp > 1 else cp) * rng.choice([1, 2])
    s = tp * unit * rng.choice([1, 2])
    h = max(tp, cp) * unit
    ff = tp * unit * rng.choice([2, 3])
    want_s1 = rng.random() < 0.6
    inp = pdict(dp="S0" if dp > 1 else "R", tp="S1", cp="S2")
    pre0 = "all_gather(cp)" if dp > 1 else "all_to_all(cp,0)"
    wrong_pre0 = "all_to_all(cp,0)" if dp > 1 else "all_gather(cp)"
    req = pdict(dp="S0" if dp > 1 else "R", tp="S1" if want_s1 else "R", cp="R" if dp > 1 else "S0")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "rmsnorm"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_up", "shape": [h, ff]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op3", "op": "softmax"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", pre0, None, "none"),
        make_step("op1", "all_gather(tp)", pdict(tp="S1"), "none"),
        make_step("op2", "none", pdict(tp="S0"), _row_post(want_s1)),
        make_step("op3", "none", None, "none"),
    ]
    alts = {
        (0, "pre"): ["none", wrong_pre0, "all_to_all(cp,1)"],
        (1, "pre"): ["none", "all_to_all(tp,2)"],
        (1, "w"): [pdict(), pdict(tp="S0")],
        (2, "w"): [pdict(), pdict(tp="S1")],
        (2, "post"): _row_post_alts(want_s1),
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (2, "post")), hbm_slack=1.0)


def _gen_val_nonadj_gelu_t_gelu_reshape_mm(rng: random.Random, idx: int) -> Draft:
    """Val non-adjacent contiguous #1: G, T, G, R, M."""
    dp, tp, cp = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, n = dp * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), unit * rng.choice([1, 2]), tp * unit * rng.choice([1, 2])
    inp = pdict(dp="S0", cp="S1")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_out", "shape": [s, n]}},
        ],
        "required_out_placement": pdict(dp="S0", tp="S2"),
    }
    gold = [
        make_step("op0", "none", None, "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "contiguous", None, "all_gather(cp)"),
        make_step("op4", "none", pdict(tp="S1"), "none"),
    ]
    alts = {
        (0, "post"): ["all_gather(cp)"],
        (3, "pre"): ["none"],
        (3, "post"): ["none", "all_to_all(cp,0)", "all_to_all(cp,1)"],
        (4, "w"): [pdict(), pdict(tp="S0")],
    }
    return Draft(spec, gold, alts, core=((3, "pre"), (3, "post")))


def _gen_val_nonadj_mm_t_gelu_reshape_sm_mm(rng: random.Random, idx: int) -> Draft:
    """Val non-adjacent contiguous #2 (6-op): M, T, G, R, S, M."""
    dp, tp, cp = rng.choice([1, 2]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = (dp if dp > 1 else cp) * rng.choice([1, 2])
    s, h, h2 = cp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([1, 2])
    inp = pdict(dp="S0" if dp > 1 else "R", cp="S1")
    post3 = "all_gather(cp)" if dp > 1 else "all_to_all(cp,0)"
    wrong_post3 = "all_to_all(cp,0)" if dp > 1 else "all_gather(cp)"
    req = pdict(dp="S0" if dp > 1 else "R", tp="S1", cp="R" if dp > 1 else "S0")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_in", "shape": [h, h]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op4", "op": "softmax"},
            {"op_id": "op5", "op": "matmul", "weight": {"name": "w_out", "shape": [s, h2]}},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", "none", None, "none"),
        make_step("op3", "contiguous", None, post3),
        make_step("op4", "none", None, "none"),
        make_step("op5", "none", pdict(), "none"),
    ]
    alts = {
        (0, "w"): [pdict(), pdict(tp="S0")],
        (3, "pre"): ["none"],
        (3, "post"): ["none", wrong_post3, "all_to_all(cp,1)"],
        (5, "w"): [pdict(tp="S1"), pdict(tp="S0")],
    }
    return Draft(spec, gold, alts, core=((3, "pre"), (3, "post")))


def _gen_val_occ0_qkv_t_softmax_mm(rng: random.Random, idx: int) -> Draft:
    """Val dim-0 occupancy #1: Q, T, S, M."""
    tp, cp = rng.choice([2, 4]), rng.choice([2, 4])
    dp = rng.choice([1, 2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = (dp if dp > 1 else cp) * rng.choice([1, 2])
    s, h, h2 = cp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([1, 2])
    inp = pdict(dp="S0" if dp > 1 else "R", cp="S1")
    bridge = "all_gather(cp)" if dp > 1 else "all_to_all(cp,0)"
    wrong_bridge = "all_to_all(cp,0)" if dp > 1 else "all_gather(cp)"
    req = pdict(dp="S0" if dp > 1 else "R", tp="S1", cp="R" if dp > 1 else "S0")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "softmax"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_out", "shape": [s, h2]}},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", "none", pdict(tp="S1"), "none"),
        make_step("op1", "none", None, "none"),
        make_step("op2", bridge, None, "none"),
        make_step("op3", "none", pdict(), "none"),
    ]
    alts = {
        (0, "w"): [pdict(), pdict(tp="S0")],
        (1, "post"): ["all_to_all(cp,0)"] if dp > 1 else ["all_gather(cp)"],
        (2, "pre"): ["none", wrong_bridge, "all_to_all(cp,1)"],
        (3, "w"): [pdict(tp="S1"), pdict(tp="S0")],
    }
    return Draft(spec, gold, alts, core=((2, "pre"),))


def _gen_val_occ0_bcast_sp_sm_mm_norm_mm(rng: random.Random, idx: int) -> Draft:
    """Val owner-0 broadcast + SP cascade #2: S, M, N, M, G."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    ep = rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b = max(dp, ep) * rng.choice([1, 2])
    s, h, ff = tp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    want_s1 = rng.random() < 0.70
    bcast_ax = "dp" if ep == 1 or rng.random() < 0.6 else "ep"
    if bcast_ax == "dp":
        inp = pdict(dp="O", tp="S1", ep="S0" if ep > 1 else "R")
        req = pdict(tp="S1" if want_s1 else "R", ep="S0" if ep > 1 else "R")
    else:
        inp = pdict(dp="S0", tp="S1", ep="O")
        req = pdict(dp="S0", tp="S1" if want_s1 else "R")
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": ep}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "softmax"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_up", "shape": [h, ff]}},
            {"op_id": "op2", "op": "rmsnorm"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op4", "op": "gelu"},
        ],
        "required_out_placement": req,
    }
    gold = [
        make_step("op0", f"broadcast({bcast_ax})", None, "none"),
        make_step("op1", "all_gather(tp)", pdict(tp="S1"), "none"),
        make_step("op2", "all_gather(tp)", None, "none"),
        make_step("op3", "none", pdict(tp="S1"), "all_to_all(tp,1)" if want_s1 else "all_gather(tp)"),
        make_step("op4", "none", None, "none"),
    ]
    alts = {
        (0, "pre"): ["none", f"all_gather({bcast_ax})"],
        (1, "pre"): ["none", "all_to_all(tp,0)"],
        (1, "w"): [pdict(), pdict(tp="S0")],
        (2, "pre"): ["none", "all_to_all(tp,0)"],
        (3, "post"): ["none", "all_reduce(tp)", "all_gather(tp)" if want_s1 else "all_to_all(tp,1)"],
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (2, "pre"), (3, "post")))


TRAIN_BUILDERS = {
    # Group 1: tp=1 inactive axis (4 x 30 = 120)
    "r6_tp1_expert_down_gelu_norm_mm": _gen_tp1_expert_down_gelu_norm_mm,
    "r6_tp1_qkv_gelu_expert_down": _gen_tp1_qkv_gelu_expert_down,
    "r6_tp1_gelu_sm_expert_down": _gen_tp1_gelu_sm_expert_down,
    "r6_tp1_qkv_norm_mm_gelu_mm": _gen_tp1_qkv_norm_mm_gelu_mm,
    # Group 2: S2-initialized inputs (4 x 30 = 120)
    "r6_s2init_rowpar_norm_colpar_sm": _gen_s2init_rowpar_norm_colpar_sm,
    "r6_s2init_rowpar_gelu_qkv": _gen_s2init_rowpar_gelu_qkv,
    "r6_s2init_gelu_rowpar_mm_norm": _gen_s2init_gelu_rowpar_mm_norm,
    "r6_s2init_softmax_mm_gelu_mm_g": _gen_s2init_softmax_mm_gelu_mm_g,
    # Group 3: Non-adjacent contiguous=False (4 x 30 = 120)
    "r6_nonadj_mm_t_gelu_reshape_mm": _gen_nonadj_mm_t_gelu_reshape_mm,
    "r6_nonadj_qkv_t_gelu_reshape_sm": _gen_nonadj_qkv_t_gelu_reshape_sm,
    "r6_nonadj_norm_t_gelu_reshape_mm_g": _gen_nonadj_norm_t_gelu_reshape_mm_g,
    "r6_nonadj_t_gelu_t_reshape_mm": _gen_nonadj_t_gelu_t_reshape_mm,
    # Group 4: Dim-0-occupied all_gather / broadcast cascades (4 x 30 = 120)
    "r6_occ0_mm_t_softmax_mm": _gen_occ0_mm_t_softmax_mm,
    "r6_occ0_bcast_sp_gelu_norm_mm_g_mm": _gen_occ0_bcast_sp_gelu_norm_mm_g_mm,
    "r6_occ0_bcast_qkv_mm_norm": _gen_occ0_bcast_qkv_mm_norm,
    "r6_occ0_bcast_t_norm_mm_sm": _gen_occ0_bcast_t_norm_mm_sm,
}

VAL_STRUCT_BUILDERS = {
    "val_r6_struct_tp1_norm_expert_down_sm": _gen_val_tp1_norm_expert_down_sm,
    "val_r6_struct_tp1_mm_gelu_expert_down": _gen_val_tp1_mm_gelu_expert_down,
    "val_r6_struct_s2init_rowpar_sm_qkv": _gen_val_s2init_rowpar_sm_qkv,
    "val_r6_struct_s2init_norm_mm_mm_sm": _gen_val_s2init_norm_mm_mm_sm,
    "val_r6_struct_nonadj_gelu_t_gelu_reshape_mm": _gen_val_nonadj_gelu_t_gelu_reshape_mm,
    "val_r6_struct_nonadj_mm_t_gelu_reshape_sm_mm": _gen_val_nonadj_mm_t_gelu_reshape_sm_mm,
    "val_r6_struct_occ0_qkv_t_softmax_mm": _gen_val_occ0_qkv_t_softmax_mm,
    "val_r6_struct_occ0_bcast_sp_sm_mm_norm_mm": _gen_val_occ0_bcast_sp_sm_mm_norm_mm,
}

TRAIN_FAMILIES = tuple(TRAIN_BUILDERS)
VAL_STRUCT_FAMILIES = tuple(VAL_STRUCT_BUILDERS)
SFT_NEW_COUNTS = {f: 30 for f in TRAIN_FAMILIES}  # 16 x 30 = 480 canonical structural rows
VAL_STRUCT_COUNTS = {
    f: n for f, n in zip(VAL_STRUCT_FAMILIES, (4, 4, 4, 4, 4, 4, 3, 3))
}  # 30 canonical structural val tasks


def generate_tasks_from_builders(
    builders: dict[str, Any],
    counts: dict[str, int],
    *,
    seed: int,
    id_offset: int,
    exclude_specs: set[str],
    id_prefix: str = "",
) -> list[dict[str, Any]]:
    """Generate unique verified canonical op0..opN tasks per family without repeating any spec."""
    tasks: list[dict[str, Any]] = []
    seen = set(exclude_specs)
    idx = id_offset
    for fam, want in counts.items():
        rng = random.Random(f"{seed}:{fam}")
        made = 0
        attempts = 0
        max_attempts = max(400, want * 120)
        while made < want:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(f"family {fam}: hit max_attempts={max_attempts} at {made}/{want}")
            idx += 1
            tid = f"{id_prefix}{fam}_{idx:05d}"
            try:
                task = _finish(tid, fam, builders[fam](rng, idx), rng)
            except Retry:
                continue
            if task["spec_fingerprint"] in seen:
                continue
            seen.add(task["spec_fingerprint"])
            tasks.append(task)
            made += 1
    return tasks
