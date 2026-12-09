"""13 train-only ShardSpec-Guard r4 families: every row repairs 2 to 4 independent faults at once.

r3 diagnosis (DIAGNOSIS_R4.md): its rows each break one cell (one pre, one weight or one post collective), so a model that fixes the first
visible fault ships a plan with the others untouched. Each family below is a new op-name sequence (none equals a held-out, fresh-999 or
validation topology, none is within one edit of a held-out or fresh-999 one) and injects 2 to 4 faults, each of which alone already fails
the verifier. The faults hit the rules r3 left thin: 4-axis weight synthesis, contiguous plus a bridge on one reshape, reduce_scatter(tp,1)
against all_reduce(tp) under a tight HBM cap, an input that is both owner-0 and partial, and prompt typos such as `broadcast O>R`.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PKG_DIR = HERE if (HERE / "generator.py").is_file() else HERE.parent / "pkg/warden_v2_halo/shardspec_guard"
sys.path.insert(0, str(PKG_DIR))
from common import format_gold_completion  # noqa: E402
from families_train_v2 import UNITS  # noqa: E402
from generator import finalize_task, make_step, pdict  # noqa: E402
from verifier import verify_completion  # noqa: E402

Cell = tuple[int, str]  # (op index, "pre" | "w" | "post")
TYPO = "broadcast O>R"  # the legend's own words typed where the collective belongs: valid for no parser, so any plan holding it fails tier 0
FAULT_COUNTS, FAULT_WEIGHTS = (2, 3, 4), (3.0, 4.5, 2.5)
HELDOUT_MESH_4D = (2, 2, 2, 2)


SIMULATOR_ERRORS = (IndexError, KeyError, ValueError)


class Retry(Exception):
    """This draw cannot carry 2 faults that each fail alone; the generator draws again."""


@dataclass
class Draft:
    spec: dict[str, Any]
    gold: list[dict[str, Any]]
    alts: dict[Cell, list[Any]]  # wrong values per cell; only those that fail the verifier alone are ever used
    core: tuple[Cell, ...] = ()  # cells every row of the family breaks: they carry the rule the family exists for
    hbm_slack: float = 1.04
    typo: bool = True


def _step(plan: list[dict[str, Any]], edits: dict[Cell, Any]) -> list[dict[str, Any]]:
    out = [dict(s) for s in plan]
    for (i, f), v in edits.items():
        s = out[i]
        out[i] = make_step(s["op_id"], v if f == "pre" else s["pre_collective"], v if f == "w" else s["weight_placement"], v if f == "post" else s["post_collective"])
    return out


def _cell_value(step: dict[str, Any], f: str) -> Any:
    return {"pre": step["pre_collective"], "w": step["weight_placement"], "post": step["post_collective"]}[f]


def _mesh4(rng: random.Random) -> tuple[int, int, int, int]:
    while True:
        mesh = tuple(rng.choice([2, 4]) for _ in range(4))
        if mesh != HELDOUT_MESH_4D:
            return mesh  # type: ignore[return-value]


def _finish(task_id: str, family: str, d: Draft, rng: random.Random) -> dict[str, Any]:
    """Budgets come from the gold plan; then k cells are broken, and a cell counts only when its wrong value alone fails the verifier."""
    gold = d.gold
    base = finalize_task(task_id, family, d.spec, gold, _step(gold, {(0, "pre"): TYPO}), hbm_slack=d.hbm_slack)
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
                continue  # the tier-2 simulator raises on a few plans; finalize_task would raise on them too
            if failing:
                valid.setdefault(cell, []).append(v)
    typo_cells = [(i, "pre") for i, st in enumerate(gold) if d.typo and "broadcast(dp)" in st["pre_collective"]]
    breakable = set(valid) | set(typo_cells)
    missing = [c for c in d.core if c not in breakable]
    if missing:
        raise Retry(f"core cell without a failing wrong value: {missing}")
    others = sorted(breakable - set(d.core))
    if len(d.core) + len(others) < 2:
        raise Retry("fewer than two breakable cells")
    rng.shuffle(others)
    k = max(len(d.core), rng.choices(FAULT_COUNTS, FAULT_WEIGHTS)[0])
    edits: dict[Cell, Any] = {}
    for cell in [*d.core, *others[: max(0, k - len(d.core))]]:
        if cell in typo_cells and (rng.random() < 0.55 or cell not in valid):
            edits[cell] = gold[cell[0]]["pre_collective"].replace("broadcast(dp)", TYPO, 1)
        else:
            edits[cell] = rng.choice(valid[cell])
    try:
        return finalize_task(task_id, family, d.spec, gold, _step(gold, edits), hbm_slack=d.hbm_slack)
    except SIMULATOR_ERRORS as exc:
        raise Retry(f"simulator error on the combined faults: {exc!r}") from exc
    except AssertionError as exc:
        if "unexpectedly PASSED" in str(exc):
            raise Retry("the faults cancel each other") from exc  # two wrong cells that together make a valid plan
        raise


def _gen_4d_expert_down_mix(rng: random.Random, idx: int) -> Draft:
    """E, M, G, M on a 4-axis mesh: the expert op needs weights synthesised from nothing (tp=S2, ep=S0, cp=R) and the down matmul a row-parallel post."""
    dp, tp, cp, ep = _mesh4(rng)
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e, t, h, ff = ep * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    inp, pre = rng.choice([
        (pdict(dp="O", cp="S1", ep="S2"), "broadcast(dp);all_to_all(ep,0)"),
        (pdict(dp="R", cp="S1", ep="S2"), "all_to_all(ep,0)"),
        (pdict(dp="O", cp="S1", ep="S0"), "broadcast(dp)"),
    ])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h], "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_mix", "shape": [h, h]}},
        ],
        "required_out_placement": pdict(cp="S1", ep="S0"),
    }
    gold = [make_step("op0", pre, pdict(tp="S2", ep="S0"), "none"), make_step("op1", "none", pdict(tp="S0"), "all_reduce(tp)"),
            make_step("op2", "none", None, "none"), make_step("op3", "none", pdict(), "none")]
    alts = {
        (0, "pre"): ["none", "all_gather(ep)", "broadcast(dp)"],
        (0, "w"): [pdict(), pdict(tp="S2", ep="S0", cp="S1")],
        (1, "post"): ["none", "reduce_scatter(tp,2)", "all_gather(tp)"],
        (1, "w"): [pdict(), pdict(tp="S1"), pdict(tp="S0", cp="S1")],
        (3, "w"): [pdict(tp="S0"), pdict(cp="S1"), pdict(ep="S0")],
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (0, "w"), (1, "post")), typo=False)


def _gen_4d_expert_down_colpar(rng: random.Random, idx: int) -> Draft:
    """E, M, M, G on a 4-axis mesh: row-parallel down projection, then a column-parallel matmul that leaves tp on the last dim."""
    dp, tp, cp, ep = _mesh4(rng)
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e, t, h = ep * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), tp * unit
    ff, n = tp * unit * rng.choice([2, 3]), tp * unit * rng.choice([1, 2])
    inp, pre = rng.choice([
        (pdict(dp="O", cp="S1", ep="S2"), "broadcast(dp);all_to_all(ep,0)"),
        (pdict(dp="O", cp="S1", ep="S0"), "broadcast(dp)"),
    ])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h], "input_placement": inp,
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_wide", "shape": [h, n]}},
            {"op_id": "op3", "op": "gelu"},
        ],
        "required_out_placement": pdict(tp="S2", cp="S1", ep="S0"),
    }
    gold = [make_step("op0", pre, pdict(tp="S2", ep="S0"), "none"), make_step("op1", "none", pdict(tp="S0"), "all_reduce(tp)"),
            make_step("op2", "none", pdict(tp="S1"), "none"), make_step("op3", "none", None, "none")]
    alts = {
        (0, "pre"): ["none", "all_gather(ep)", "broadcast(dp)"],
        (0, "w"): [pdict(), pdict(tp="S2", ep="S0", cp="S1")],
        (1, "post"): ["none", "reduce_scatter(tp,2)", "all_gather(tp)"],
        (1, "w"): [pdict(), pdict(tp="S1")],
        (2, "w"): [pdict(), pdict(tp="S0"), pdict(tp="S1", cp="S1")],
        (2, "post"): ["all_gather(tp)", "all_to_all(tp,1)"],
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (0, "w"), (1, "post")), typo=False)


def _gen_4d_mm_norm_down(rng: random.Random, idx: int) -> Draft:
    """M, M, G, N on a 4-axis mesh with only matmuls: owner-0 batch, cp on the sequence, ep on the batch dim, two projections and an all_reduce."""
    dp, tp, cp, ep = _mesh4(rng)
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, ff = ep * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": ep}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": pdict(dp="O", cp="S1", ep="S0"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_in", "shape": [h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_out", "shape": [ff, h]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "rmsnorm"},
        ],
        "required_out_placement": pdict(cp="S1", ep="S0"),
    }
    gold = [make_step("op0", "broadcast(dp)", pdict(tp="S1"), "none"), make_step("op1", "none", pdict(tp="S0"), "all_reduce(tp)"),
            make_step("op2", "none", None, "none"), make_step("op3", "none", None, "none")]
    alts = {
        (0, "pre"): ["none", "all_gather(ep)"],
        (0, "w"): [pdict(), pdict(tp="S1", cp="S1")],
        (1, "post"): ["none", "reduce_scatter(tp,2)", "all_gather(tp)"],
        (1, "w"): [pdict(), pdict(tp="S1"), pdict(tp="S0", cp="S1")],
        (3, "pre"): ["all_gather(cp)"],
    }
    return Draft(spec, gold, alts, core=((0, "pre"), (0, "w"), (1, "post")), typo=False)


def _gen_qkv_contig_a2a_restore(rng: random.Random, idx: int) -> Draft:
    """Q, T, R, N, T with dim 0 free: contiguous AND all_to_all(cp,0) on the reshape, and all_to_all(cp,1) after the last transpose to restore cp."""
    tp, cp = rng.choice([2, 4]), rng.choice([2, 4])
    dp = rng.choice([1, 2])  # dp>1 stays replicated here, so dim 0 stays free
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h = cp * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), tp * unit
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h], "input_placement": pdict(cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "qkv_proj", "weight": {"name": "w_qkv", "shape": [h, 3 * h]}},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "reshape", "params": {"shape": [b, 3 * h, s]}},
            {"op_id": "op3", "op": "rmsnorm"},
            {"op_id": "op4", "op": "transpose", "params": {"dims": [1, 2]}},
        ],
        "required_out_placement": pdict(tp="S2", cp="S1"),
    }
    gold = [make_step("op0", "none", pdict(tp="S1"), "none"), make_step("op1", "none", None, "none"),
            make_step("op2", "contiguous", None, "all_to_all(cp,0)"), make_step("op3", "none", None, "none"),
            make_step("op4", "none", None, "all_to_all(cp,1)")]
    alts = {
        (0, "w"): [pdict(), pdict(tp="S0")],
        (2, "pre"): ["none"],
        (2, "post"): ["none", "all_gather(cp)", "all_to_all(cp,1)"],
        (3, "post"): ["all_gather(cp)"],
        (4, "post"): ["none", "all_gather(cp)", "all_to_all(cp,2)"],
    }
    return Draft(spec, gold, alts, core=((2, "pre"), (2, "post")))


def _gen_gelu_contig_gather(rng: random.Random, idx: int) -> Draft:
    """G, T, R, S, M with dp owning dim 0 and tp owning nothing yet: contiguous AND all_gather(cp) on the reshape, then a column-parallel matmul."""
    tp, cp, dp = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, n = dp * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), unit * rng.choice([1, 2]), tp * unit * rng.choice([1, 2])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0", cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op3", "op": "softmax"},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_out", "shape": [s, n]}},
        ],
        "required_out_placement": pdict(dp="S0", tp="S2"),
    }
    gold = [make_step("op0", "none", None, "none"), make_step("op1", "none", None, "none"),
            make_step("op2", "contiguous", None, "all_gather(cp)"), make_step("op3", "none", None, "none"),
            make_step("op4", "none", pdict(tp="S1"), "none")]
    alts = {
        (0, "post"): ["all_gather(cp)"],
        (2, "pre"): ["none"],
        (2, "post"): ["none", "all_to_all(cp,0)", "all_to_all(cp,1)"],
        (4, "w"): [pdict(), pdict(tp="S0")],
        (4, "post"): ["all_gather(tp)"],
    }
    return Draft(spec, gold, alts, core=((2, "pre"), (2, "post")))


def _gen_gelu_contig_roundtrip(rng: random.Random, idx: int) -> Draft:
    """G, T, R, T, M: the transposes cancel, so cp never leaves dim 1 and a bridge on the reshape is wrong; only contiguous is owed."""
    tp, cp, dp = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, n = dp * rng.choice([1, 2]), cp * unit * rng.choice([1, 2]), unit * rng.choice([1, 2]), tp * unit * rng.choice([1, 2])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": cp, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h],
        "input_placement": pdict(dp="S0", cp="S1"),
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op2", "op": "reshape", "params": {"shape": [b, h, s]}},
            {"op_id": "op3", "op": "transpose", "params": {"dims": [1, 2]}},
            {"op_id": "op4", "op": "matmul", "weight": {"name": "w_out", "shape": [h, n]}},
        ],
        "required_out_placement": pdict(dp="S0", tp="S2", cp="S1"),
    }
    gold = [make_step("op0", "none", None, "none"), make_step("op1", "none", None, "none"),
            make_step("op2", "contiguous", None, "none"), make_step("op3", "none", None, "none"),
            make_step("op4", "none", pdict(tp="S1"), "none")]
    alts = {
        (0, "post"): ["all_gather(cp)"],
        (1, "post"): ["all_gather(cp)"],
        (2, "pre"): ["none"],
        (2, "post"): ["all_gather(cp)", "all_to_all(cp,1)"],
        (4, "w"): [pdict(), pdict(tp="S0")],
        (4, "post"): ["all_gather(tp)"],
    }
    return Draft(spec, gold, alts, core=((2, "pre"),))


def _row_post(want_s1: bool) -> str:
    return "reduce_scatter(tp,1)" if want_s1 else "all_reduce(tp)"


def _row_post_alts(want_s1: bool) -> list[str]:
    return ["none", "all_reduce(tp)", "reduce_scatter(tp,2)", "reduce_scatter(tp,0)"] if want_s1 else ["none", "reduce_scatter(tp,1)", "all_gather(tp)"]


def _gen_mm_gelu_rowpar_softmax(rng: random.Random, idx: int) -> Draft:
    """M, G, M, S under a cap equal to the gold peak: the row-parallel post is reduce_scatter(tp,1) when want tp=S1, all_reduce(tp) when want tp=R."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, ff = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    want_s1 = rng.random() < 0.8
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h], "input_placement": pdict(dp="S0"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_in", "shape": [h, ff]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_out", "shape": [ff, h]}},
            {"op_id": "op3", "op": "softmax"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1") if want_s1 else pdict(dp="S0"),
    }
    gold = [make_step("op0", "none", pdict(tp="S1"), "none"), make_step("op1", "none", None, "none"),
            make_step("op2", "none", pdict(tp="S0"), _row_post(want_s1)), make_step("op3", "none", None, "none")]
    alts = {
        (0, "w"): [pdict(), pdict(tp="S0")],
        (2, "w"): [pdict(), pdict(tp="S1")],
        (2, "post"): _row_post_alts(want_s1),
        (3, "pre"): ["all_gather(tp)"] if want_s1 else [],
    }
    return Draft(spec, gold, alts, core=((2, "post"),), hbm_slack=1.0)


def _gen_mm_chain_rs_replicated_tail(rng: random.Random, idx: int) -> Draft:
    """M, M, M, G: the row-parallel matmul scatters to S1 and the last matmul keeps a fully replicated weight on the S1 input."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, ff = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    h2 = unit * rng.choice([1, 2])
    want_s1 = rng.random() < 0.8
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h], "input_placement": pdict(dp="S0"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_up", "shape": [h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_tail", "shape": [h, h2]}},
            {"op_id": "op3", "op": "gelu"},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1") if want_s1 else pdict(dp="S0"),
    }
    gold = [make_step("op0", "none", pdict(tp="S1"), "none"), make_step("op1", "none", pdict(tp="S0"), _row_post(want_s1)),
            make_step("op2", "none", pdict(), "none"), make_step("op3", "none", None, "none")]
    alts = {
        (0, "w"): [pdict(), pdict(tp="S0")],
        (1, "w"): [pdict(), pdict(tp="S1")],
        (1, "post"): _row_post_alts(want_s1),
        (2, "w"): [pdict(tp="S1"), pdict(tp="S0")],
    }
    return Draft(spec, gold, alts, core=((1, "post"),), hbm_slack=1.0)


def _gen_moe_rowpar_gelu_softmax(rng: random.Random, idx: int) -> Draft:
    """E, M, G, S: dispatch to the expert axis, then the down projection scatters tp onto dim 1; a weight that replicates ep overruns the cap."""
    tp, ep, dp = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([1, 2])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e, t, h, ff = ep * rng.choice([1, 2]), max(tp, ep) * unit, tp * unit, tp * unit * rng.choice([2, 3])
    want_s1 = rng.random() < 0.8
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h],
        "input_placement": pdict(ep=rng.choice(["S1", "S2"])),
        "ops": [
            {"op_id": "op0", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "softmax"},
        ],
        "required_out_placement": pdict(tp="S1", ep="S0") if want_s1 else pdict(ep="S0"),
    }
    gold = [make_step("op0", "all_to_all(ep,0)", pdict(tp="S2", ep="S0"), "none"), make_step("op1", "none", pdict(tp="S0"), _row_post(want_s1)),
            make_step("op2", "none", None, "none"), make_step("op3", "none", None, "none")]
    alts = {
        (0, "pre"): ["none", "all_gather(ep)"],
        (0, "w"): [pdict(tp="S2"), pdict(ep="S0"), pdict()],
        (1, "w"): [pdict(), pdict(tp="S1")],
        (1, "post"): _row_post_alts(want_s1),
    }
    return Draft(spec, gold, alts, core=((1, "post"),), hbm_slack=1.0)


def _gen_sp_mlp_gather_scatter(rng: random.Random, idx: int) -> Draft:
    """G, M, G, M on a sequence-parallel input: gather before the column-parallel matmul, scatter back to S1 (or all_reduce when want tp=R)."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, ff = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    want_s1 = rng.random() < 0.75
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h], "input_placement": pdict(dp="S0", tp="S1"),
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "matmul", "weight": {"name": "w_up", "shape": [h, ff]}},
            {"op_id": "op2", "op": "gelu"},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
        ],
        "required_out_placement": pdict(dp="S0", tp="S1") if want_s1 else pdict(dp="S0"),
    }
    gold = [make_step("op0", "none", None, "none"), make_step("op1", "all_gather(tp)", pdict(tp="S1"), "none"),
            make_step("op2", "none", None, "none"), make_step("op3", "none", pdict(tp="S0"), _row_post(want_s1))]
    alts = {
        (0, "post"): ["all_gather(tp)"],
        (1, "pre"): ["none", "all_to_all(tp,2)"],
        (1, "w"): [pdict(), pdict(tp="S0")],
        (3, "w"): [pdict(), pdict(tp="S1")],
        (3, "post"): _row_post_alts(want_s1),
    }
    return Draft(spec, gold, alts, core=((3, "post"),), hbm_slack=1.0)


def _owner_partial_pre(scatter: bool) -> str:
    return "broadcast(dp);reduce_scatter(tp,1)" if scatter else "broadcast(dp);all_reduce(tp)"


_OP_PRE_ALTS = ["none", "broadcast(dp)", "all_reduce(tp)", "reduce_scatter(tp,1)", "broadcast(dp);all_reduce(tp)", "broadcast(dp);reduce_scatter(tp,1)",
                "broadcast(dp);reduce_scatter(tp,2)", "all_reduce(tp);broadcast(dp)"]


def _gen_op_norm_gelu_chain(rng: random.Random, idx: int) -> Draft:
    """N, G, M, M with an input that is owner-0 on dp AND partial on tp: one compound pre-collective, then either replicated tails or col/row-parallel."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, ff = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    scatter = rng.random() < 0.4
    want_s1 = scatter or rng.random() < 0.5
    h2 = unit * rng.choice([1, 2])
    ops = [
        {"op_id": "op0", "op": "rmsnorm"},
        {"op_id": "op1", "op": "gelu"},
        {"op_id": "op2", "op": "matmul", "weight": {"name": "w_a", "shape": [h, ff]}},
        {"op_id": "op3", "op": "matmul", "weight": {"name": "w_b", "shape": [ff, h2 if scatter else h]}},
    ]
    spec = {"mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h], "input_placement": pdict(dp="O", tp="P"),
            "ops": ops, "required_out_placement": pdict(tp="S1") if want_s1 else pdict()}
    pre = _owner_partial_pre(scatter)
    if scatter:
        gold = [make_step("op0", pre, None, "none"), make_step("op1", "none", None, "none"), make_step("op2", "none", pdict(), "none"), make_step("op3", "none", pdict(), "none")]
        alts = {(0, "pre"): _OP_PRE_ALTS, (2, "w"): [pdict(tp="S1"), pdict(tp="S0")], (3, "w"): [pdict(tp="S1"), pdict(tp="S0")], (1, "post"): ["all_gather(tp)"]}
    else:
        gold = [make_step("op0", pre, None, "none"), make_step("op1", "none", None, "none"), make_step("op2", "none", pdict(tp="S1"), "none"),
                make_step("op3", "none", pdict(tp="S0"), _row_post(want_s1))]
        alts = {(0, "pre"): _OP_PRE_ALTS, (2, "w"): [pdict(), pdict(tp="S0")], (3, "w"): [pdict(), pdict(tp="S1")], (3, "post"): _row_post_alts(want_s1)}
    return Draft(spec, gold, alts, core=((0, "pre"),))


def _gen_op_gelu_expert_tail(rng: random.Random, idx: int) -> Draft:
    """G, E, M, M with owner-0 dp, partial tp and an expert axis: after swiglu_expert the ep=S0 matmul keeps W=R R R R."""
    dp, tp, ep = rng.choice([2, 4]), rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    e, t, h, ff = ep * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    scatter = rng.random() < 0.45
    want_s1 = scatter or rng.random() < 0.5
    h2 = unit * rng.choice([1, 2])
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": ep}, "elem_bytes": elem, "input_shape": [e, t, h], "input_placement": pdict(dp="O", tp="P", ep="S0"),
        "ops": [
            {"op_id": "op0", "op": "gelu"},
            {"op_id": "op1", "op": "swiglu_expert", "weight": {"name": "w_up", "shape": [e, h, ff]}},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_down", "shape": [ff, h]}},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_tail", "shape": [h, h2]}},
        ],
        "required_out_placement": pdict(tp="S1", ep="S0") if want_s1 else pdict(ep="S0"),
    }
    pre = _owner_partial_pre(scatter)
    if scatter:
        gold = [make_step("op0", pre, None, "none"), make_step("op1", "none", pdict(ep="S0"), "none"), make_step("op2", "none", pdict(), "none"), make_step("op3", "none", pdict(), "none")]
        alts = {(0, "pre"): _OP_PRE_ALTS, (1, "w"): [pdict(), pdict(tp="S2", ep="S0"), pdict(ep="S0", cp="S1")], (2, "w"): [pdict(tp="S1"), pdict(tp="S0"), pdict(ep="S0")],
                (3, "w"): [pdict(tp="S1"), pdict(ep="S0")]}
    else:
        gold = [make_step("op0", pre, None, "none"), make_step("op1", "none", pdict(tp="S2", ep="S0"), "none"), make_step("op2", "none", pdict(tp="S0"), _row_post(want_s1)),
                make_step("op3", "none", pdict(), "none")]
        alts = {(0, "pre"): _OP_PRE_ALTS, (1, "w"): [pdict(), pdict(ep="S0"), pdict(tp="S2")], (2, "w"): [pdict(), pdict(tp="S1")], (2, "post"): _row_post_alts(want_s1),
                (3, "w"): [pdict(tp="S0"), pdict(ep="S0")]}
    return Draft(spec, gold, alts, core=((0, "pre"),))


def _gen_op_mm_gelu_tail(rng: random.Random, idx: int) -> Draft:
    """M, G, M, M with an owner-0 and partial input: the first matmul is column-parallel only after an all_reduce, replicated after a scatter."""
    dp, tp = rng.choice([2, 4]), rng.choice([2, 4])
    unit, elem = rng.choice(UNITS), rng.choice([2, 4])
    b, s, h, ff = dp * rng.choice([1, 2]), tp * unit * rng.choice([1, 2]), tp * unit, tp * unit * rng.choice([2, 3])
    h2 = unit * rng.choice([1, 2])
    scatter = rng.random() < 0.4
    want_s1 = scatter or rng.random() < 0.5
    spec = {
        "mesh": {"dp": dp, "tp": tp, "cp": 1, "ep": 1}, "elem_bytes": elem, "input_shape": [b, s, h], "input_placement": pdict(dp="O", tp="P"),
        "ops": [
            {"op_id": "op0", "op": "matmul", "weight": {"name": "w_a", "shape": [h, ff]}},
            {"op_id": "op1", "op": "gelu"},
            {"op_id": "op2", "op": "matmul", "weight": {"name": "w_b", "shape": [ff, h]}},
            {"op_id": "op3", "op": "matmul", "weight": {"name": "w_c", "shape": [h, h2]}},
        ],
        "required_out_placement": pdict(tp="S1") if want_s1 else pdict(),
    }
    pre = _owner_partial_pre(scatter)
    if scatter:
        gold = [make_step("op0", pre, pdict(), "none"), make_step("op1", "none", None, "none"), make_step("op2", "none", pdict(), "none"), make_step("op3", "none", pdict(), "none")]
        alts = {(0, "pre"): _OP_PRE_ALTS, (0, "w"): [pdict(tp="S1"), pdict(tp="S0")], (2, "w"): [pdict(tp="S1"), pdict(tp="S0")], (3, "w"): [pdict(tp="S1")]}
    else:
        gold = [make_step("op0", pre, pdict(tp="S1"), "none"), make_step("op1", "none", None, "none"), make_step("op2", "none", pdict(tp="S0"), _row_post(want_s1)),
                make_step("op3", "none", pdict(), "none")]
        alts = {(0, "pre"): _OP_PRE_ALTS, (0, "w"): [pdict(), pdict(tp="S0")], (2, "w"): [pdict(), pdict(tp="S1")], (2, "post"): _row_post_alts(want_s1), (3, "w"): [pdict(tp="S0")]}
    return Draft(spec, gold, alts, core=((0, "pre"),))


BUILDERS = {
    "train_r4_4d_expert_down_mix": _gen_4d_expert_down_mix,
    "train_r4_4d_expert_down_colpar": _gen_4d_expert_down_colpar,
    "train_r4_4d_mm_norm_down": _gen_4d_mm_norm_down,
    "train_r4_qkv_contig_a2a_restore": _gen_qkv_contig_a2a_restore,
    "train_r4_gelu_contig_gather": _gen_gelu_contig_gather,
    "train_r4_gelu_contig_roundtrip": _gen_gelu_contig_roundtrip,
    "train_r4_mm_gelu_rowpar_softmax": _gen_mm_gelu_rowpar_softmax,
    "train_r4_mm_chain_rs_replicated_tail": _gen_mm_chain_rs_replicated_tail,
    "train_r4_moe_rowpar_gelu_softmax": _gen_moe_rowpar_gelu_softmax,
    "train_r4_sp_mlp_gather_scatter": _gen_sp_mlp_gather_scatter,
    "train_r4_op_norm_gelu_chain": _gen_op_norm_gelu_chain,
    "train_r4_op_gelu_expert_tail": _gen_op_gelu_expert_tail,
    "train_r4_op_mm_gelu_tail": _gen_op_mm_gelu_tail,
}
R4_FAMILIES = tuple(BUILDERS)
SFT_ROWS_PER_FAMILY = {f: n for f, n in zip(R4_FAMILIES, (85, 85, 85, 85, 85, 85, 95, 95, 95, 95, 83, 83, 84))}  # 1,140 new rows; the 300 r3 rows join them
GRPO_PROMPTS = 360


def generate_r4_tasks(counts: dict[str, int], seed: int, id_offset: int, exclude_specs: set[str]) -> list[dict[str, Any]]:
    """Per family `counts[family]` tasks; a spec (hence its gold plan) never repeats within the split or against `exclude_specs`."""
    tasks: list[dict[str, Any]] = []
    seen = set(exclude_specs)
    idx = id_offset
    for fam, want in counts.items():
        rng = random.Random(f"{seed}:{fam}")
        made = 0
        while made < want:
            idx += 1
            try:
                task = _finish(f"{fam}_{idx:05d}", fam, BUILDERS[fam](rng, idx), rng)
            except Retry:
                continue
            except AssertionError as exc:
                if "skipped_oversize" not in str(exc):
                    raise
                continue  # dims whose micro-scale stays too big for the numerical simulator: a different draw, not a different rule
            if task["spec_fingerprint"] in seen:
                continue
            seen.add(task["spec_fingerprint"])
            tasks.append(task)
            made += 1
    return tasks
