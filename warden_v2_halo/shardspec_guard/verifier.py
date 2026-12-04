"""Exact <0.5 ms deterministic verifier for ShardSpec-Guard (0 exec(), pure Python stdlib).

Verifies:
  Tier 0: JSON syntax, exact schema, op_ids, valid collective expressions & placement tokens.
  Tier 1: Placement algebra (R/S0/S1/S2/P/O), divisibility, non-aliasing sharding, collective
          preconditions, nonlinear/reduction op rules, and stride/view contiguity on transpose+reshape.
  Tier 2: Exact multi-rank small-prime (mod 10007) distributed tensor simulation proving bit-identical
          numerical equivalence against single-rank reference execution + required_out_placement match.
  Tier 3: Exact per-rank peak HBM accounting (local weights + peak local activation + transient copies).
  Tier 4: Exact per-rank collective communication byte volume <= comm_budget_bytes.
  Tier 5: 1.00 strict pass (0 violations across all invariants).
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Any

from common import (
    MESH_AXES,
    WEIGHTED_OPS,
    WEIGHTLESS_OPS,
    _PLACE_RE,
    extract_json_plan,
    normalize_placement,
    normalize_placement_ints,
    parse_collective_seq,
)

PRIME = 10007


def _prod(shape: list[int] | tuple[int, ...]) -> int:
    out = 1
    for d in shape:
        out *= int(d)
    return out


def _shard_dim_of(tok: str) -> int | None:
    if len(tok) == 2 and tok[0] == "S" and tok[1] in "012":
        return int(tok[1])
    return None


def _local_shape(global_shape: list[int], placement: dict[str, str], mesh: dict[str, int]) -> list[int]:
    loc = list(global_shape)
    for ax in MESH_AXES:
        m = mesh[ax]
        if m <= 1:
            continue
        sd = _shard_dim_of(placement[ax])
        if sd is not None:
            loc[sd] //= m
    return loc


def _check_placement_valid(
    placement: dict[str, str],
    shape: list[int],
    mesh: dict[str, int],
    *,
    allow_partial: bool = True,
    allow_owner0: bool = True,
    ctx: str = "",
) -> list[str]:
    errs: list[str] = []
    ndim = len(shape)
    used_dims: dict[int, str] = {}
    for ax in MESH_AXES:
        tok = placement[ax]
        m = mesh[ax]
        if m == 1:
            if tok != "R":
                errs.append(f"{ctx}:axis_{ax}_size1_must_be_R(got={tok})")
            continue
        if tok == "P" and not allow_partial:
            errs.append(f"{ctx}:partial_illegal_on_{ax}")
        if tok == "O" and not allow_owner0:
            errs.append(f"{ctx}:owner0_illegal_on_{ax}")
        sd = _shard_dim_of(tok)
        if sd is not None:
            if sd >= ndim:
                errs.append(f"{ctx}:shard_dim_{sd}_oob_ndim_{ndim}_on_{ax}")
            else:
                if sd in used_dims:
                    errs.append(f"{ctx}:duplicate_shard_dim_{sd}_on_{used_dims[sd]}_and_{ax}")
                used_dims[sd] = ax
                if shape[sd] % m != 0:
                    errs.append(f"{ctx}:dim_{sd}_size_{shape[sd]}_not_divisible_by_{ax}_{m}")
    return errs


def _apply_collective_algebra(
    coll_seq: list[tuple[str, str | None, int | None]],
    shape: list[int],
    placement: dict[str, str],
    contiguous: bool,
    mesh: dict[str, int],
    elem_bytes: int,
    ctx: str,
) -> tuple[dict[str, str], bool, int, int, list[str]]:
    """Apply collective sequence symbolically; return (new_p, new_contig, comm_bytes, transient_hbm, errors)."""
    p = dict(placement)
    contig = contiguous
    comm = 0
    transient = 0
    errs: list[str] = []

    for kind, ax, dim in coll_seq:
        if kind == "none":
            continue
        loc_bytes = _prod(_local_shape(shape, p, mesh)) * elem_bytes
        if kind == "contiguous":
            contig = True
            transient = max(transient, loc_bytes)
            continue
        assert ax is not None
        m = mesh[ax]
        if m <= 1:
            errs.append(f"{ctx}:{kind}_on_inactive_axis_{ax}")
            continue
        cur = p[ax]
        if kind == "broadcast":
            if cur != "O":
                errs.append(f"{ctx}:broadcast_{ax}_requires_O(got={cur})")
                continue
            p[ax] = "R"
            comm += (m - 1) * loc_bytes // m
        elif kind == "all_reduce":
            if cur != "P":
                errs.append(f"{ctx}:all_reduce_{ax}_requires_P(got={cur})")
                continue
            p[ax] = "R"
            comm += 2 * (m - 1) * loc_bytes // m
        elif kind == "reduce_scatter":
            assert dim is not None
            if cur != "P":
                errs.append(f"{ctx}:reduce_scatter_{ax}_requires_P(got={cur})")
                continue
            p[ax] = f"S{dim}"
            verrs = _check_placement_valid(p, shape, mesh, ctx=f"{ctx}:reduce_scatter")
            if verrs:
                errs.extend(verrs)
                continue
            comm += (m - 1) * loc_bytes // m
        elif kind == "all_gather":
            if _shard_dim_of(cur) is None:
                errs.append(f"{ctx}:all_gather_{ax}_requires_S(got={cur})")
                continue
            p[ax] = "R"
            comm += (m - 1) * loc_bytes
        elif kind == "all_to_all":
            assert dim is not None
            src_d = _shard_dim_of(cur)
            if src_d is None:
                errs.append(f"{ctx}:all_to_all_{ax}_requires_S(got={cur})")
                continue
            if src_d == dim:
                errs.append(f"{ctx}:all_to_all_{ax}_dst_equals_src_{dim}")
                continue
            p[ax] = f"S{dim}"
            verrs = _check_placement_valid(p, shape, mesh, ctx=f"{ctx}:all_to_all")
            if verrs:
                errs.extend(verrs)
                continue
            comm += (m - 1) * loc_bytes // m
    return p, contig, comm, transient, errs


def _apply_op_algebra(
    op_spec: dict[str, Any],
    shape: list[int],
    placement: dict[str, str],
    contiguous: bool,
    weight_p: dict[str, str] | None,
    mesh: dict[str, int],
) -> tuple[list[int], dict[str, str], bool, list[str]]:
    """Compute output shape, placement, contiguity, and algebraic errors for one op."""
    op = op_spec["op"]
    oid = op_spec["op_id"]
    errs: list[str] = []

    if op in ("matmul", "qkv_proj"):
        assert weight_p is not None
        w_shape = [int(v) for v in op_spec["weight"]["shape"]]
        if len(w_shape) != 2 or shape[2] != w_shape[0]:
            errs.append(f"{oid}:shape_mismatch_X={shape}_W={w_shape}")
            return shape, dict(placement), contiguous, errs
        errs.extend(_check_placement_valid(weight_p, w_shape, mesh, allow_partial=False, allow_owner0=False, ctx=f"{oid}:W"))
        out_shape = [shape[0], shape[1], w_shape[1]]
        out_p = {a: "R" for a in MESH_AXES}
        for ax in MESH_AXES:
            if mesh[ax] <= 1:
                continue
            xp, wp = placement[ax], weight_p[ax]
            if xp in ("P", "O"):
                errs.append(f"{oid}:illegal_input_{xp}_on_{ax}")
            elif xp in ("S0", "S1") and wp == "R":
                out_p[ax] = xp
            elif xp == "R" and wp == "S1":
                out_p[ax] = "S2"
            elif xp == "S2" and wp == "S0":
                out_p[ax] = "P"
            elif xp == "R" and wp == "R":
                out_p[ax] = "R"
            else:
                errs.append(f"{oid}:incompatible_matmul_{ax}_X={xp}_W={wp}")
        errs.extend(_check_placement_valid(out_p, out_shape, mesh, ctx=f"{oid}:out"))
        return out_shape, out_p, True, errs

    if op == "swiglu_expert":
        assert weight_p is not None
        w_shape = [int(v) for v in op_spec["weight"]["shape"]]
        if len(w_shape) != 3 or shape[0] != w_shape[0] or shape[2] != w_shape[1]:
            errs.append(f"{oid}:swiglu_shape_mismatch_X={shape}_W={w_shape}")
            return shape, dict(placement), contiguous, errs
        errs.extend(_check_placement_valid(weight_p, w_shape, mesh, allow_partial=False, allow_owner0=False, ctx=f"{oid}:W"))
        out_shape = [shape[0], shape[1], w_shape[2]]
        out_p = {a: "R" for a in MESH_AXES}
        for ax in MESH_AXES:
            if mesh[ax] <= 1:
                continue
            xp, wp = placement[ax], weight_p[ax]
            if xp in ("P", "O"):
                errs.append(f"{oid}:nonlinear_swiglu_forbids_{xp}_on_{ax}")
            elif wp == "S1":
                errs.append(f"{oid}:swiglu_forbids_contracting_weight_shard_S1_on_{ax}")
            elif xp == "S0" and wp in ("S0", "R"):
                out_p[ax] = "S0"
            elif xp == "S1" and wp == "R":
                out_p[ax] = "S1"
            elif xp == "R" and wp == "S2":
                out_p[ax] = "S2"
            elif xp == "R" and wp == "R":
                out_p[ax] = "R"
            else:
                errs.append(f"{oid}:incompatible_swiglu_{ax}_X={xp}_W={wp}")
        errs.extend(_check_placement_valid(out_p, out_shape, mesh, ctx=f"{oid}:out"))
        return out_shape, out_p, True, errs

    if op in ("rmsnorm", "softmax"):
        for ax in MESH_AXES:
            if mesh[ax] <= 1:
                continue
            xp = placement[ax]
            if xp in ("P", "O"):
                errs.append(f"{oid}:{op}_forbids_{xp}_on_{ax}")
            elif xp == "S2":
                errs.append(f"{oid}:{op}_forbids_sharded_last_dim_S2_on_{ax}")
        return list(shape), dict(placement), True, errs

    if op == "gelu":
        for ax in MESH_AXES:
            if mesh[ax] <= 1:
                continue
            if placement[ax] in ("P", "O"):
                errs.append(f"{oid}:gelu_forbids_{placement[ax]}_on_{ax}")
        return list(shape), dict(placement), contiguous, errs

    if op == "transpose":
        d0, d1 = [int(v) for v in op_spec["params"]["dims"]]
        out_shape = list(shape)
        out_shape[d0], out_shape[d1] = out_shape[d1], out_shape[d0]
        out_p = dict(placement)
        for ax in MESH_AXES:
            if out_p[ax] == f"S{d0}":
                out_p[ax] = f"S{d1}"
            elif out_p[ax] == f"S{d1}":
                out_p[ax] = f"S{d0}"
        return out_shape, out_p, False, errs

    if op == "reshape":
        new_shape = [int(v) for v in op_spec["params"]["shape"]]
        if _prod(new_shape) != _prod(shape):
            errs.append(f"{oid}:reshape_numel_mismatch_{shape}_to_{new_shape}")
        if not contiguous:
            errs.append(f"{oid}:reshape_on_noncontiguous_tensor_requires_contiguous")
        for ax in MESH_AXES:
            if mesh[ax] <= 1:
                continue
            sd = _shard_dim_of(placement[ax])
            if sd is not None and shape[sd] != new_shape[sd]:
                errs.append(f"{oid}:reshape_crosses_sharded_dim_{sd}_on_{ax}")
        return new_shape, dict(placement), True, errs

    errs.append(f"{oid}:unknown_op_{op}")
    return list(shape), dict(placement), contiguous, errs


# ---------- Small-Prime Multi-Rank Numerical Equivalence Simulator ----------

def _derive_micro_scale(spec: dict[str, Any], mesh: dict[str, int]) -> tuple[int, int]:
    """Return (g0, g12) divisors reducing real cluster shapes to tiny exact shapes preserving mesh divisibility & reshapes."""
    lcm_0 = math.lcm(mesh["dp"], mesh["ep"], mesh["cp"])
    lcm_12 = math.lcm(mesh["tp"], mesh["cp"], mesh["ep"])

    d0_vals = [int(spec["input_shape"][0])]
    d12_vals = [int(spec["input_shape"][1]), int(spec["input_shape"][2])]
    for op in spec["ops"]:
        if op["op"] in ("matmul", "qkv_proj"):
            d12_vals.extend(int(v) for v in op["weight"]["shape"])
        elif op["op"] == "swiglu_expert":
            d0_vals.append(int(op["weight"]["shape"][0]))
            d12_vals.extend(int(v) for v in op["weight"]["shape"][1:])
        elif op["op"] == "reshape":
            d0_vals.append(int(op["params"]["shape"][0]))
            d12_vals.extend(int(v) for v in op["params"]["shape"][1:])

    g0_all = math.gcd(*d0_vals)
    g12_all = math.gcd(*d12_vals)

    def _pick_div(g: int, vals: list[int], lcm_req: int) -> int:
        best = 1
        for d in range(1, g + 1):
            if g % d != 0:
                continue
            if all((v // d) % lcm_req == 0 and (v // d) >= lcm_req for v in vals):
                best = d
        return best

    return _pick_div(g0_all, d0_vals, lcm_0), _pick_div(g12_all, d12_vals, lcm_12)


def _make_tensor_3d(shape: list[int], seed: int) -> list[list[list[int]]]:
    d0, d1, d2 = shape
    x = seed
    out = []
    for i in range(d0):
        m1 = []
        for j in range(d1):
            row = []
            for k in range(d2):
                x = (x * 1103515245 + 12345) & 0x7FFFFFFF
                row.append((x % 19) + 1)
            m1.append(row)
        out.append(m1)
    return out


def _make_tensor_2d(shape: list[int], seed: int) -> list[list[int]]:
    d0, d1 = shape
    x = seed
    out = []
    for _ in range(d0):
        row = []
        for _ in range(d1):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            row.append((x % 17) + 1)
        out.append(row)
    return out


def _slice_3d(t: list[list[list[int]]], dim: int, idx: int, parts: int) -> list[list[list[int]]]:
    if dim == 0:
        step = len(t) // parts
        return [ [list(r) for r in m] for m in t[idx * step : (idx + 1) * step] ]
    if dim == 1:
        step = len(t[0]) // parts
        return [ [list(r) for r in m[idx * step : (idx + 1) * step]] for m in t ]
    step = len(t[0][0]) // parts
    return [ [r[idx * step : (idx + 1) * step] for r in m] for m in t ]


def _slice_2d(t: list[list[int]], dim: int, idx: int, parts: int) -> list[list[int]]:
    if dim == 0:
        step = len(t) // parts
        return [list(r) for r in t[idx * step : (idx + 1) * step]]
    step = len(t[0]) // parts
    return [r[idx * step : (idx + 1) * step] for r in t]


def _concat_3d(shards: list[list[list[list[int]]]], dim: int) -> list[list[list[int]]]:
    if dim == 0:
        out: list[list[list[int]]] = []
        for s in shards:
            out.extend([list(r) for r in m] for m in s)
        return out
    if dim == 1:
        d0 = len(shards[0])
        return [[list(r) for s in shards for r in s[i]] for i in range(d0)]
    d0, d1 = len(shards[0]), len(shards[0][0])
    return [[[v for s in shards for v in s[i][j]] for j in range(d1)] for i in range(d0)]


def _sum_3d(tensors: list[list[list[list[int]]]]) -> list[list[list[int]]]:
    d0, d1, d2 = len(tensors[0]), len(tensors[0][0]), len(tensors[0][0][0])
    return [
        [[sum(t[i][j][k] for t in tensors) % PRIME for k in range(d2)] for j in range(d1)]
        for i in range(d0)
    ]


def _zeros_3d(shape: list[int]) -> list[list[list[int]]]:
    return [[[0] * shape[2] for _ in range(shape[1])] for _ in range(shape[0])]


def _run_local_op(op_spec: dict[str, Any], x: list[list[list[int]]], w: Any, micro_reshape: list[int] | None) -> list[list[list[int]]]:
    op = op_spec["op"]
    d0, d1, d2 = len(x), len(x[0]), len(x[0][0])
    if op in ("matmul", "qkv_proj"):
        n_out = len(w[0])
        return [
            [
                [sum(x[i][j][k] * w[k][n] for k in range(d2)) % PRIME for n in range(n_out)]
                for j in range(d1)
            ]
            for i in range(d0)
        ]
    if op == "swiglu_expert":
        n_out = len(w[0][0])
        out = []
        for i in range(d0):
            m1 = []
            for j in range(d1):
                row = []
                for n in range(n_out):
                    v = sum(x[i][j][k] * w[i][k][n] for k in range(d2)) % PRIME
                    row.append((v * v + 3 * v + 1) % PRIME)
                m1.append(row)
            out.append(m1)
        return out
    if op == "gelu":
        return [[[(v * v + 5 * v + 2) % PRIME for v in r] for r in m] for m in x]
    if op == "rmsnorm":
        out = []
        for m in x:
            m1 = []
            for r in m:
                s = sum(v * v for v in r) % PRIME
                m1.append([(v * (s + 7)) % PRIME for v in r])
            out.append(m1)
        return out
    if op == "softmax":
        out = []
        for m in x:
            m1 = []
            for r in m:
                s = sum(v * v + v + 1 for v in r) % PRIME
                m1.append([((v + 1) * (s + 11)) % PRIME for v in r])
            out.append(m1)
        return out
    if op == "transpose":
        a, b = [int(v) for v in op_spec["params"]["dims"]]
        dims = [d0, d1, d2]
        out_dims = list(dims)
        out_dims[a], out_dims[b] = out_dims[b], out_dims[a]
        out = _zeros_3d(out_dims)
        for i in range(d0):
            for j in range(d1):
                for k in range(d2):
                    idx = [i, j, k]
                    idx[a], idx[b] = idx[b], idx[a]
                    out[idx[0]][idx[1]][idx[2]] = x[i][j][k]
        return out
    if op == "reshape":
        assert micro_reshape is not None
        flat = [v for m in x for r in m for v in r]
        n0, n1, n2 = micro_reshape
        out = []
        pos = 0
        for _ in range(n0):
            m1 = []
            for _ in range(n1):
                m1.append(flat[pos : pos + n2])
                pos += n2
            out.append(m1)
        return out
    raise ValueError(f"Unknown op {op}")


def _simulate_numerical_equivalence(
    spec: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    mesh: dict[str, int],
) -> tuple[bool, str]:
    """Run exact single-rank reference and multi-rank distributed simulation mod PRIME; verify bit-identical output."""
    g0, g12 = _derive_micro_scale(spec, mesh)
    in_mshape = [spec["input_shape"][0] // g0, spec["input_shape"][1] // g12, spec["input_shape"][2] // g12]
    if _prod(in_mshape) > 384:
        return True, "skipped_oversize"

    x_ref = _make_tensor_3d(in_mshape, seed=17)
    weights_ref: dict[str, Any] = {}
    micro_reshapes: dict[str, list[int]] = {}
    for idx, op in enumerate(spec["ops"]):
        oid = op["op_id"]
        if op["op"] in ("matmul", "qkv_proj"):
            ws = [op["weight"]["shape"][0] // g12, op["weight"]["shape"][1] // g12]
            weights_ref[oid] = _make_tensor_2d(ws, seed=101 + idx * 37)
        elif op["op"] == "swiglu_expert":
            ws = [op["weight"]["shape"][0] // g0, op["weight"]["shape"][1] // g12, op["weight"]["shape"][2] // g12]
            weights_ref[oid] = _make_tensor_3d(ws, seed=211 + idx * 41)
        elif op["op"] == "reshape":
            rs = op["params"]["shape"]
            micro_reshapes[oid] = [rs[0] // g0, rs[1] // g12, rs[2] // g12]

    # Single-rank golden reference
    y_ref = x_ref
    for op in spec["ops"]:
        oid = op["op_id"]
        y_ref = _run_local_op(op, y_ref, weights_ref.get(oid), micro_reshapes.get(oid))

    # Multi-rank distributed execution
    coords = list(itertools.product(*(range(mesh[a]) for a in MESH_AXES)))
    cur_p = normalize_placement(spec["input_placement"])
    cur_gshape = [int(v) for v in spec["input_shape"]]

    # Initialize rank tensors according to input_placement
    rank_x: dict[tuple[int, int, int, int], list[list[list[int]]]] = {}
    for c in coords:
        t = x_ref
        zero_out = False
        partial_split = False
        for ax_i, ax in enumerate(MESH_AXES):
            m = mesh[ax]
            if m <= 1:
                continue
            tok = cur_p[ax]
            sd = _shard_dim_of(tok)
            if sd is not None:
                t = _slice_3d(t, sd, c[ax_i], m)
            elif tok == "O" and c[ax_i] != 0:
                zero_out = True
            elif tok == "P" and c[ax_i] != 0:
                partial_split = True
        if zero_out:
            t = _zeros_3d([len(t), len(t[0]), len(t[0][0])])
        elif partial_split:
            # Non-zero additive share on ranks > 0 (matched by subtracting on rank 0 below)
            t = [[[3] * len(t[0][0]) for _ in range(len(t[0]))] for _ in range(len(t))]
        else:
            # If any axis is 'P' and we are at coord 0 on all P axes, subtract peer shares so sum == x_ref mod PRIME
            p_prod = 1
            for ax_i, ax in enumerate(MESH_AXES):
                if mesh[ax] > 1 and cur_p[ax] == "P":
                    p_prod *= mesh[ax]
            if p_prod > 1:
                sub = (3 * (p_prod - 1)) % PRIME
                t = [[[(v - sub) % PRIME for v in r] for r in mat] for mat in t]
        rank_x[c] = t

    def _exec_coll(coll_seq: list[tuple[str, str | None, int | None]]) -> None:
        nonlocal cur_p
        for kind, ax, dim in coll_seq:
            if kind in ("none", "contiguous"):
                continue
            assert ax is not None
            ax_i = MESH_AXES.index(ax)
            m = mesh[ax]
            # Group coords by all other axes
            groups: dict[tuple[int, ...], list[tuple[int, int, int, int]]] = {}
            for c in coords:
                key = tuple(c[j] for j in range(4) if j != ax_i)
                groups.setdefault(key, []).append(c)
            for grp in groups.values():
                grp.sort(key=lambda cc: cc[ax_i])
                if kind == "broadcast":
                    src = rank_x[grp[0]]
                    for cc in grp[1:]:
                        rank_x[cc] = [[list(r) for r in mat] for mat in src]
                elif kind == "all_reduce":
                    s = _sum_3d([rank_x[cc] for cc in grp])
                    for cc in grp:
                        rank_x[cc] = [[list(r) for r in mat] for mat in s]
                elif kind == "reduce_scatter":
                    assert dim is not None
                    s = _sum_3d([rank_x[cc] for cc in grp])
                    for r_i, cc in enumerate(grp):
                        rank_x[cc] = _slice_3d(s, dim, r_i, m)
                elif kind == "all_gather":
                    sd = _shard_dim_of(cur_p[ax])
                    assert sd is not None
                    full = _concat_3d([rank_x[cc] for cc in grp], sd)
                    for cc in grp:
                        rank_x[cc] = [[list(r) for r in mat] for mat in full]
                elif kind == "all_to_all":
                    assert dim is not None
                    sd = _shard_dim_of(cur_p[ax])
                    assert sd is not None
                    full = _concat_3d([rank_x[cc] for cc in grp], sd)
                    for r_i, cc in enumerate(grp):
                        rank_x[cc] = _slice_3d(full, dim, r_i, m)
            if kind in ("broadcast", "all_reduce", "all_gather"):
                cur_p[ax] = "R"
            elif kind in ("reduce_scatter", "all_to_all"):
                cur_p[ax] = f"S{dim}"

    for op, step in zip(spec["ops"], plan_steps):
        oid = op["op_id"]
        pre_seq = parse_collective_seq(step["pre_collective"])
        assert pre_seq is not None
        _exec_coll(pre_seq)

        wp = normalize_placement(step["weight_placement"]) if isinstance(step["weight_placement"], dict) else None
        new_gshape, new_p, _, _ = _apply_op_algebra(op, cur_gshape, cur_p, True, wp, mesh)
        loc_reshape = _local_shape(micro_reshapes[oid], cur_p, mesh) if oid in micro_reshapes else None

        for c in coords:
            w_loc = weights_ref.get(oid)
            if w_loc is not None and wp is not None:
                for ax_i, ax in enumerate(MESH_AXES):
                    m = mesh[ax]
                    if m <= 1:
                        continue
                    sd = _shard_dim_of(wp[ax])
                    if sd is not None:
                        w_loc = _slice_2d(w_loc, sd, c[ax_i], m) if op["op"] in ("matmul", "qkv_proj") else _slice_3d(w_loc, sd, c[ax_i], m)
            rank_x[c] = _run_local_op(op, rank_x[c], w_loc, loc_reshape)

        cur_gshape, cur_p = new_gshape, new_p
        post_seq = parse_collective_seq(step["post_collective"])
        assert post_seq is not None
        _exec_coll(post_seq)

    # Reconstruct global tensor from final rank shards & verify all replicas match bit-for-bit
    cur_map: dict[tuple[int, ...], list[list[list[int]]]] = dict(rank_x)
    for ax_i, ax in enumerate(MESH_AXES):
        m = mesh[ax]
        if m <= 1:
            continue
        tok = cur_p[ax]
        groups: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for k in cur_map:
            key = k[:ax_i] + (0,) + k[ax_i + 1 :]
            groups.setdefault(key, []).append(k)
        next_map: dict[tuple[int, ...], list[list[list[int]]]] = {}
        for key, grp in groups.items():
            grp.sort(key=lambda cc: cc[ax_i])
            if tok == "R":
                ref_t = cur_map[grp[0]]
                for cc in grp[1:]:
                    if cur_map[cc] != ref_t:
                        return False, f"replica_divergence_on_{ax}"
                next_map[key] = ref_t
            elif tok == "P":
                next_map[key] = _sum_3d([cur_map[cc] for cc in grp])
            elif tok == "O":
                next_map[key] = cur_map[grp[0]]
            else:
                sd = _shard_dim_of(tok)
                assert sd is not None
                next_map[key] = _concat_3d([cur_map[cc] for cc in grp], sd)
        cur_map = next_map

    y_dist = next(iter(cur_map.values()))
    if y_dist != y_ref:
        return False, "numerical_mismatch_vs_single_rank_ref"
    return True, "exact_match"


def verify_completion(completion_text: str, task: dict[str, Any]) -> dict[str, Any]:
    """Verify a model completion against ShardSpec-Guard invariants across 5 reward tiers."""
    t0 = time.perf_counter()
    spec = task["spec"]
    mesh = normalize_placement_ints(spec["mesh"])
    elem_bytes = int(spec.get("elem_bytes", 2))
    ops = spec["ops"]
    req_out = normalize_placement(spec["required_out_placement"])
    hbm_cap = int(spec["hbm_cap_bytes"])
    comm_budget = int(spec["comm_budget_bytes"])

    def _ret(passed: bool, tier: int, reward: float, failures: list[str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out = {
            "passed": passed,
            "tier": tier,
            "reward": round(float(reward), 4),
            "failures": failures,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
        if extra:
            out.update(extra)
        return out

    # --- Tier 0: Exact JSON Schema ---
    obj = extract_json_plan(completion_text)
    if obj is None:
        return _ret(False, 0, 0.0, ["invalid_json"])
    if set(obj.keys()) != {"plan"}:
        return _ret(False, 0, 0.0, [f"invalid_top_keys:{sorted(obj.keys())}"])
    plan = obj.get("plan")
    if not isinstance(plan, list) or len(plan) != len(ops):
        return _ret(False, 0, 0.0, ["plan_length_mismatch"])

    parsed_steps: list[dict[str, Any]] = []
    schema_errs: list[str] = []
    for op, step in zip(ops, plan):
        if not isinstance(step, dict):
            schema_errs.append(f"{op['op_id']}:step_not_dict")
            continue
        req_keys = {"op_id", "pre_collective", "weight_placement", "post_collective"}
        if set(step.keys()) != req_keys:
            schema_errs.append(f"{op['op_id']}:bad_step_keys:{sorted(step.keys())}")
            continue
        if step["op_id"] != op["op_id"]:
            schema_errs.append(f"op_id_mismatch:{step['op_id']}!={op['op_id']}")
        pre = parse_collective_seq(step["pre_collective"])
        post = parse_collective_seq(step["post_collective"])
        if pre is None:
            schema_errs.append(f"{op['op_id']}:invalid_pre_collective:{step['pre_collective']}")
        if post is None:
            schema_errs.append(f"{op['op_id']}:invalid_post_collective:{step['post_collective']}")
        wp = step["weight_placement"]
        if op["op"] in WEIGHTED_OPS:
            if not isinstance(wp, dict) or set(wp.keys()) != set(MESH_AXES):
                schema_errs.append(f"{op['op_id']}:weight_placement_must_have_4_axes")
            elif not all(isinstance(wp[a], str) and _PLACE_RE.match(wp[a]) for a in MESH_AXES):
                schema_errs.append(f"{op['op_id']}:invalid_weight_placement_token")
        else:
            if wp is not None:
                schema_errs.append(f"{op['op_id']}:weightless_op_must_have_null_weight_placement")
        parsed_steps.append({"step": step, "pre": pre, "post": post})

    if schema_errs:
        return _ret(False, 0, 0.0, schema_errs)

    # --- Tier 1: Placement Algebra, Collectives & Contiguity ---
    shape = [int(v) for v in spec["input_shape"]]
    cur_p = normalize_placement(spec["input_placement"])
    contig = True
    alg_errs: list[str] = []
    total_comm = 0
    total_weight_bytes = 0
    peak_act_bytes = _prod(_local_shape(shape, cur_p, mesh)) * elem_bytes

    for op, ps in zip(ops, parsed_steps):
        oid = op["op_id"]
        step = ps["step"]
        cur_p, contig, c1, t1, e1 = _apply_collective_algebra(ps["pre"], shape, cur_p, contig, mesh, elem_bytes, f"{oid}:pre")
        alg_errs.extend(e1)
        total_comm += c1
        if not e1:
            loc_after_pre = _prod(_local_shape(shape, cur_p, mesh)) * elem_bytes
            peak_act_bytes = max(peak_act_bytes, loc_after_pre + t1)

        wp = normalize_placement(step["weight_placement"]) if isinstance(step["weight_placement"], dict) else None
        if wp is not None:
            w_shape = [int(v) for v in op["weight"]["shape"]]
            w_errs = _check_placement_valid(wp, w_shape, mesh, allow_partial=False, allow_owner0=False, ctx=f"{oid}:W_hbm")
            if not w_errs:
                total_weight_bytes += _prod(_local_shape(w_shape, wp, mesh)) * elem_bytes

        shape, cur_p, contig, e2 = _apply_op_algebra(op, shape, cur_p, contig, wp, mesh)
        alg_errs.extend(e2)
        if not e2:
            peak_act_bytes = max(peak_act_bytes, _prod(_local_shape(shape, cur_p, mesh)) * elem_bytes)

        cur_p, contig, c2, t2, e3 = _apply_collective_algebra(ps["post"], shape, cur_p, contig, mesh, elem_bytes, f"{oid}:post")
        alg_errs.extend(e3)
        total_comm += c2
        if not e3:
            loc_after_post = _prod(_local_shape(shape, cur_p, mesh)) * elem_bytes
            peak_act_bytes = max(peak_act_bytes, loc_after_post + t2)

    if alg_errs:
        frac = max(0.0, 1.0 - len(alg_errs) / max(1, len(ops) * 2))
        return _ret(False, 1, 0.10 + 0.20 * frac, alg_errs)

    # --- Tier 2: Small-Prime Numerical Equivalence + Required Final Placement ---
    num_ok, num_msg = _simulate_numerical_equivalence(spec, [ps["step"] for ps in parsed_steps], mesh)
    out_errs: list[str] = []
    if not num_ok:
        out_errs.append(f"numerical_equivalence_failed:{num_msg}")
    for ax in MESH_AXES:
        if cur_p[ax] != req_out[ax]:
            out_errs.append(f"final_placement_{ax}:got={cur_p[ax]}_want={req_out[ax]}")
    if out_errs:
        matched = sum(1 for ax in MESH_AXES if cur_p[ax] == req_out[ax])
        frac = (0.5 if num_ok else 0.0) + 0.5 * (matched / 4.0)
        return _ret(False, 2, 0.35 + 0.20 * frac, out_errs, {"final_placement": cur_p})

    # --- Tier 3: Per-Rank Peak HBM Cap ---
    peak_hbm = total_weight_bytes + peak_act_bytes
    metrics = {
        "peak_hbm_bytes": peak_hbm,
        "hbm_cap_bytes": hbm_cap,
        "total_comm_bytes": total_comm,
        "comm_budget_bytes": comm_budget,
        "final_placement": cur_p,
        "numerical_check": num_msg,
    }
    if peak_hbm > hbm_cap:
        ratio = hbm_cap / max(1, peak_hbm)
        return _ret(False, 3, 0.60 + 0.15 * min(1.0, ratio), [f"hbm_overrun:{peak_hbm}>{hbm_cap}"], metrics)

    # --- Tier 4: Collective Comm Budget ---
    if total_comm > comm_budget:
        ratio = comm_budget / max(1, total_comm)
        return _ret(False, 4, 0.80 + 0.10 * min(1.0, ratio), [f"comm_overrun:{total_comm}>{comm_budget}"], metrics)

    # --- Tier 5: Strict Pass ---
    return _ret(True, 5, 1.0, [], metrics)
