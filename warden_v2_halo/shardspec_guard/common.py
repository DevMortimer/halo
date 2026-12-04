"""Shared schema, collective algebra helpers, prompt formatting, and JSON extraction for ShardSpec-Guard."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

MESH_AXES = ("dp", "tp", "cp", "ep")
WEIGHTED_OPS = frozenset({"matmul", "qkv_proj", "swiglu_expert"})
WEIGHTLESS_OPS = frozenset({"rmsnorm", "softmax", "gelu", "transpose", "reshape"})
ALL_OPS = WEIGHTED_OPS | WEIGHTLESS_OPS

SHARDSPEC_SYSTEM_PROMPT = (
    "You are ShardSpec-Guard, an exact distributed tensor sharding and collective plan repair engine.\n"
    "Given a 4D device mesh {dp, tp, cp, ep}, initial tensor shape/placement, a sequence of tensor ops, "
    "per-rank HBM cap (hbm_cap_bytes), collective comm budget (comm_budget_bytes), required output placement, "
    "and a broken initial plan, output a valid repaired JSON plan.\n"
    "Exact verification rules:\n"
    "1. Placements per mesh axis (dp, tp, cp, ep) are: 'R' (Replicate), 'S0'/'S1'/'S2' (Shard along tensor dim d), "
    "'P' (Partial sum), or 'O' (Owner0: only rank 0 holds the tensor). Axes with mesh size 1 must stay 'R'. "
    "No two axes with size > 1 may shard the same tensor dim, and shape[d] must be divisible by mesh[axis].\n"
    "2. Collectives (string for pre_collective and post_collective, or up to 2 semicolon-separated collectives "
    "applied left-to-right, e.g. 'broadcast(dp);all_to_all(ep,0)'):\n"
    "   - 'none': no-op (0 comm bytes).\n"
    "   - 'contiguous': materializes a non-contiguous (transposed) tensor before reshape (0 comm bytes, +local_bytes transient HBM).\n"
    "   - 'broadcast(axis)': O -> R; comm = (M-1)*local_bytes // M.\n"
    "   - 'all_reduce(axis)': P -> R; comm = 2*(M-1)*local_bytes // M.\n"
    "   - 'reduce_scatter(axis,dim)': P -> S<dim> (dim unsharded, divisible by M); comm = (M-1)*local_bytes // M (HALF the comm and 1/M HBM of all_reduce).\n"
    "   - 'all_gather(axis)': S<d> -> R; comm = (M-1)*local_bytes.\n"
    "   - 'all_to_all(axis,dst_dim)': S<src> -> S<dst_dim> (dst_dim != src, unsharded, divisible by M); comm = (M-1)*local_bytes // M (cheaper than all_gather).\n"
    "3. Op semantics (all activations are 3D [D0, D1, D2]):\n"
    "   - 'matmul' (2D weight [K, N], X [D0, D1, K] -> [D0, D1, N]) and 'qkv_proj' (2D weight [H, 3H], X [D0, D1, H] -> [D0, D1, 3H]):\n"
    "     Per active axis: (X=S0 or S1, W=R -> same S0/S1); (X=R, W=S1 -> S2 column-parallel); "
    "(X=S2, W=S0 -> P row-parallel); (X=R, W=R -> R). No 'P' or 'O' on X or W. Note: X=S1 with W=S1 is ILLEGAL (must all_gather X first).\n"
    "   - 'swiglu_expert' (3D weight [E, H, D_ff], X [E, T, H] -> [E, T, D_ff]): nonlinear (no 'P' or 'O' on X or W). "
    "Weight dims are 0=E, 1=H (contracting, W=S1 is FORBIDDEN), 2=D_ff (output). "
    "Per active axis: (X=S0, W=S0 -> S0 expert-parallel); (X=S1, W=R -> S1); (X=R, W=S2 -> S2 column-parallel); (X=R, W=R -> R); (X=S0, W=R -> S0).\n"
    "   - 'rmsnorm', 'softmax': nonlinear reduction over last dim 2 -> NO 'P', NO 'O', and dim 2 must NOT be sharded ('S2' illegal).\n"
    "   - 'gelu': nonlinear elementwise -> NO 'P', NO 'O'; preserves placement.\n"
    "   - 'transpose' (dims [d0, d1]): swaps tensor dims d0 and d1 and any S<d0><->S<d1>; sets contiguous=False.\n"
    "   - 'reshape' (shape [N0, N1, N2]): REQUIRES contiguous=True (use pre_collective='contiguous' if after transpose); sharded dim d must keep shape[d]==new_shape[d].\n"
    "4. Budgets & Output: Peak per-rank HBM (sum of all local weights + peak local activation + transient copy) "
    "<= hbm_cap_bytes. Total per-rank collective comm bytes <= comm_budget_bytes. Final placement == required_out_placement.\n"
    "Key repair checklist: (a) If input_placement has 'O' on any axis, op0 pre_collective must include broadcast(axis). "
    "(b) Before swiglu_expert when ep shards dim 1 or 2 of X, use all_to_all(ep,0) to align with expert-sharded weight W(ep=S0). "
    "(c) Before reshape after transpose, set pre_collective='contiguous'. (d) Prefer reduce_scatter/all_to_all over all_reduce/all_gather when budgets are tight.\n"
    "Example valid 2-op plan (column-parallel matmul -> row-parallel matmul -> reduce_scatter to S1):\n"
    '{"plan": [{"op_id": "op0", "pre_collective": "none", "weight_placement": {"dp": "R", "tp": "S1", "cp": "R", "ep": "R"}, "post_collective": "none"}, '
    '{"op_id": "op1", "pre_collective": "none", "weight_placement": {"dp": "R", "tp": "S0", "cp": "R", "ep": "R"}, "post_collective": "reduce_scatter(tp,1)"}]}\n'
    'Output ONLY a single JSON object with exact top-level key "plan" (use weight_placement: null for weightless ops).'
)

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_INKLING_THINK_RE = re.compile(r"<\|content_thinking\|>.*?(?:<\|end_message\|>|$)", re.DOTALL)
_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought.*?(?:<channel\|>|$)", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_COLL_RE = re.compile(
    r"^(none|contiguous|broadcast\(\s*(dp|tp|cp|ep)\s*\)|all_reduce\(\s*(dp|tp|cp|ep)\s*\)|all_gather\(\s*(dp|tp|cp|ep)\s*\)|"
    r"reduce_scatter\(\s*(dp|tp|cp|ep)\s*,\s*([0-2])\s*\)|all_to_all\(\s*(dp|tp|cp|ep)\s*,\s*([0-2])\s*\))$"
)
_PLACE_RE = re.compile(r"^(R|P|O|S[0-2])$")


def strip_thought_blocks(text: str) -> str:
    cleaned = _INKLING_THINK_RE.sub("", text)
    cleaned = _GEMMA_THOUGHT_RE.sub("", cleaned)
    cleaned = _THINK_RE.sub("", cleaned)
    return cleaned.strip()


def extract_json_plan(text: str) -> dict[str, Any] | None:
    if not isinstance(text, str):
        return None
    cleaned = strip_thought_blocks(text)
    if not cleaned:
        return None
    fences = _FENCE_RE.findall(cleaned)
    candidates = [fences[-1], cleaned] if fences else [cleaned]
    for cand in candidates:
        s = cand.find("{")
        e = cand.rfind("}")
        if s < 0 or e <= s:
            continue
        try:
            obj = json.loads(cand[s : e + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def parse_collective_seq(expr: Any) -> list[tuple[str, str | None, int | None]] | None:
    """Parse collective string (or up to 2 semicolon-separated collectives) into canonical tuples."""
    if not isinstance(expr, str):
        return None
    raw = expr.strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(";")]
    if len(parts) > 2:
        return None
    if len(parts) == 2 and ("none" in parts):
        return None
    out: list[tuple[str, str | None, int | None]] = []
    for p in parts:
        m = _COLL_RE.match(p)
        if not m:
            return None
        if p in ("none", "contiguous"):
            out.append((p, None, None))
        elif p.startswith("broadcast("):
            out.append(("broadcast", m.group(2), None))
        elif p.startswith("all_reduce("):
            out.append(("all_reduce", m.group(3), None))
        elif p.startswith("all_gather("):
            out.append(("all_gather", m.group(4), None))
        elif p.startswith("reduce_scatter("):
            out.append(("reduce_scatter", m.group(5), int(m.group(6))))
        elif p.startswith("all_to_all("):
            out.append(("all_to_all", m.group(7), int(m.group(8))))
        else:
            return None
    return out


def normalize_placement(p: dict[str, str]) -> dict[str, str]:
    return {a: str(p.get(a, "R")) for a in MESH_AXES}


def format_gold_completion(plan: list[dict[str, Any]]) -> str:
    canonical = []
    for step in plan:
        wp = step.get("weight_placement")
        canonical.append(
            {
                "op_id": str(step["op_id"]),
                "pre_collective": str(step["pre_collective"]),
                "weight_placement": normalize_placement(wp) if isinstance(wp, dict) else None,
                "post_collective": str(step["post_collective"]),
            }
        )
    return json.dumps({"plan": canonical}, separators=(", ", ": "))


def compute_prompt_hash(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def compute_spec_fingerprint(spec: dict[str, Any]) -> str:
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def build_task_messages(spec: dict[str, Any], broken_plan: list[dict[str, Any]]) -> list[dict[str, str]]:
    user_payload = {
        "mesh": normalize_placement_ints(spec["mesh"]),
        "elem_bytes": int(spec.get("elem_bytes", 2)),
        "input_shape": spec["input_shape"],
        "input_placement": normalize_placement(spec["input_placement"]),
        "ops": spec["ops"],
        "required_out_placement": normalize_placement(spec["required_out_placement"]),
        "hbm_cap_bytes": int(spec["hbm_cap_bytes"]),
        "comm_budget_bytes": int(spec["comm_budget_bytes"]),
        "broken_plan": broken_plan,
    }
    user_msg = (
        "Repair the broken distributed tensor sharding & collective plan below so every placement, "
        "stride/contiguity, numerical equivalence, per-rank HBM cap, and comm budget invariant holds.\n"
        + json.dumps(user_payload, separators=(", ", ": "))
    )
    return [
        {"role": "system", "content": SHARDSPEC_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def normalize_placement_ints(mesh: dict[str, Any]) -> dict[str, int]:
    return {a: int(mesh.get(a, 1)) for a in MESH_AXES}
