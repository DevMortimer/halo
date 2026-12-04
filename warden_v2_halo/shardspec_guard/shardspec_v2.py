"""ShardSpec-Guard v2: compact prompt, explicit per-op state trace, and trace-to-plan decoding.

The verifier is untouched and stays the single source of truth: a model answer is a `{"trace": [...]}` object, `trace_to_plan_text`
copies the four plan fields out of every trace entry (the three state fields are scratch work and are never trusted), and
`verify_v2` hands the resulting `{"plan": [...]}` to `verify_completion`.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from common import (
    MESH_AXES,
    compute_prompt_hash,
    extract_json_plan,
    normalize_placement,
    normalize_placement_ints,
    parse_collective_seq,
)
from generator import finalize_task, make_step, pdict
from verifier import _apply_collective_algebra, _apply_op_algebra, verify_completion

TRACE_KEYS = ("op_id", "in_state", "pre_collective", "weight_placement", "raw_out", "post_collective", "out_state")
PLAN_KEYS = ("op_id", "pre_collective", "weight_placement", "post_collective")
_STATE_RE = re.compile(r"^(R|P|O|S[0-2])( (R|P|O|S[0-2])){3}$")
TOKENIZER_REPO = "thinkingmachines/Inkling-2-Mini"
TOKENIZER_CACHE = Path(__file__).resolve().parent / "tokenizer_cache"

SYSTEM_V2 = "ShardSpec-Guard: repair tensor sharding plans."

LEGEND = (
    "States (dp,tp,cp,ep): R replicated, S<d> sharded on dim d, P partial sum, O rank 0 only.\n"
    "Collectives, pre or post (\"a;b\" ok): broadcast O>R; all_reduce P>R; reduce_scatter(ax,d) P>S<d>; all_gather S>R; "
    "all_to_all(ax,d) S>S<d; contiguous before a reshape after a transpose.\n"
    "matmul/qkv_proj X@W[K,N]: X S0|S1,W R: X; X R,W S1: S2; X S2,W S0: P. swiglu_expert W[E,H,F]: X S0,W S0|R: S0; X R,W S2: S2; "
    "W S1 never. rmsnorm, softmax: no P, O, S2. gelu: no P, O.\n"
    "Reply like the example."
)

_EXAMPLE_SPEC = {
    "mesh": {"dp": 1, "tp": 2, "cp": 1, "ep": 1},
    "elem_bytes": 2,
    "input_shape": [2, 8, 8],
    "input_placement": pdict(),
    "ops": [
        {"op_id": "op0", "op": "matmul", "weight": {"name": "w_a", "shape": [8, 16]}},
        {"op_id": "op1", "op": "gelu"},
        {"op_id": "op2", "op": "matmul", "weight": {"name": "w_b", "shape": [16, 8]}},
    ],
    "required_out_placement": pdict(),
}
_EXAMPLE_GOLD = [
    make_step("op0", "none", pdict(tp="S1"), "none"),
    make_step("op1", "none", None, "none"),
    make_step("op2", "none", pdict(tp="S0"), "all_reduce(tp)"),
]
_EXAMPLE_BROKEN = [make_step("op0", "none", pdict(tp="S1"), "none"), make_step("op1", "none", None, "none"), make_step("op2", "none", pdict(tp="S0"), "none")]


def fmt_state(placement: dict[str, str]) -> str:
    return " ".join(placement[a] for a in MESH_AXES)


def parse_state(text: Any) -> dict[str, str] | None:
    if not isinstance(text, str) or not _STATE_RE.match(text):
        return None
    return dict(zip(MESH_AXES, text.split(" ")))


def _op_line(op: dict[str, Any]) -> str:
    line = f"{op['op_id']} {op['op']}"
    if "weight" in op:
        line += " w" + json.dumps(op["weight"]["shape"], separators=(",", ":"))
    if op["op"] == "transpose":
        line += " dims=" + ",".join(str(d) for d in op["params"]["dims"])
    if op["op"] == "reshape":
        line += " to=" + json.dumps(op["params"]["shape"], separators=(",", ":"))
    return line


def spec_block(spec: dict[str, Any], broken_plan: list[dict[str, Any]] | None = None) -> str:
    mesh = normalize_placement_ints(spec["mesh"])
    lines = [
        "mesh " + " ".join(f"{a}={mesh[a]}" for a in MESH_AXES)
        + f" hbm_cap={int(spec['hbm_cap_bytes'])} comm_budget={int(spec['comm_budget_bytes'])}",
        "x " + json.dumps(spec["input_shape"], separators=(",", ":")) + " " + fmt_state(normalize_placement(spec["input_placement"])),
        *(_op_line(op) for op in spec["ops"]),
        "want " + fmt_state(normalize_placement(spec["required_out_placement"])),
    ]
    if broken_plan is not None:
        lines.append("broken (pre|weight|post):")
    for step in broken_plan or ():
        wp = step["weight_placement"]
        lines.append(f"{step['op_id']} {step['pre_collective']}|{fmt_state(normalize_placement(wp)) if wp else '-'}|{step['post_collective']}")
    return "\n".join(lines)


def state_trace(spec: dict[str, Any], plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-op states exactly as the verifier's own algebra computes them (best effort past an illegal step)."""
    mesh = normalize_placement_ints(spec["mesh"])
    elem = int(spec.get("elem_bytes", 2))
    shape = [int(v) for v in spec["input_shape"]]
    cur = normalize_placement(spec["input_placement"])
    contig = True
    out = []
    for op, step in zip(spec["ops"], plan):
        in_state = fmt_state(cur)
        cur, contig, *_ = _apply_collective_algebra(parse_collective_seq(step["pre_collective"]), shape, cur, contig, mesh, elem, "")
        wp = step["weight_placement"]
        wp_norm = normalize_placement(wp) if isinstance(wp, dict) else None
        shape, cur, contig, _ = _apply_op_algebra(op, shape, cur, contig, wp_norm, mesh)
        raw_out = fmt_state(cur)
        cur, contig, *_ = _apply_collective_algebra(parse_collective_seq(step["post_collective"]), shape, cur, contig, mesh, elem, "")
        out.append(
            {
                "op_id": str(step["op_id"]),
                "in_state": in_state,
                "pre_collective": str(step["pre_collective"]),
                "weight_placement": fmt_state(wp_norm) if wp_norm else None,
                "raw_out": raw_out,
                "post_collective": str(step["post_collective"]),
                "out_state": fmt_state(cur),
            }
        )
    return out


def render_trace_completion(spec: dict[str, Any], plan: list[dict[str, Any]]) -> str:
    return json.dumps({"trace": state_trace(spec, plan)}, separators=(",", ":"))


def _example_text() -> str:
    task = finalize_task("example", "example", _EXAMPLE_SPEC, _EXAMPLE_GOLD, _EXAMPLE_BROKEN)
    return "Example (tp=2, matmul, gelu, matmul): " + render_trace_completion(task["spec"], _EXAMPLE_GOLD)


def build_v2_messages(spec: dict[str, Any], broken_plan: list[dict[str, Any]]) -> list[dict[str, str]]:
    user = spec_block(spec, broken_plan) + "\n\n" + LEGEND + "\n" + EXAMPLE
    return [{"role": "system", "content": SYSTEM_V2}, {"role": "user", "content": user}]


EXAMPLE = _example_text()


def to_v2(task: dict[str, Any]) -> dict[str, Any]:
    """Re-render a verified v1 task with the v2 prompt and trace completion; spec, gold plan and budgets are unchanged."""
    out = copy.deepcopy(task)
    out["prompt"] = build_v2_messages(task["spec"], task["broken_plan"])
    out["gold_completion"] = render_trace_completion(task["spec"], task["gold_plan"])
    out["prompt_hash"] = compute_prompt_hash(out["prompt"])
    return out


def trace_to_plan_text(text: str) -> str:
    """`{"trace": [...]}` -> `{"plan": [...]}`; anything else, or an entry with the wrong keys, is passed through for the verifier to reject."""
    obj = extract_json_plan(text)
    if obj is None or set(obj) != {"trace"} or not isinstance(obj["trace"], list):
        return text
    steps: list[Any] = []
    for entry in obj["trace"]:
        if not isinstance(entry, dict) or set(entry) != set(TRACE_KEYS):
            steps.append(entry)
            continue
        wp = entry["weight_placement"]
        parsed = parse_state(wp)
        steps.append({**{k: entry[k] for k in PLAN_KEYS}, "weight_placement": parsed if parsed is not None else wp})
    return json.dumps({"plan": steps}, separators=(",", ":"))


SIMULATION_ERROR = "verifier_simulation_error"


def verify_v2(text: str, task: dict[str, Any]) -> dict[str, Any]:
    """The verifier's tier-2 simulator raises on a few legal-looking plans (a shard that is empty at micro scale); a model answer must
    score as a failure there, never abort the batch that is scoring it."""
    try:
        return verify_completion(trace_to_plan_text(text), task)
    except (IndexError, AssertionError, KeyError, ValueError) as exc:
        return {"passed": False, "tier": 2, "reward": 0.35, "failures": [f"{SIMULATION_ERROR}:{type(exc).__name__}"], "elapsed_ms": 0.0}


def load_token_counter(path: Path | None = None):
    """Exact Inkling-2-Mini token counts from tokenizer.json (downloaded once into tokenizer_cache/)."""
    from tokenizers import Tokenizer

    path = path or TOKENIZER_CACHE / "tokenizer.json"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        hf_hub_download(TOKENIZER_REPO, "tokenizer.json", local_dir=str(TOKENIZER_CACHE))
    tok = Tokenizer.from_file(str(path))
    return lambda s: len(tok.encode(s).ids)


def prompt_token_count(count, messages: list[dict[str, str]]) -> int:
    """Chat-template overhead (role markers, the generation prefix) is small and fixed; 16 tokens covers it with margin."""
    return sum(count(m["content"]) for m in messages) + 32
