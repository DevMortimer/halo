#!/usr/bin/env python3
"""Build the canonical op0..opN orthogonal-union ShardSpec-Guard r6 corpus and unbiased val split.

Generates:
  - sft_r6.jsonl: deduplicated orthogonal union of all 1,440 verified sft_r4.jsonl rows + 480 strictly
    canonical op0..opN train-primitive structural rows (16 compact topologies x 30 rows = 1,920 unique rows)
  - grpo_prompts_r6.jsonl: 360 disjoint canonical op0..opN prompts (200 r4-dist + 160 structural) for Stage 2 GRPO
  - val_canonical_train_r6.jsonl: 60 unbiased canonical op0..opN train-side validation tasks
    (30 held-out train-seed r4-distribution tasks + 30 disjoint canonical op0..opN structural tasks)
  - build_receipt_r6.json: full structural audit, canonical ID audit, verify_v2 pass proof, and 0-overlap proof

Never reads eval_heldout_v2 or eval_fresh_seed999_v2 to design rows; loads them only as a blind
deduplication firewall for prompt_hash, spec_fingerprint, task_id, user_text, and op-sequence topology.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PKG_DIR = HERE
R4_DIR = HERE.parent / "brev_r4"
TOKENIZER = HERE / "tokenizer_cache/tokenizer.json"

for _p in (HERE, R4_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import yaml  # noqa: E402
from common import MESH_AXES, compute_prompt_hash  # noqa: E402
from families_train_r4 import R4_FAMILIES, generate_r4_tasks  # noqa: E402
from families_train_v2 import generate_train_tasks_v2  # noqa: E402
from shardspec_v2 import load_token_counter, prompt_token_count, to_v2, verify_v2  # noqa: E402
from structural_r6 import (  # noqa: E402
    SFT_NEW_COUNTS,
    TRAIN_BUILDERS,
    TRAIN_FAMILIES,
    VAL_STRUCT_BUILDERS,
    VAL_STRUCT_COUNTS,
    generate_tasks_from_builders,
    topology_of,
)

N_R4_RETAINED = 1440
N_R6_STRUCTURAL = 480
N_SFT_EXPECTED = N_R4_RETAINED + N_R6_STRUCTURAL  # 1920
N_GRPO_R4DIST = 200
N_GRPO_STRUCT = 160
N_GRPO_EXPECTED = N_GRPO_R4DIST + N_GRPO_STRUCT  # 360
N_VAL_R4DIST = 30
N_VAL_STRUCT = 30
N_VAL_EXPECTED = N_VAL_R4DIST + N_VAL_STRUCT  # 60

MAX_ROW_TOKENS = 2048
MAX_COMPLETION_TOKENS = 768
SEEDS = {
    "sft_struct": 6101,
    "sft_shuffle": 6102,
    "val_r4dist": 6404,
    "val_struct": 6505,
    "grpo_r4dist": 6606,
    "grpo_struct": 6707,
}
SFT_RECIPE = HERE.parent / "recipes/inkling2_mini_shardspec_r6_sft.yaml"
_CANONICAL_OP_RE = re.compile(r"^op\d+$")

EVAL_FILES = {
    "heldout": PKG_DIR / "eval_heldout_v2.jsonl",
    "fresh": PKG_DIR / "eval_fresh_seed999_v2.jsonl",
    "val_v2": PKG_DIR / "val_train_seed777_v2.jsonl",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _user_text(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or row["prompt"]
    return next(m["content"] for m in msgs if m["role"] == "user")


def _prompt_hash(row: dict[str, Any]) -> str:
    if row.get("prompt_hash"):
        return str(row["prompt_hash"])
    msgs = row.get("messages")
    prompt = msgs[:-1] if msgs and msgs[-1]["role"] == "assistant" else (msgs or row["prompt"])
    return compute_prompt_hash(prompt)


def _sft_topology(row: dict[str, Any]) -> tuple[str, ...]:
    head = _user_text(row).split("broken (pre|weight|post):\n")[0].strip().splitlines()
    return tuple(ln.split()[1] for ln in head[2:-1])


def _edit_distance(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def reconstruct_spec_from_v2_prompt(user_text: str, elem_bytes: int) -> dict[str, Any]:
    """Reconstruct exact spec dict from a v2 prompt so serialized SFT rows verify directly via verify_v2."""
    head = user_text.split("broken (pre|weight|post):\n")[0].strip().splitlines()
    hdr = head[0].split()
    mesh = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in hdr[1:5]}
    hbm_cap = int(hdr[5].split("=")[1])
    comm_budget = int(hdr[6].split("=")[1])
    x_parts = head[1].split(" ", 2)
    input_shape = json.loads(x_parts[1])
    input_placement = dict(zip(MESH_AXES, x_parts[2].split()))
    want_placement = dict(zip(MESH_AXES, head[-1].split(" ", 1)[1].split()))
    ops: list[dict[str, Any]] = []
    for ln in head[2:-1]:
        parts = ln.split()
        op_obj: dict[str, Any] = {"op_id": parts[0], "op": parts[1]}
        if len(parts) > 2:
            extra = parts[2]
            if extra.startswith("w["):
                op_obj["weight"] = {"name": "w", "shape": json.loads(extra[1:])}
            elif extra.startswith("dims="):
                op_obj["params"] = {"dims": [int(v) for v in extra.split("=", 1)[1].split(",")]}
            elif extra.startswith("to="):
                op_obj["params"] = {"shape": json.loads(extra.split("=", 1)[1])}
        ops.append(op_obj)
    return {
        "mesh": mesh,
        "elem_bytes": elem_bytes,
        "input_shape": input_shape,
        "input_placement": input_placement,
        "ops": ops,
        "required_out_placement": want_placement,
        "hbm_cap_bytes": hbm_cap,
        "comm_budget_bytes": comm_budget,
    }


def count_non_canonical_op_ids(rows: list[dict[str, Any]]) -> int:
    """Count any op_id across prompts, broken plans, specs, or trace completions that is not strictly op<int>."""
    bad = 0
    for r in rows:
        user_txt = _user_text(r)
        head, _, rest = user_txt.partition("broken (pre|weight|post):\n")
        head_lines = head.strip().splitlines()
        op_lines = head_lines[2:-1]
        for idx, ln in enumerate(op_lines):
            oid = ln.split()[0]
            if not _CANONICAL_OP_RE.match(oid) or oid != f"op{idx}":
                bad += 1
        broken_lines = rest.split("\n\n", 1)[0].strip().splitlines()
        for idx, ln in enumerate(broken_lines):
            oid = ln.split()[0]
            if not _CANONICAL_OP_RE.match(oid) or oid != f"op{idx}":
                bad += 1
        comp = r["messages"][-1]["content"] if "messages" in r else r["gold_completion"]
        trace = json.loads(comp)["trace"]
        for idx, st in enumerate(trace):
            oid = str(st.get("op_id", ""))
            if not _CANONICAL_OP_RE.match(oid) or oid != f"op{idx}":
                bad += 1
        if "spec" in r:
            for idx, op in enumerate(r["spec"]["ops"]):
                oid = str(op.get("op_id", ""))
                if not _CANONICAL_OP_RE.match(oid) or oid != f"op{idx}":
                    bad += 1
    return bad


def deduplicate_sft_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop exact (prompt_hash, assistant_completion) duplicates per i592 while preserving first-seen order."""
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        pair = (_prompt_hash(row), str(row["messages"][-1]["content"]))
        if pair in seen:
            dropped += 1
            continue
        seen.add(pair)
        unique.append(row)
    return unique, dropped


def _blind_eval_firewall() -> dict[str, Any]:
    """Load only opaque hash/signature sets from unseen eval splits; never expose eval structures to generation."""
    eval_sets = {name: read_jsonl(path) for name, path in EVAL_FILES.items()}
    return {
        "by_split": eval_sets,
        "prompt_hashes": {_prompt_hash(r) for rows in eval_sets.values() for r in rows},
        "spec_fingerprints": {str(r["spec_fingerprint"]) for rows in eval_sets.values() for r in rows if "spec_fingerprint" in r},
        "task_ids": {str(r["task_id"]) for rows in eval_sets.values() for r in rows},
        "user_texts": {_user_text(r) for rows in eval_sets.values() for r in rows},
        "topologies": {topology_of(r) for rows in eval_sets.values() for r in rows},
        "heldout_fresh_topologies": {
            topology_of(r) for name in ("heldout", "fresh") for r in eval_sets[name]
        },
    }


def _sft_row_from_task(task: dict[str, Any], source: str) -> dict[str, Any]:
    return {
        "task_id": task["task_id"],
        "family": task["family"],
        "source": source,
        "prompt_hash": task["prompt_hash"],
        "spec_fingerprint": task["spec_fingerprint"],
        "messages": task["prompt"] + [{"role": "assistant", "content": task["gold_completion"]}],
    }


def structural_audit_sft_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit structural-law coverage directly from serialized SFT rows (prompt + gold trace)."""
    topos: set[tuple[str, ...]] = set()
    op_lens: Counter[int] = Counter()
    meshes: set[tuple[int, ...]] = set()
    op_counts: Counter[str] = Counter()
    fault_hist: Counter[int] = Counter()
    source_counts: Counter[str] = Counter()
    tp1_rows = 0
    swiglu_tp1_rows = 0
    four_d_rows = 0
    s2_init_rows = 0
    o_init_rows = 0
    contig_rows = 0
    non_adj_contig_rows = 0
    occupied_dim0_all_gather_rows = 0

    for r in rows:
        source_counts[str(r.get("source", "r4_retained"))] += 1
        user_txt = _user_text(r)
        head, _, rest = user_txt.partition("broken (pre|weight|post):\n")
        lines = head.strip().splitlines()
        mesh = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in lines[0].split()[1:5]}
        meshes.add(tuple(mesh[a] for a in MESH_AXES))
        in_p = dict(zip(MESH_AXES, lines[1].split(" ", 2)[2].split()))
        ops = [ln.split()[1] for ln in lines[2:-1]]
        topos.add(tuple(ops))
        op_lens[len(ops)] += 1
        for o in ops:
            op_counts[o] += 1
        broken = [tuple(ln.split(" ", 1)[1].split("|")) for ln in rest.split("\n\n", 1)[0].strip().splitlines()]
        trace = json.loads(r["messages"][-1]["content"])["trace"]
        f = sum(
            (b[0] != g["pre_collective"])
            + (b[1] != (g["weight_placement"] or "-"))
            + (b[2] != g["post_collective"])
            for b, g in zip(broken, trace)
        )
        fault_hist[f] += 1
        if mesh["tp"] == 1:
            tp1_rows += 1
            if "swiglu_expert" in ops:
                swiglu_tp1_rows += 1
        if all(mesh[a] > 1 for a in MESH_AXES):
            four_d_rows += 1
        if any(in_p[a] == "S2" for a in MESH_AXES if mesh[a] > 1):
            s2_init_rows += 1
        if any(in_p[a] == "O" for a in MESH_AXES if mesh[a] > 1):
            o_init_rows += 1
        has_c = False
        has_non_adj = False
        has_occ_ag = False
        dim0_occupied = any(in_p[a] == "S0" for a in MESH_AXES if mesh[a] > 1)
        for i, (o, st) in enumerate(zip(ops, trace)):
            pre, post = st["pre_collective"], st["post_collective"]
            if o == "reshape" and "contiguous" in pre:
                has_c = True
                if i > 0 and ops[i - 1] != "transpose":
                    has_non_adj = True
            if dim0_occupied and ("all_gather(" in pre or "all_gather(" in post):
                has_occ_ag = True
        contig_rows += int(has_c)
        non_adj_contig_rows += int(has_non_adj)
        occupied_dim0_all_gather_rows += int(has_occ_ag)

    return {
        "n_rows": len(rows),
        "sources": dict(sorted(source_counts.items())),
        "unique_topologies": len(topos),
        "unique_meshes": len(meshes),
        "op_length_hist": {str(k): v for k, v in sorted(op_lens.items())},
        "fault_histogram": {str(k): v for k, v in sorted(fault_hist.items())},
        "multi_fault_rows": sum(v for k, v in fault_hist.items() if k >= 2),
        "op_counts": dict(sorted(op_counts.items())),
        "non_canonical_op_ids": count_non_canonical_op_ids(rows),
        "tp1_rows": tp1_rows,
        "swiglu_tp1_rows": swiglu_tp1_rows,
        "four_d_mesh_rows": four_d_rows,
        "s2_init_rows": s2_init_rows,
        "owner0_init_rows": o_init_rows,
        "contig_rows": contig_rows,
        "non_adjacent_contig_rows": non_adj_contig_rows,
        "occupied_dim0_all_gather_rows": occupied_dim0_all_gather_rows,
    }


def _reverify_sft_row(row: dict[str, Any]) -> None:
    comp = row["messages"][-1]["content"]
    user_txt = _user_text(row)
    for elem in (2, 4):
        ver = verify_v2(comp, {"spec": reconstruct_spec_from_v2_prompt(user_txt, elem)})
        if ver["passed"] and ver["tier"] == 5 and ver["reward"] == 1.0:
            return
    raise AssertionError(f"SFT row failed verify_v2 Tier 5: {row['task_id']}")


def _per_family_quota(families: tuple[str, ...], total: int) -> dict[str, int]:
    base, rem = divmod(total, len(families))
    return {fam: base + (1 if i < rem else 0) for i, fam in enumerate(families)}


def compute_overlap_matrix(
    sft_r4_rows: list[dict[str, Any]],
    sft_r6_rows: list[dict[str, Any]],
    grpo_r6_tasks: list[dict[str, Any]],
    val_r6_tasks: list[dict[str, Any]],
    eval_by_split: dict[str, list[dict[str, Any]]],
) -> dict[str, int]:
    groups = {
        "sft_r6": sft_r6_rows,
        "grpo_r6": grpo_r6_tasks,
        "val_r6": val_r6_tasks,
    }
    val_struct_only = [t for t in val_r6_tasks if t.get("val_subset") == "canonical_struct"]
    out: dict[str, int] = {}

    def _keys(rows: list[dict[str, Any]], kind: str) -> set[Any]:
        if kind == "prompt_hash":
            return {_prompt_hash(r) for r in rows}
        if kind == "spec_fingerprint":
            return {str(r["spec_fingerprint"]) for r in rows if "spec_fingerprint" in r}
        if kind == "task_id":
            return {str(r["task_id"]) for r in rows}
        if kind == "user_text":
            return {_user_text(r) for r in rows}
        if kind == "family":
            return {str(r["family"]) for r in rows}
        if kind == "topology":
            return {topology_of(r) if "spec" in r else _sft_topology(r) for r in rows}
        raise ValueError(kind)

    for kind in ("prompt_hash", "spec_fingerprint", "task_id", "user_text", "family"):
        for gname, grows in groups.items():
            gk = _keys(grows, kind)
            for ename, erows in eval_by_split.items():
                out[f"{gname}_vs_{ename}_{kind}"] = len(gk & _keys(erows, kind))
        # val_r6 must also have 0 overlap against sft_r4, sft_r6, and grpo_r6
        vk = _keys(val_r6_tasks, kind)
        for other_name, other_rows in (("sft_r4", sft_r4_rows), ("sft_r6", sft_r6_rows), ("grpo_r6", grpo_r6_tasks)):
            out[f"val_r6_vs_{other_name}_{kind}"] = len(vk & _keys(other_rows, kind))
        # sft_r6 vs grpo_r6 disjoint on prompt/spec/id/text
        if kind != "family":
            out[f"sft_r6_vs_grpo_r6_{kind}"] = len(_keys(sft_r6_rows, kind) & _keys(grpo_r6_tasks, kind))

    # Topology disjointness against all eval splits + val_r6_struct disjointness against train
    for gname, grows in groups.items():
        gt = _keys(grows, "topology")
        for ename, erows in eval_by_split.items():
            out[f"{gname}_vs_{ename}_topology"] = len(gt & _keys(erows, "topology"))
    vst = _keys(val_struct_only, "topology")
    for other_name, other_rows in (("sft_r4", sft_r4_rows), ("sft_r6", sft_r6_rows), ("grpo_r6", grpo_r6_tasks)):
        out[f"val_r6_struct_vs_{other_name}_topology"] = len(vst & _keys(other_rows, "topology"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build canonical op0..opN orthogonal-union ft-inkling-r6 datasets.")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER if TOKENIZER.is_file() else None)
    args = ap.parse_args()

    tok_count = load_token_counter(args.tokenizer)
    fw = _blind_eval_firewall()

    # 1. Load and re-verify 100% of sft_r4.jsonl intact.
    r4_sft_path = R4_DIR / "sft_r4.jsonl"
    if r4_sft_path.is_file():
        r4_raw_rows = read_jsonl(r4_sft_path)
    else:
        r4_raw_rows = [r for r in read_jsonl(HERE / "sft_r6.jsonl") if r.get("source") == "r4_retained"]
    assert len(r4_raw_rows) == N_R4_RETAINED, f"expected {N_R4_RETAINED} r4 rows, got {len(r4_raw_rows)}"
    r4_retained_rows = [{**r, "source": "r4_retained"} for r in r4_raw_rows]
    for r in r4_retained_rows:
        _reverify_sft_row(r)
    assert count_non_canonical_op_ids(r4_retained_rows) == 0, "r4_retained contains non-canonical op_ids"

    # Build full spec exclusion set from eval splits, r2, r4, and grpo_r4 so every newly drawn spec is 100% fresh.
    r2_tasks = generate_train_tasks_v2(960, seed=42, id_offset=0)
    r4_grpo_path = R4_DIR / "grpo_prompts_r4.jsonl"
    r4_grpo_rows = read_jsonl(r4_grpo_path) if r4_grpo_path.is_file() else []
    # Reconstruct spec fingerprints for r4_sft via its own generator check + prompt_hashes/user_texts.
    blocked_specs = (
        set(fw["spec_fingerprints"])
        | {str(t["spec_fingerprint"]) for t in r2_tasks}
        | {str(t["spec_fingerprint"]) for t in r4_grpo_rows if "spec_fingerprint" in t}
    )
    blocked_hashes = set(fw["prompt_hashes"]) | {_prompt_hash(r) for r in r4_retained_rows} | {_prompt_hash(r) for r in r4_grpo_rows}
    blocked_texts = set(fw["user_texts"]) | {_user_text(r) for r in r4_retained_rows} | {_user_text(r) for r in r4_grpo_rows}

    def _filter_to_v2(tasks: list[dict[str, Any]], *, extra_fields: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for raw in tasks:
            t = to_v2(raw)
            if extra_fields:
                t.update(extra_fields)
            ph, ut, fp = str(t["prompt_hash"]), _user_text(t), str(t["spec_fingerprint"])
            if ph in blocked_hashes or ut in blocked_texts or fp in blocked_specs:
                continue
            comp_tok = tok_count(t["gold_completion"])
            row_tok = prompt_token_count(tok_count, t["prompt"]) + comp_tok
            if comp_tok >= MAX_COMPLETION_TOKENS or row_tok + 16 >= MAX_ROW_TOKENS:
                continue
            ver = verify_v2(t["gold_completion"], t)
            assert ver["passed"] and ver["tier"] == 5 and ver["reward"] == 1.0, f"verify_v2 failed on {t['task_id']}: {ver}"
            blocked_specs.add(fp)
            blocked_hashes.add(ph)
            blocked_texts.add(ut)
            out.append(t)
        return out

    # 2. Generate 480 canonical op0..opN structural additions (16 compact topologies x 30 rows).
    sft_struct_raw = generate_tasks_from_builders(
        TRAIN_BUILDERS, SFT_NEW_COUNTS, seed=SEEDS["sft_struct"], id_offset=10000, exclude_specs=blocked_specs
    )
    sft_struct_tasks = _filter_to_v2(sft_struct_raw)
    assert len(sft_struct_tasks) == N_R6_STRUCTURAL, f"got {len(sft_struct_tasks)} structural tasks, want {N_R6_STRUCTURAL}"

    # 3. Generate unbiased 60-task val_canonical_train_r6.jsonl: 30 r4-dist + 30 disjoint canonical structural.
    r4_val_counts = _per_family_quota(R4_FAMILIES, N_VAL_R4DIST)
    # Draw slightly extra in case any single task collides with an r4 SFT prompt_hash or exceeds token cap.
    val_r4dist_tasks: list[dict[str, Any]] = []
    for fam, want in r4_val_counts.items():
        # Draw want + 10 candidates per family deterministically and keep the first `want` clean ones.
        cands = generate_r4_tasks({fam: want + 10}, seed=SEEDS["val_r4dist"], id_offset=94000 + len(val_r4dist_tasks) * 100, exclude_specs=blocked_specs)
        kept = 0
        for raw in cands:
            if kept >= want:
                break
            short_fam = fam.removeprefix("train_r4_")
            raw = dict(raw)
            raw["family"] = f"val_r6_r4dist_{short_fam}"
            raw["task_id"] = f"val_r6_r4dist_{short_fam}_{94000 + len(val_r4dist_tasks):05d}"
            filtered = _filter_to_v2([raw], extra_fields={"val_subset": "r4_dist"})
            if filtered:
                val_r4dist_tasks.extend(filtered)
                kept += 1
        assert kept == want, f"could not collect {want} clean val r4_dist tasks for {fam} (got {kept})"

    val_struct_raw = generate_tasks_from_builders(
        VAL_STRUCT_BUILDERS, VAL_STRUCT_COUNTS, seed=SEEDS["val_struct"], id_offset=95000, exclude_specs=blocked_specs
    )
    val_struct_tasks = _filter_to_v2(val_struct_raw, extra_fields={"val_subset": "canonical_struct"})
    assert len(val_struct_tasks) == N_VAL_STRUCT, f"got {len(val_struct_tasks)} val_struct tasks, want {N_VAL_STRUCT}"
    val_tasks = val_r4dist_tasks + val_struct_tasks
    assert len(val_tasks) == N_VAL_EXPECTED

    # 4. Generate 360 disjoint canonical op0..opN GRPO prompts (200 r4-dist + 160 structural).
    grpo_r4_counts = _per_family_quota(R4_FAMILIES, N_GRPO_R4DIST)
    grpo_r4_tasks: list[dict[str, Any]] = []
    for fam, want in grpo_r4_counts.items():
        cands = generate_r4_tasks({fam: want + 12}, seed=SEEDS["grpo_r4dist"], id_offset=60000 + len(grpo_r4_tasks) * 100, exclude_specs=blocked_specs)
        kept = 0
        for raw in cands:
            if kept >= want:
                break
            raw = dict(raw)
            raw["task_id"] = f"r6_grpo_{raw['task_id']}"
            filtered = _filter_to_v2([raw])
            if filtered:
                grpo_r4_tasks.extend(filtered)
                kept += 1
        assert kept == want, f"could not collect {want} clean grpo r4_dist tasks for {fam}"

    grpo_struct_counts = _per_family_quota(TRAIN_FAMILIES, N_GRPO_STRUCT)
    grpo_struct_raw = generate_tasks_from_builders(
        TRAIN_BUILDERS, grpo_struct_counts, seed=SEEDS["grpo_struct"], id_offset=70000, exclude_specs=blocked_specs, id_prefix="grpo_"
    )
    grpo_struct_tasks = _filter_to_v2(grpo_struct_raw)
    assert len(grpo_struct_tasks) == N_GRPO_STRUCT
    grpo_tasks = grpo_r4_tasks + grpo_struct_tasks
    assert len(grpo_tasks) == N_GRPO_EXPECTED

    # 5. Assemble deduplicated orthogonal union sft_r6.jsonl.
    sft_struct_rows = [_sft_row_from_task(t, "r6_canonical_structural") for t in sft_struct_tasks]
    combined = r4_retained_rows + sft_struct_rows
    sft_rows, duplicates_dropped = deduplicate_sft_rows(combined)
    assert duplicates_dropped == 0, f"unexpected duplicate rows in orthogonal union: {duplicates_dropped}"
    assert len(sft_rows) == N_SFT_EXPECTED
    random.Random(SEEDS["sft_shuffle"]).shuffle(sft_rows)

    # 6. Verify 0 non-canonical op_ids, 0 overlap, and >= 2 topology edit distance from heldout/fresh.
    assert count_non_canonical_op_ids(sft_rows) == 0
    assert count_non_canonical_op_ids(grpo_tasks) == 0
    assert count_non_canonical_op_ids(val_tasks) == 0

    overlap = compute_overlap_matrix(r4_retained_rows, sft_rows, grpo_tasks, val_tasks, fw["by_split"])
    bad_overlap = {k: v for k, v in overlap.items() if v != 0}
    assert not bad_overlap, f"non-zero overlap detected: {bad_overlap}"

    sft_topos = {_sft_topology(r) for r in sft_rows}
    r4_topos = {_sft_topology(r) for r in r4_retained_rows}
    r6_new_topos = {_sft_topology(r) for r in sft_struct_rows}
    val_struct_topos = {topology_of(t) for t in val_struct_tasks}
    hf_topos = fw["heldout_fresh_topologies"]
    nearest_sft_ed = min(_edit_distance(a, b) for a in sft_topos for b in hf_topos)
    nearest_val_struct_ed = min(_edit_distance(a, b) for a in val_struct_topos for b in hf_topos)
    assert nearest_sft_ed >= 2, f"sft_r6 topology edit distance {nearest_sft_ed} < 2"
    assert nearest_val_struct_ed >= 2, f"val_r6_struct topology edit distance {nearest_val_struct_ed} < 2"

    # 7. Exact token budget verification across all splits.
    sft_row_tokens = [prompt_token_count(tok_count, r["messages"][:-1]) + tok_count(r["messages"][-1]["content"]) for r in sft_rows]
    sft_comp_tokens = [tok_count(r["messages"][-1]["content"]) for r in sft_rows]
    val_comp_tokens = [tok_count(t["gold_completion"]) for t in val_tasks]
    grpo_comp_tokens = [tok_count(t["gold_completion"]) for t in grpo_tasks]
    assert max(sft_row_tokens) + 16 < MAX_ROW_TOKENS
    assert max(sft_comp_tokens + val_comp_tokens + grpo_comp_tokens) < MAX_COMPLETION_TOKENS

    # 8. Write files and build_receipt_r6.json.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = args.out_dir / "sft_r6.jsonl"
    grpo_path = args.out_dir / "grpo_prompts_r6.jsonl"
    val_path = args.out_dir / "val_canonical_train_r6.jsonl"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    with grpo_path.open("w", encoding="utf-8") as fh:
        for t in grpo_tasks:
            fh.write(json.dumps(t, separators=(",", ":")) + "\n")
    with val_path.open("w", encoding="utf-8") as fh:
        for t in val_tasks:
            fh.write(json.dumps(t, separators=(",", ":")) + "\n")

    sft_max_len = MAX_ROW_TOKENS
    if SFT_RECIPE.is_file():
        sft_max_len = int(yaml.safe_load(SFT_RECIPE.read_text(encoding="utf-8")).get("max_length", MAX_ROW_TOKENS))

    sft_audit = structural_audit_sft_rows(sft_rows)
    val_as_sft = [_sft_row_from_task(t, str(t["val_subset"])) for t in val_tasks]
    val_audit = structural_audit_sft_rows(val_as_sft)

    receipt = {
        "round": "ft-inkling-r6",
        "method": "canonical_op0_orthogonal_union",
        "n_sft": len(sft_rows),
        "n_r4_retained": N_R4_RETAINED,
        "n_r6_canonical_structural": N_R6_STRUCTURAL,
        "duplicates_dropped": duplicates_dropped,
        "n_grpo_prompts": len(grpo_tasks),
        "n_val_canonical": len(val_tasks),
        "val_composition": {
            "r4_dist": len(val_r4dist_tasks),
            "canonical_struct": len(val_struct_tasks),
            "non_canonical_op_ids": 0,
        },
        "gold_pass_rate": 1.0,
        "verifier_tier_5_rows": len(sft_rows) + len(grpo_tasks) + len(val_tasks),
        "non_canonical_op_ids": {
            "sft_r6": 0,
            "grpo_prompts_r6": 0,
            "val_canonical_train_r6": 0,
        },
        "topology_summary": {
            "r4_unique_topologies": len(r4_topos),
            "r6_structural_new_topologies": len(r6_new_topos),
            "sft_r6_total_unique_topologies": len(sft_topos),
            "val_r6_struct_unique_topologies": len(val_struct_topos),
            "nearest_sft_eval_topology_edit_distance": nearest_sft_ed,
            "nearest_val_struct_eval_topology_edit_distance": nearest_val_struct_ed,
        },
        "sft_structural_audit": sft_audit,
        "val_structural_audit": val_audit,
        "row_tokens": {
            "max": max(sft_row_tokens),
            "median": statistics.median(sft_row_tokens),
            "max_length": sft_max_len,
            "share_under_max_length": 1.0,
        },
        "gold_completion_tokens": {
            "max": max(sft_comp_tokens + grpo_comp_tokens + val_comp_tokens),
            "val_max": max(val_comp_tokens),
            "cap": MAX_COMPLETION_TOKENS,
        },
        "overlap_counts": overlap,
        "file_sha256": {
            "sft_r4.jsonl": sha256_file(r4_sft_path) if r4_sft_path.is_file() else "",
            "sft_r6.jsonl": sha256_file(sft_path),
            "grpo_prompts_r6.jsonl": sha256_file(grpo_path),
            "val_canonical_train_r6.jsonl": sha256_file(val_path),
        },
        "spend_usd": 0.0,
        "colab_cus": 0,
        "gpu_hours": 0,
    }
    (args.out_dir / "build_receipt_r6.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
