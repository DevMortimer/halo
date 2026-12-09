#!/usr/bin/env python3
"""Builds the ft-nemotron-r6 corpus: the union of what r4 and r5 each proved on the 64-task unseen slice, with 0 USD and 0 GPU.

Rows: every r4 row (621: BGP, CIDR carveout, DMZ, priority repairs and 24 math anchors), 548 r5 rows (about 110 per r5 family: tgw routes, blue-green cutover),
450 Round-1 rows translated into clean address space (stops the base-schema regression without a 16:1 dilution of the repairs).
Every completion is a generator gold config or an r4 verified answer, re-proven by the exact verifier; nothing is sampled from a model.
`validate_r6_corpus` is the proof train_netpolicy_guard_r3.py runs again before anything trains. The 240 GRPO prompts are r5's, re-proven disjoint from this corpus.

Run: uv run --offline --with tokenizers --with pyyaml python r6/build_r6.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "netpolicy_guard", ROOT / "eval", ROOT / "r5"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_r5 as b5  # noqa: E402
from build_r5 import MAX_TOKENS, PKG_NG, TOK_PATH, policy_row, token_counter, translate_r1_task  # noqa: E402
from common import prompt_sha256  # noqa: E402
from families_train import generate_train_tasks  # noqa: E402
from families_train_r5 import structure_key  # noqa: E402
from harvest_r3_winners_netpolicy import anchor_passes, by_family_round_robin, is_policy_only, load_forbidden_hashes, read_jsonl, write_jsonl  # noqa: E402
from verifier import verify_completion  # noqa: E402

R4_DIR, R5_DIR = ROOT / "r4", ROOT / "r5"
# composite_edge_incident has only 100 rows in r5, so the other four families take 112 each.
R5_QUOTA = {"tiered_transit_mesh": 112, "multi_prefix_carveout": 112, "multi_rule_inversion_cascade": 112, "proto_agnostic_quarantine": 112, "composite_edge_incident": 100}
# r5's Round-1 quota scaled to 450 rows: lpm_blackhole_override stays at 0 because val_train_seed777 holds all of its structures.
R1_QUOTA = {"stateless_nacl_return_break": 120, "dual_hop_transit_hairpin": 117, "proto_confusion_udp_icmp": 93, "overbroad_supernet_leak": 80,
            "lpm_blackhole_override": 0, "shadowed_deny_escalation": 23, "port_range_bleed_clamp": 17}
SEEDS = {"r1": 6006, "r5": 6101, "shuffle": 6303}
R4_DEDUP_ROWS = 325
EXPECTED_ROWS = R4_DEDUP_ROWS + sum(R5_QUOTA.values()) + sum(R1_QUOTA.values())
ALLOWED_ACL_KEYS = frozenset({"action", "dst", "ports", "priority", "proto", "src"})
ALLOWED_ROUTE_KEYS = frozenset({"next_hop", "prefix"})


def normalize_acl_ports_content(content: str) -> tuple[str, int]:
    """Normalize legacy `dstPort` ACL rule keys to canonical `ports` while preserving one-rule-per-line JSON."""
    text = content.strip()
    if not text.startswith("```json") or "dstPort" not in text:
        return content, 0
    lines = content.splitlines(keepends=True)
    header, footer = lines[0], lines[-1]
    body = "".join(lines[1:-1])
    obj = json.loads(body)
    legacy_hits = 0
    has_both = False
    for rules in (obj.get("acls") or {}).values():
        for rule in rules:
            if isinstance(rule, dict) and "dstPort" in rule:
                legacy_hits += 1
                if "ports" in rule:
                    has_both = True
    if legacy_hits == 0:
        return content, 0
    if not has_both:
        new_body = body.replace('"dstPort":', '"ports":')
        parsed = json.loads(new_body)
        if all(
            isinstance(rule, dict) and set(rule.keys()) == ALLOWED_ACL_KEYS
            for rules in (parsed.get("acls") or {}).values()
            for rule in rules
        ):
            return f"{header}{new_body}{footer}", legacy_hits
    for rules in (obj.get("acls") or {}).values():
        for rule in rules:
            if isinstance(rule, dict) and "dstPort" in rule:
                val = rule.pop("dstPort")
                if "ports" not in rule:
                    rule["ports"] = val
    return f"```json\n{json.dumps(obj, indent=2)}\n```", legacy_hits


def normalize_row_acl_ports(row: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Return a copy of row with legacy `dstPort` ACL keys in assistant completions renamed to `ports`."""
    if row.get("source") == "anchor":
        return row, 0
    msgs = row.get("messages") or []
    if not msgs or "dstPort" not in str(msgs[-1].get("content") or ""):
        return row, 0
    new_content, n = normalize_acl_ports_content(str(msgs[-1]["content"]))
    if n == 0:
        return row, 0
    return {**row, "messages": [*msgs[:-1], {**msgs[-1], "content": new_content}]}, n


def deduplicate_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop exact (prompt_hash, assistant completion) duplicates while keeping first-seen order."""
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    dropped = 0
    for row in rows:
        pair = (row["prompt_hash"], row["messages"][-1]["content"])
        if pair in seen:
            dropped += 1
            continue
        seen.add(pair)
        unique.append(row)
    return unique, dropped


def build_r1_tasks(avoid: set[str]) -> tuple[list[dict[str, Any]], int]:
    """Same draw as r5's build_r1_rows with the r6 quota and seed: Round-1 tasks whose structure is in no eval or val file, topped up from the unused generator draw."""
    actual = generate_train_tasks(total=600, seed=1001, split="train_sft", idx_offset=0)
    extra = generate_train_tasks(total=1400, seed=1003, split="train_sft_x", idx_offset=20000)
    rng = random.Random(SEEDS["r1"])
    out, from_extra = [], 0
    for fam, quota in R1_QUOTA.items():
        def free(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [t for t in pool if t["family"] == fam and structure_key(t["prompt"]) not in avoid]

        picked = rng.sample(free(actual), min(quota, len(free(actual)))) if quota else []
        topup = rng.sample(free(extra), quota - len(picked)) if quota > len(picked) else []
        from_extra += len(topup)
        for k, t in enumerate(sorted(picked, key=lambda t: t["task_id"]) + sorted(topup, key=lambda t: t["task_id"])):
            out.append(translate_r1_task(t, f"train_r6_r1_{fam}_{k:04d}") | {"split": "train_r6"})
    return out, from_extra


def pick_r5_rows(by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [r for r in read_jsonl(R5_DIR / "sft_r5_curriculum.jsonl") if r["tier"] == "r5"]
    rng = random.Random(SEEDS["r5"])
    out = []
    for fam, quota in R5_QUOTA.items():
        pool = sorted((r for r in rows if r["family"] == fam), key=lambda r: r["task_id"])
        assert len(pool) >= quota and all(r["task_id"] in by_id for r in pool), fam
        out += rng.sample(pool, quota)
    return out


def validate_r6_corpus(corpus: Path, tasks_path: Path, forbidden: set[str], tok_path: Path | None = None) -> dict[str, Any]:
    """Proves every row again: verifier score 1.0, the policy block alone, no <think>, no forbidden prompt,
    under 6144 tokens, and zero exact (prompt_hash, answer) duplicates across all tiers."""
    by_id = {t["task_id"]: t for t in read_jsonl(tasks_path)}
    rows = read_jsonl(corpus)
    assert rows, f"{corpus.name} has no rows"
    counts: Counter = Counter()
    pairs: set[tuple[str, str]] = set()
    for n, row in enumerate(rows, 1):
        where = f"{corpus.name}:{n} {row.get('task_id')}"
        task = by_id.get(row["task_id"])
        assert task is not None, f"{where}: missing task"
        prompt, completion = row["messages"][:-1], row["messages"][-1]
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"], f"{where}: not single-turn"
        assert prompt == task["prompt"] and row["prompt_hash"] == task["prompt_hash"] == prompt_sha256(prompt), f"{where}: prompt mismatch"
        assert row["prompt_hash"] not in forbidden, f"{where}: prompt in a frozen split"
        pair = (row["prompt_hash"], completion["content"])
        assert pair not in pairs, f"{where}: duplicate (prompt, answer) row"
        pairs.add(pair)
        assert "<think>" not in completion["content"], f"{where}: think tag"
        if row["source"] == "anchor":
            assert task["family"] == "math_anchor" and anchor_passes(completion["content"], task), f"{where}: bad anchor"
        else:
            verdict = verify_completion(completion["content"], task)
            assert verdict["passed"] and verdict["reward"] == 1.0, f"{where}: simulator score {verdict['reward']}"
            assert is_policy_only(completion["content"]) and completion["content"].startswith("```json"), f"{where}: not the fenced policy block alone"
            body = completion["content"].strip().split("\n", 1)[1].rsplit("```", 1)[0]
            policy_obj = json.loads(body)
            for acl_name, rules in (policy_obj.get("acls") or {}).items():
                for rule in rules:
                    assert isinstance(rule, dict) and set(rule.keys()) == ALLOWED_ACL_KEYS, f"{where}: non-canonical ACL keys in {acl_name}"
            for vpc_name, rts in (policy_obj.get("routes") or {}).items():
                for rt in rts:
                    assert isinstance(rt, dict) and set(rt.keys()) == ALLOWED_ROUTE_KEYS, f"{where}: non-canonical route keys in {vpc_name}"
            counts["policy_rows"] += 1
        counts[f"tier_{row['tier']}"] += 1
        counts[f"family_{row['family']}"] += 1
    out: dict[str, Any] = {"rows": len(rows), "distinct_prompts": len({p for p, _ in pairs}), "overlap_count": 0, "simulator_failures": 0, "prose_wrappers": 0,
                           "sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(), **dict(sorted(counts.items()))}
    if tok_path is not None and tok_path.is_file():
        count = token_counter(tok_path)
        lens = sorted(count(r["messages"]) for r in rows)
        assert lens[-1] < MAX_TOKENS, f"row of {lens[-1]} tokens does not fit max_length {MAX_TOKENS}"
        out.update({"min_tokens": lens[0], "median_tokens": lens[len(lens) // 2], "mean_tokens": round(statistics.mean(lens), 1), "max_tokens": lens[-1],
                    "total_tokens": sum(lens), "overflow_6144": 0})
    return out


def build(out_dir: Path) -> dict[str, Any]:
    forbidden = load_forbidden_hashes(PKG_NG)
    avoid = set(forbidden) | b5.eval_structure_keys()
    count = token_counter()

    r4_norm: list[dict[str, Any]] = []
    r4_dstport_normalized = 0
    for row in read_jsonl(R4_DIR / "sft_r4.jsonl"):
        fixed_row, n_fixed = normalize_row_acl_ports(row)
        r4_dstport_normalized += n_fixed
        r4_norm.append(fixed_row)
    r4_rows, r4_dups_dropped = deduplicate_rows(r4_norm)
    r4_tasks = read_jsonl(R4_DIR / "tasks_r4.jsonl")
    r5_tasks = {t["task_id"]: t for t in read_jsonl(R5_DIR / "tasks_r5.jsonl")}
    r5_rows = pick_r5_rows(r5_tasks)
    r1_tasks, r1_extra = build_r1_tasks(avoid)
    for t in r1_tasks:
        assert t["prompt_hash"] not in forbidden, f"translated Round-1 prompt still in a frozen split: {t['task_id']}"
        assert verify_completion(t["gold_completion"], t)["passed"], f"translated gold fails: {t['task_id']}"
        assert count(t["prompt"]) + count([{"content": t["gold_completion"]}]) < MAX_TOKENS

    anchors = [r for r in r4_rows if r["source"] == "anchor"]
    policy = by_family_round_robin([r for r in r4_rows if r["source"] != "anchor"] + r5_rows + [policy_row(t, "round1_sub") for t in r1_tasks])
    rng = random.Random(SEEDS["shuffle"])
    rng.shuffle(anchors)
    rows = list(policy)
    for i, a in enumerate(anchors):
        rows.insert(int((i + 0.5) * len(policy) / len(anchors)) + i, a)
    rows, cross_dups_dropped = deduplicate_rows(rows)
    assert cross_dups_dropped == 0, f"unexpected cross-tier duplicate rows: {cross_dups_dropped}"

    tasks = [*r4_tasks, *(r5_tasks[r["task_id"]] for r in r5_rows), *r1_tasks]
    assert len({t["task_id"] for t in tasks}) == len(tasks)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "sft_r6_curriculum.jsonl", rows)
    write_jsonl(out_dir / "tasks_r6.jsonl", tasks)
    write_jsonl(out_dir / "grpo_prompts_r6.jsonl", read_jsonl(R5_DIR / "grpo_prompts_r5.jsonl"))

    stats = validate_r6_corpus(out_dir / "sft_r6_curriculum.jsonl", out_dir / "tasks_r6.jsonl", forbidden, TOK_PATH)
    assert stats["rows"] == EXPECTED_ROWS, stats
    sft_hashes = {r["prompt_hash"] for r in rows}
    gstats = b5.validate_r5_prompts(out_dir / "grpo_prompts_r6.jsonl", forbidden, sft_hashes)
    eval_keys = b5.eval_structure_keys()
    r4_structure_overlap = sum(structure_key(t["prompt"]) in eval_keys for t in r4_tasks if t["family"] != "math_anchor")
    return {
        "round": "r6",
        "verdict": "built",
        "modal_usd": 0.0,
        "openrouter_usd": 0.0,
        "gpu_hours": 0.0,
        "seeds": SEEDS,
        "dataset": stats,
        "grpo_prompts": gstats,
        "composition": {"r4_rows": len(r4_rows), "r4_duplicates_dropped": r4_dups_dropped, "r4_legacy_dstport_normalized": r4_dstport_normalized, "r4_distinct_prompts": len({r["prompt_hash"] for r in r4_rows}), "r5_rows": len(r5_rows), "per_r5_family": dict(Counter(r["family"] for r in r5_rows)),
                        "round1_rows": len(r1_tasks), "round1_rows_from_unused_generator_draw": r1_extra, "round1_quota": R1_QUOTA, "math_anchors": len(anchors)},
        "r4_tasks_sharing_a_structure_with_eval_or_val": r4_structure_overlap,
        "hygiene": {fn: b5.hygiene_hits((out_dir / fn).read_text(encoding="utf-8")) for fn in ("sft_r6_curriculum.jsonl", "tasks_r6.jsonl", "grpo_prompts_r6.jsonl")},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the ft-nemotron-r6 corpus (0 USD, 0 GPU).")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    receipt = build(args.out_dir)
    (args.out_dir / "build_receipt_r6.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("dataset", "grpo_prompts", "composition", "r4_tasks_sharing_a_structure_with_eval_or_val", "hygiene")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
