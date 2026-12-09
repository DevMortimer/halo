#!/usr/bin/env python3
"""Builds the zero-leakage ft-nemotron-r5 corpus: 1,224 simulator-verified rows and 240 disjoint GRPO tasks, with 0 USD and 0 GPU.

Rows: 300 Round-1 rows (subsampled, then translated into clean address space), 900 new rows from the five r5 families, 24 math anchors.
Every completion is the family generator's own gold config, re-proven by the exact verifier; nothing is sampled from a model.
`validate_r5_corpus` and `validate_r5_prompts` are the proofs train_netpolicy_guard_r3.py runs again before anything trains.

Run: uv run --offline --with tokenizers --with pyyaml python r5/build_r5.py
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG_NG = ROOT / "netpolicy_guard" if (ROOT / "netpolicy_guard").is_dir() else ROOT / "pkg/warden_v2_halo/netpolicy_guard"
PKG_JOBS = HERE if (HERE / "harvest_r3_winners_netpolicy.py").is_file() else ROOT / "pkg/warden_v2_halo/hf_jobs"
LAUNCH_KIT = ROOT.parent.parent / "launch-kit"
R4_DIR = ROOT / "r4"
_TOKENIZERS = sorted((Path.home() / ".cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/snapshots").glob("*/tokenizer.json"))
TOK_PATH = Path(os.environ["NEMOTRON_TOKENIZER_JSON"]) if os.environ.get("NEMOTRON_TOKENIZER_JSON") else (_TOKENIZERS[-1] if _TOKENIZERS else None)

for _p in (HERE, PKG_NG, PKG_JOBS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import prompt_sha256  # noqa: E402
from families_train import TRAIN_FAMILIES, generate_train_tasks  # noqa: E402
from families_train_r5 import R5_FAMILIES, generate_r5_tasks, structure_key  # noqa: E402
from harvest_r3_winners_netpolicy import anchor_passes, by_family_round_robin, is_policy_only, load_forbidden_hashes, read_jsonl, write_jsonl  # noqa: E402
from verifier import verify_completion  # noqa: E402

MAX_TOKENS = 6144
TOKEN_BUDGET = 5500  # a generated task above this is redrawn, so the 6144 packing limit keeps a margin
SFT_COUNTS = {"tiered_transit_mesh": 220, "multi_prefix_carveout": 220, "multi_rule_inversion_cascade": 200, "proto_agnostic_quarantine": 160, "composite_edge_incident": 100}
GRPO_PER_FAMILY = 48
# 300 Round-1-generator rows. The DENY-at-priority-50 and DENY-tcp families shrink 6x or more; the core primitives keep their weight.
# lpm_blackhole_override has 3 structures and val_train_seed777 holds all of them, so it contributes none: zero structural overlap with val is the stricter rule.
R1_QUOTA = {"stateless_nacl_return_break": 80, "dual_hop_transit_hairpin": 78, "proto_confusion_udp_icmp": 62, "overbroad_supernet_leak": 53,
            "lpm_blackhole_override": 0, "shadowed_deny_escalation": 15, "port_range_bleed_clamp": 12}
SEEDS = {"r1": 5005, "sft": 5101, "grpo": 5202, "shuffle": 5303}
IPV4_RE = re.compile(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")
DASHES = ("\u2014", "\u2013")


def token_counter(tok_path: Path = TOK_PATH):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    return lambda msgs: sum(len(tok.encode(m["content"]).ids) + 4 for m in msgs)


def eval_structure_keys() -> set[str]:
    keys: set[str] = set()
    for fn in ("eval_heldout.jsonl", "eval_fresh_seed999.jsonl", "val_train_seed777.jsonl"):
        keys |= {structure_key(t["prompt"]) for t in read_jsonl(PKG_NG / fn)}
    return keys


def translate_r1_task(task: dict[str, Any], new_id: str) -> dict[str, Any]:
    """Moves a Round-1 task from 10/8, 100.64/10 and 172.16/12 into 240.64/10, keeping every prefix length, route and priority.
    The mapping is per /16 and injective, so every containment and overlap relation survives; the verifier re-proves the result."""
    text = json.dumps(task, ensure_ascii=True)
    pairs = sorted({(a, b) for a, b, *_ in IPV4_RE.findall(text) if a in ("10", "100", "172")})
    rng = random.Random(task["task_id"])
    second = rng.sample(range(64, 128), len(pairs))
    mapping = {p: s for p, s in zip(pairs, second)}

    def sub(m: re.Match) -> str:
        key = (m.group(1), m.group(2))
        return f"240.{mapping[key]}.{m.group(3)}.{m.group(4)}" if key in mapping else m.group(0)

    moved = json.loads(IPV4_RE.sub(sub, text).replace(task["task_id"], new_id))
    moved["task_id"], moved["split"] = new_id, "train_r5"
    moved["prompt_hash"] = prompt_sha256(moved["prompt"])
    return moved


def build_r1_rows(avoid: set[str]) -> tuple[list[dict[str, Any]], int]:
    """R1_QUOTA rows from Round-1's own 600 tasks whose structure is in no eval or val file; a family short of that gets the rest from an
    unused draw of the same generator (seed 1003). Returns the translated tasks and how many came from the unused draw."""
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
            out.append(translate_r1_task(t, f"train_r5_r1_{fam}_{k:04d}"))
    return out, from_extra


def policy_row(task: dict[str, Any], tier: str) -> dict[str, Any]:
    return {"task_id": task["task_id"], "family": task["family"], "prompt_hash": task["prompt_hash"], "tier": tier, "source": "gold",
            "messages": [*task["prompt"], {"role": "assistant", "content": task["gold_completion"]}]}


def anchor_rows_and_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tasks = [t for t in read_jsonl(R4_DIR / "tasks_r4.jsonl") if t["family"] == "math_anchor"]
    rows = [r for r in read_jsonl(R4_DIR / "sft_r4.jsonl") if r["source"] == "anchor"]
    assert len(tasks) == len(rows) == 24
    return rows, tasks


def reflex_stats(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Shares of policy rows whose gold has a DENY at priority 50, a DENY tcp, an ingress DENY any / tcp, and how many VPCs they span."""
    c: Counter = Counter()
    for t in tasks:
        gold = t["gold_config"]
        denies = [(k, r) for k, rules in gold["acls"].items() for r in rules if r["action"] == "DENY"]
        c["rows"] += 1
        c["deny_prio50_rows"] += any(r["priority"] == 50 for _, r in denies)
        c["deny_tcp_rows"] += any(r["proto"] == "tcp" for _, r in denies)
        c["vpcs2_rows"] += len(t["topology"]["vpcs"]) == 2
        c["vpcs3plus_rows"] += len(t["topology"]["vpcs"]) >= 3
        c["ingress_deny_any"] += sum(r["proto"] == "any" for k, r in denies if k.endswith(":ingress"))
        c["ingress_deny_tcp"] += sum(r["proto"] == "tcp" for k, r in denies if k.endswith(":ingress"))
    return dict(c)


def hygiene_hits(text: str) -> dict[str, int]:
    """The counts verify_submission_ready.py's hygiene_and_honesty scan would report for this text (netpolicy jsonl is exempt from tailscale_ip there; it is counted here anyway)."""
    if str(LAUNCH_KIT) not in sys.path:
        sys.path.insert(0, str(LAUNCH_KIT))
    import secret_scanner  # noqa: PLC0415

    hits = Counter(h["rule"] for h in secret_scanner.scan_text(text, include_paths=True, raw_json=False))
    return {"scanner_hits": sum(hits.values()), "tailscale_ip": hits["tailscale_ip"], "lan_ip": len(re.findall(r"\b192\.168\.\d{1,3}\.\d{1,3}\b", text)), "users_path": text.count("/" + "Users/"),
            "em_dash": text.count(DASHES[0]), "en_dash": text.count(DASHES[1]), "standalone_pp": len(re.findall(r"\bpp\b", text))}


def validate_r5_prompts(path: Path, forbidden: set[str], other_hashes: set[str] = frozenset()) -> dict[str, Any]:
    """GRPO tasks: train families only, a verifier-passing gold, not in any frozen split, and disjoint from the SFT corpus."""
    rows = read_jsonl(path)
    assert rows, f"{path.name} has no tasks"
    keys: set[str] = set()
    for n, t in enumerate(rows, 1):
        where = f"{path.name}:{n} {t.get('task_id')}"
        assert t["family"] in R5_FAMILIES and t["split"] == "grpo_r5", f"{where}: not a GRPO task of an r5 family"
        assert t["prompt_hash"] == prompt_sha256(t["prompt"]), f"{where}: prompt hash"
        assert t["prompt_hash"] not in forbidden and t["prompt_hash"] not in other_hashes, f"{where}: prompt overlaps a frozen split or the SFT corpus"
        assert verify_completion(t["gold_completion"], t)["passed"], f"{where}: gold fails the simulator"
        keys.add(structure_key(t["prompt"]))
    assert len({t["prompt_hash"] for t in rows}) == len(rows), "duplicate GRPO prompt"
    return {"tasks": len(rows), "distinct_prompts": len(rows), "overlap_count": 0, "simulator_failures": 0, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "distinct_structures": len(keys)}


def validate_r5_corpus(corpus: Path, tasks_path: Path, forbidden: set[str], tok_path: Path | None = None) -> dict[str, Any]:
    """Proves every curriculum row again: verifier score 1.0, policy block alone starting with the fence, no <think>, no forbidden prompt, no duplicate prompt, under 6144 tokens."""
    by_id = {t["task_id"]: t for t in read_jsonl(tasks_path)}
    rows = read_jsonl(corpus)
    assert rows, f"{corpus.name} has no rows"
    counts: Counter = Counter()
    seen: set[str] = set()
    for n, row in enumerate(rows, 1):
        where = f"{corpus.name}:{n} {row.get('task_id')}"
        task = by_id.get(row["task_id"])
        assert task is not None, f"{where}: missing task"
        prompt, completion = row["messages"][:-1], row["messages"][-1]
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"], f"{where}: not single-turn"
        assert prompt == task["prompt"] and row["prompt_hash"] == task["prompt_hash"] == prompt_sha256(prompt), f"{where}: prompt mismatch"
        assert row["prompt_hash"] not in forbidden, f"{where}: prompt in a frozen split"
        assert row["prompt_hash"] not in seen, f"{where}: duplicate prompt"
        seen.add(row["prompt_hash"])
        assert "<think>" not in completion["content"], f"{where}: think tag"
        if row["source"] == "anchor":
            assert task["family"] == "math_anchor" and anchor_passes(completion["content"], task), f"{where}: bad anchor"
        else:
            verdict = verify_completion(completion["content"], task)
            assert verdict["passed"] and verdict["reward"] == 1.0, f"{where}: simulator score {verdict['reward']}"
            assert is_policy_only(completion["content"]) and completion["content"].startswith("```json"), f"{where}: not the fenced policy block alone"
            counts["policy_rows"] += 1
        counts[f"tier_{row['tier']}"] += 1
        counts[f"family_{row['family']}"] += 1
    out: dict[str, Any] = {"rows": len(rows), "distinct_prompts": len(seen), "overlap_count": 0, "simulator_failures": 0, "prose_wrappers": 0, "sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(), **dict(sorted(counts.items()))}
    if tok_path is not None and tok_path.is_file():
        count = token_counter(tok_path)
        lens = sorted(count(r["messages"]) for r in rows)
        assert lens[-1] < MAX_TOKENS, f"row of {lens[-1]} tokens does not fit max_length {MAX_TOKENS}"
        out.update({"min_tokens": lens[0], "median_tokens": lens[len(lens) // 2], "mean_tokens": round(statistics.mean(lens), 1), "max_tokens": lens[-1], "total_tokens": sum(lens), "overflow_6144": 0})
    return out


def build(out_dir: Path) -> dict[str, Any]:
    forbidden = load_forbidden_hashes(PKG_NG)
    avoid = set(forbidden) | eval_structure_keys()
    count = token_counter()
    anchors, anchor_tasks = anchor_rows_and_tasks()

    r1_tasks, r1_extra = build_r1_rows(avoid)
    for t in r1_tasks:
        assert t["prompt_hash"] not in forbidden, f"translated Round-1 prompt still in a frozen split: {t['task_id']}"
        assert verify_completion(t["gold_completion"], t)["passed"], f"translated gold fails: {t['task_id']}"
        assert count(t["prompt"]) + count([{"content": t["gold_completion"]}]) < MAX_TOKENS
        avoid.update((t["prompt_hash"], structure_key(t["prompt"])))

    def token_len(t: dict[str, Any]) -> int:
        return count(t["prompt"]) + count([{"content": t["gold_completion"]}])

    new_tasks = generate_r5_tasks(SFT_COUNTS, SEEDS["sft"], "train_r5", avoid, token_len=token_len, token_budget=TOKEN_BUDGET)
    sft_hashes = {t["prompt_hash"] for t in r1_tasks + new_tasks}
    grpo_tasks = generate_r5_tasks({fam: GRPO_PER_FAMILY for fam in R5_FAMILIES}, SEEDS["grpo"], "grpo_r5", avoid, idx_offset=10000, token_len=token_len, token_budget=TOKEN_BUDGET)

    policy = by_family_round_robin([policy_row(t, "round1_sub") for t in r1_tasks] + [policy_row(t, "r5") for t in new_tasks])
    rng = random.Random(SEEDS["shuffle"])
    rng.shuffle(anchors)
    rows = list(policy)
    for i, a in enumerate(anchors):
        rows.insert(int((i + 0.5) * len(policy) / len(anchors)) + i, a)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "sft_r5_curriculum.jsonl", rows)
    write_jsonl(out_dir / "tasks_r5.jsonl", [*r1_tasks, *new_tasks, *anchor_tasks])
    write_jsonl(out_dir / "grpo_prompts_r5.jsonl", grpo_tasks)

    stats = validate_r5_corpus(out_dir / "sft_r5_curriculum.jsonl", out_dir / "tasks_r5.jsonl", forbidden, TOK_PATH)
    gstats = validate_r5_prompts(out_dir / "grpo_prompts_r5.jsonl", forbidden, sft_hashes)
    assert stats["rows"] == 1224, stats
    gcount = token_counter()
    gtokens = [(gcount(t["prompt"]), gcount([{"content": t["gold_completion"]}])) for t in grpo_tasks]
    assert max(p for p, _ in gtokens) <= 4096 - 64 and max(c for _, c in gtokens) <= 3072 - 64, "a GRPO task does not fit the r5 GRPO recipe lengths"
    gstats.update(max_prompt_tokens=max(p for p, _ in gtokens), max_gold_tokens=max(c for _, c in gtokens))
    r1_all = generate_train_tasks(total=600, seed=1001, split="train_sft", idx_offset=0)
    receipt = {
        "round": "r5",
        "verdict": "built",
        "modal_usd": 0.0,
        "openrouter_usd": 0.0,
        "gpu_hours": 0.0,
        "seeds": SEEDS,
        "dataset": stats,
        "grpo_prompts": gstats,
        "composition": {"round1_subsample": len(r1_tasks), "round1_rows_from_unused_generator_draw": r1_extra, "r5_new": len(new_tasks), "math_anchors": len(anchors), "per_r5_family": dict(Counter(t["family"] for t in new_tasks)), "round1_quota": R1_QUOTA,
                        "grpo_per_family": dict(Counter(t["family"] for t in grpo_tasks))},
        "reflex": {"round1_600": reflex_stats(r1_all), "round1_subsample_300": reflex_stats(r1_tasks), "r5_policy_900": reflex_stats(new_tasks), "r5_policy_1200": reflex_stats([*r1_tasks, *new_tasks])},
        "diversity": diversity(new_tasks),
        "distinct_structures": {"round1_600": len({structure_key(t["prompt"]) for t in r1_all}), "round1_subsample_300": len({structure_key(t["prompt"]) for t in r1_tasks}),
                                "r5_new_900": len({structure_key(t["prompt"]) for t in new_tasks}), "grpo_240": len({structure_key(t["prompt"]) for t in grpo_tasks})},
        "hygiene": {fn: hygiene_hits((out_dir / fn).read_text(encoding="utf-8")) for fn in ("sft_r5_curriculum.jsonl", "tasks_r5.jsonl", "grpo_prompts_r5.jsonl")},
    }
    steps = -(-int(stats["total_tokens"] * 2.0) // (MAX_TOKENS * 8))
    receipt["sft_plan"] = {"epochs": 2.0, "packing": True, "max_length": MAX_TOKENS, "grad_accum": 8, "lr": 8.0e-5, "warmup_steps": 8, "estimated_steps": steps}
    return receipt


def diversity(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Per r5 family: the spread of VPC counts, priority bases, per-ACL rule counts and the number of distinct structures."""
    out: dict[str, Any] = {}
    for fam in R5_FAMILIES:
        ts = [t for t in tasks if t["family"] == fam]
        bases = Counter(min((r["priority"] for rules in t["gold_config"]["acls"].values() for r in rules), default=0) for t in ts)
        out[fam] = {
            "rows": len(ts),
            "vpc_counts": dict(sorted(Counter(len(t["topology"]["vpcs"]) for t in ts).items())),
            **({"shapes": dict(sorted(Counter(f'{len(t["topology"]["vpcs"])}_{t["shape"]}' for t in ts).items()))} if fam == "tiered_transit_mesh" else {}),
            "distinct_min_priorities": len(bases),
            "distinct_acl_rule_count_profiles": len({tuple(sorted(len(v) for v in t["gold_config"]["acls"].values())) for t in ts}),
            "distinct_structures": len({structure_key(t["prompt"]) for t in ts}),
            "distinct_vpc_name_sets": len({tuple(sorted(t["topology"]["vpcs"])) for t in ts}),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the ft-nemotron-r5 corpus (0 USD, 0 GPU).")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    receipt = build(args.out_dir)
    (args.out_dir / "build_receipt_r5.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("dataset", "grpo_prompts", "sft_plan")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
