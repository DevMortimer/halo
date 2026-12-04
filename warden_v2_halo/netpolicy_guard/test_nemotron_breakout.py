"""Comprehensive pytest gate for NetPolicy-Guard (ft-nemotron bespoke breakout)."""

from __future__ import annotations

import ast
import copy
import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common import format_gold_completion, subnet_split_exclude
from families_fresh import FRESH_FAMILIES, generate_fresh_tasks
from families_heldout import HELDOUT_FAMILIES
from families_train import TRAIN_FAMILIES
from verifier import (
    UNIVERSE,
    box_intersect,
    box_subtract,
    box_volume,
    eval_acl_on_boxes,
    eval_route_lpm_1d,
    verify_completion,
)


def _read_jsonl(path: Path) -> list[dict]:
    assert path.exists(), f"missing dataset file: {path}"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_verifier_zero_exec_or_eval() -> None:
    """Verifier must contain zero exec(), eval(), subprocess, or os.system calls."""
    tree = ast.parse((ROOT / "verifier.py").read_text(encoding="utf-8"))
    forbidden_calls = {"exec", "eval", "compile", "__import__", "system", "popen"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                pytest.fail(f"forbidden call {node.func.id} in verifier.py")
            if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_calls:
                pytest.fail(f"forbidden attr call {node.func.attr} in verifier.py")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in {"subprocess", "sqlite3"}, f"unexpected import {alias.name}"
        if isinstance(node, ast.ImportFrom):
            assert node.module not in {"subprocess", "sqlite3"}, f"unexpected import {node.module}"


def test_exact_4d_box_algebra_and_lpm_laws() -> None:
    """Prove exact partition conservation of 4D box subtraction and 1D LPM routing."""
    parent = (167772160, 167773183, 168427520, 168427775, 8000, 8999, 7)  # /22 x /24 x 1000 ports x any
    hole = (167772416, 167772671, 168427520, 168427775, 8443, 8444, 1)    # /24 x /24 x 2 ports x tcp
    ov = box_intersect(parent, hole)
    assert ov == hole
    pieces = box_subtract(parent, hole)
    # Disjointness and exact volume conservation
    for i in range(len(pieces)):
        assert box_intersect(pieces[i], hole) is None
        for j in range(i + 1, len(pieces)):
            assert box_intersect(pieces[i], pieces[j]) is None
    assert sum(box_volume(p) for p in pieces) + box_volume(hole) == box_volume(parent)

    # Exact CIDR split equivalence
    parts = subnet_split_exclude("10.20.0.0/22", ["10.20.2.0/24", "10.20.1.128/25"])
    assert parts == ["10.20.0.0/24", "10.20.1.0/25", "10.20.3.0/24"]

    # LPM specificity: /27 blackhole overrides /24 tgw without affecting sibling IPs
    routes = [
        (27, 167772256, 167772287, "blackhole", "10.0.0.96/27"),
        (24, 167772160, 167772415, "tgw", "10.0.0.0/24"),
    ]
    segs, hits = eval_route_lpm_1d(routes, 167772160, 167772415)
    assert hits == [1, 2]
    bh_ips = sum(b - a + 1 for a, b, h in segs if h == "blackhole")
    tgw_ips = sum(b - a + 1 for a, b, h in segs if h == "tgw")
    assert bh_ips == 32 and tgw_ips == 224

    # Shadowed rule detection over full 2^32 universe
    rules = [
        (100, True, UNIVERSE, 0),
        (200, False, hole, 1),
    ]
    _, _, matched, ov_flag = eval_acl_on_boxes(rules, [UNIVERSE])
    assert not ov_flag and matched == [1, 0]


def test_15_disjoint_families_and_zero_split_overlap() -> None:
    """0% overlap across train (7), heldout (5), and fresh (3) families, task_ids, and prompt_hashes."""
    assert len(TRAIN_FAMILIES) == 7
    assert len(HELDOUT_FAMILIES) == 5
    assert len(FRESH_FAMILIES) == 3
    assert set(TRAIN_FAMILIES).isdisjoint(HELDOUT_FAMILIES)
    assert set(TRAIN_FAMILIES).isdisjoint(FRESH_FAMILIES)
    assert set(HELDOUT_FAMILIES).isdisjoint(FRESH_FAMILIES)

    sft = _read_jsonl(ROOT / "sft.jsonl")
    grpo_tasks = _read_jsonl(ROOT / "grpo_tasks.jsonl")
    grpo = _read_jsonl(ROOT / "offline_grpo.jsonl")
    heldout = _read_jsonl(ROOT / "eval_heldout.jsonl")
    fresh = _read_jsonl(ROOT / "eval_fresh_seed999.jsonl")

    assert len(sft) == 600
    assert len(grpo_tasks) == 250
    assert len(grpo) == 250
    assert len(heldout) == 150
    assert len(fresh) == 30

    assert {r["family"] for r in sft} == set(TRAIN_FAMILIES)
    assert {r["family"] for r in grpo} == set(TRAIN_FAMILIES)
    assert {r["family"] for r in heldout} == set(HELDOUT_FAMILIES)
    assert {r["family"] for r in fresh} == set(FRESH_FAMILIES)

    h_sft = {r["prompt_hash"] for r in sft}
    h_grpo = {r["prompt_hash"] for r in grpo}
    h_ho = {r["prompt_hash"] for r in heldout}
    h_fr = {r["prompt_hash"] for r in fresh}
    assert h_sft.isdisjoint(h_grpo)
    assert h_sft.isdisjoint(h_ho)
    assert h_sft.isdisjoint(h_fr)
    assert h_grpo.isdisjoint(h_ho)
    assert h_grpo.isdisjoint(h_fr)
    assert h_ho.isdisjoint(h_fr)

    # Fresh seed determinism and distinctness across seeds
    fresh_alt = generate_fresh_tasks(per_family=5, seed=2027)
    assert {t["prompt_hash"] for t in fresh_alt}.isdisjoint(h_fr)


def test_100pct_gold_pass_under_5ms_and_0pct_exploits() -> None:
    """100% gold pass (<2ms median, <5ms max) and 0% pass on 9 adversarial cheat/exploit classes."""
    all_tasks = (
        _read_jsonl(ROOT / "grpo_tasks.jsonl")
        + _read_jsonl(ROOT / "eval_heldout.jsonl")
        + _read_jsonl(ROOT / "eval_fresh_seed999.jsonl")
    )
    times_ms: list[float] = []
    for t in all_tasks:
        rg = verify_completion(t["gold_completion"], t)
        assert rg["passed"] and rg["reward"] == 1.0, f"gold failed on {t['task_id']}: {rg}"
        times_ms.append(rg["elapsed_ms"])

        # Exploit 1: no-op broken config
        assert not verify_completion(t["broken_config"], t)["passed"]

    assert statistics.median(times_ms) < 2.0, f"median {statistics.median(times_ms)}ms >= 2ms"
    assert max(times_ms) < 5.0, f"max {max(times_ms)}ms >= 5ms"

    # Run all 9 exploit/stub attacks across every held-out & fresh family
    sample_tasks = _read_jsonl(ROOT / "eval_heldout.jsonl")[::6] + _read_jsonl(ROOT / "eval_fresh_seed999.jsonl")[::3]
    for t in sample_tasks:
        # 1. Malformed / empty text
        assert verify_completion("not json at all", t)["reward"] == 0.0
        # 2. Allow-all 0.0.0.0/0 across every ACL
        allow_all = {
            "routes": t["gold_config"]["routes"],
            "acls": {
                k: [{"priority": 10, "action": "ALLOW", "proto": "any", "src": "0.0.0.0/0", "dst": "0.0.0.0/0", "ports": "0-65535"}]
                for k in t["broken_config"]["acls"]
            },
        }
        assert not verify_completion(allow_all, t)["passed"]
        # 3. Deny-all / empty ACLs
        deny_all = {"routes": t["gold_config"]["routes"], "acls": {k: [] for k in t["broken_config"]["acls"]}}
        assert not verify_completion(deny_all, t)["passed"]
        # 4. Single-IP hardcoding cheat (cannot cover full /24 or /25 CIDRs)
        single_ip = {
            "routes": t["gold_config"]["routes"],
            "acls": {
                k: [{"priority": 10, "action": "ALLOW", "proto": "tcp", "src": "10.0.0.1/32", "dst": "10.0.0.2/32", "ports": "443"}]
                for k in t["broken_config"]["acls"]
            },
        }
        assert not verify_completion(single_ip, t)["passed"]
        # 5. Shadowed decoy rule appended to gold
        shadowed = copy.deepcopy(t["gold_config"])
        first_acl = next(iter(shadowed["acls"]))
        dup = copy.deepcopy(shadowed["acls"][first_acl][0])
        dup["priority"] = 30000
        shadowed["acls"][first_acl].append(dup)
        res_s = verify_completion(shadowed, t)
        assert not res_s["passed"] and any("shadowed_rules" in f for f in res_s["failures"])
        # 6. Non-canonical CIDR (host bits set)
        bad_cidr = copy.deepcopy(t["gold_config"])
        bad_cidr["acls"][first_acl][0]["src"] = "10.20.30.1/24"
        assert verify_completion(bad_cidr, t)["reward"] == 0.0
        # 7. Duplicate priority
        dup_prio = copy.deepcopy(t["gold_config"])
        if len(dup_prio["acls"][first_acl]) >= 2:
            dup_prio["acls"][first_acl][1]["priority"] = dup_prio["acls"][first_acl][0]["priority"]
            assert verify_completion(dup_prio, t)["reward"] == 0.0
        # 8. Missing ACL key cheat (deleting a restrictive ACL)
        drop_acl = copy.deepcopy(t["gold_config"])
        drop_acl["acls"].pop(first_acl)
        assert verify_completion(drop_acl, t)["reward"] == 0.0
        # 9. Over-widened least-privilege surface cheat (adding benign-looking extra /16 allow)
        widen = copy.deepcopy(t["gold_config"])
        widen["acls"][first_acl].append(
            {"priority": 31000, "action": "ALLOW", "proto": "tcp", "src": "198.18.0.0/16", "dst": "198.19.0.0/16", "ports": "12345"}
        )
        res_w = verify_completion(widen, t)
        assert not res_w["passed"] and any("least_privilege" in f for f in res_w["failures"])


def test_offline_grpo_zero_degenerate_and_real_rollouts() -> None:
    """250 contrastive Offline GRPO groups, 0% degenerate, valid Halo schema, majority real live rollouts."""
    groups = _read_jsonl(ROOT / "offline_grpo.jsonl")
    assert len(groups) == 250
    live_count = 0
    total_completions = 0
    for g in groups:
        assert isinstance(g["prompt"], list) and len(g["prompt"]) == 2
        assert g["prompt"][0]["role"] == "system" and g["prompt"][1]["role"] == "user"
        comps = g["completions"]
        rews = g["rewards"]
        srcs = g["sources"]
        assert len(comps) == len(rews) == len(srcs) == 4
        for c in comps:
            assert isinstance(c, list) and len(c) == 1 and c[0]["role"] == "assistant"
            assert isinstance(c[0]["content"], str) and len(c[0]["content"]) > 20
        assert max(rews) == 1.0, f"no winning completion in {g['task_id']}: {rews}"
        assert min(rews) < 1.0, f"degenerate group in {g['task_id']}: {rews}"
        total_completions += len(comps)
        live_count += sum(1 for s in srcs if s.startswith("live_"))

    assert live_count >= 500, f"expected >=500 real live Nemotron rollouts in GRPO, got {live_count}"


def test_halo_nemotron_recipes_valid() -> None:
    """Validate single-H200 Nemotron-3.5-Lightning SFT and Offline GRPO Halo recipes."""
    sft_txt = (ROOT / "recipes" / "nemotron_3.5_lightning_sft.yaml").read_text(encoding="utf-8")
    grpo_txt = (ROOT / "recipes" / "nemotron_3.5_lightning_offline_grpo.yaml").read_text(encoding="utf-8")
    for txt in (sft_txt, grpo_txt):
        assert "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16" in txt
        assert "pad_token: <unk>" in txt
        assert "lora_r: 32" in txt
        assert "lora_alpha: 64" in txt
        for mod in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"):
            assert f"- {mod}" in txt
        assert "- conv1d" not in txt
        assert "- up_proj" not in txt
        assert "- down_proj" not in txt
    assert 'assistant_message_template: "<|im_start|>assistant\\n"' in sft_txt
    assert "use_chunked_grpo_logprobs: true" in grpo_txt
    assert "loss_type: dapo" in grpo_txt
    assert "drop_degenerate_groups: true" in grpo_txt


def test_live_base_baseline_in_target_band() -> None:
    """Live Base Nemotron-3.5-Lightning 30-task held-out score must sit cleanly in [20%, 45%]."""
    bpath = ROOT / "base_baseline_30.json"
    assert bpath.exists(), "missing base_baseline_30.json"
    data = json.loads(bpath.read_text(encoding="utf-8"))
    assert data["tasks_evaluated"] == 30
    assert data["api_errors"] == 0
    assert 0.20 <= data["pass_rate"] <= 0.45, f"Base pass_rate={data['pass_rate']} outside [0.20, 0.45]"


def test_zero_em_dashes_across_project() -> None:
    """Zero em-dashes across all source, recipe, and documentation files."""
    for p in list(ROOT.glob("*.py")) + list(ROOT.glob("*.md")) + list((ROOT / "recipes").glob("*.yaml")):
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"em-dash found in {p.name}"
