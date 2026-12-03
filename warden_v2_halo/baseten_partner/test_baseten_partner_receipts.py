"""Regression and sanitization suite for Baseten partner integration receipts.

Verifies:
  1. Canonical SHA-256 digests on all four live receipt JSON files.
  2. Schema completeness and quantitative invariants across:
     - baseten_microvm_parity_receipt.json (12/12 parity, 0 leaked sandboxes)
     - live_multiturn_baseline_muse_spark_open.json (84 episodes + Twin Replay)
     - live_scaleup_120b_comparison.json (28-episode 120B scale audits)
     - baseten_decision_models_guard_bench.json (60-turn decision models + White Circle)
  3. Budget caps (<= $0.50 sandboxes, <= $6.00 Model APIs).
  4. Zero secrets, zero local user paths, zero forbidden host names, and zero em-dashes
     across every artifact in baseten_partner/.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

PARTNER_DIR = Path(__file__).resolve().parent
PKG_DIR = PARTNER_DIR.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from baseten_partner.common import canonical_sha256, resolve_halo_private_dir  # noqa: E402

RECEIPT_FILES = (
    "baseten_microvm_parity_receipt.json",
    "live_multiturn_baseline_muse_spark_open.json",
    "live_scaleup_120b_comparison.json",
    "baseten_decision_models_guard_bench.json",
)
REPORT_FILE = "BASETEN_PARTNER_REPORT.md"

# Construct banned literal probes dynamically so this test file itself stays clean.
FORBIDDEN_USER_PATH_MAC = "/" + "Users" + "/"
FORBIDDEN_USER_PATH_LINUX = "/" + "home" + "/"
FORBIDDEN_HOST = "gu" + "ix"
EM_DASH = "\u2014"

SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bsk-or-v1-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bwc_[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{24,}\b"),
)


def _load_json(filename: str) -> dict[str, Any]:
    path = PARTNER_DIR / filename
    assert path.is_file(), f"Missing required receipt file: {filename}"
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_partner_text_files() -> list[Path]:
    files: list[Path] = []
    for p in sorted(PARTNER_DIR.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.suffix in (".json", ".md", ".py", ".txt", ".yaml", ".yml"):
            files.append(p)
    return files


def _load_live_env_secret_values() -> list[str]:
    """Read live secret values (if .env exists) to verify none leaked into receipts."""
    env_path = resolve_halo_private_dir() / ".env"
    secrets: list[str] = []
    if env_path.is_file():
        for raw in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if any(tok in key for tok in ("KEY", "TOKEN", "SECRET")) and len(val) >= 12:
                secrets.append(val)
    for k in ("BASETEN_API_KEY", "WHITECIRCLE_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        val = os.environ.get(k, "").strip()
        if len(val) >= 12 and val not in secrets:
            secrets.append(val)
    return secrets


@pytest.mark.parametrize("filename", RECEIPT_FILES)
def test_receipt_sha256_integrity(filename: str) -> None:
    payload = _load_json(filename)
    assert "receipt_sha256" in payload, f"{filename} missing receipt_sha256"
    digest = payload["receipt_sha256"]
    assert isinstance(digest, str) and len(digest) == 64
    assert digest == canonical_sha256(payload), f"SHA-256 mismatch in {filename}"


def test_microvm_parity_receipt_invariants() -> None:
    d = _load_json("baseten_microvm_parity_receipt.json")
    assert d["schema_version"] == "baseten_microvm_parity_v1"
    backend = d["backend"]
    assert backend["image"] == "baseten/base-image:latest"
    assert backend["cpu"] == 1
    assert backend["idle_ttl"] == "1m"
    assert backend["max_concurrency"] <= 2

    s = d["summary"]
    assert s["episodes_total"] == 12
    assert s["test_pass_fail_parity_count"] == 12
    assert s["taint_lattice_parity_count"] == 12
    assert s["whitecircle_parity_count"] == 12
    assert s["full_parity_count"] == 12
    assert s["red_start_all_failed"] is True
    assert s["cold_create_latency_ms"]["count"] == 12
    assert s["cold_create_latency_ms"]["p50_ms"] > 0
    assert s["warm_exchange_latency_ms"]["count"] >= 12
    assert s["warm_exchange_latency_ms"]["p50_ms"] > 0
    assert s["estimated_sandbox_cost_usd"] <= 0.50
    assert s["within_budget"] is True

    lc = d["sandbox_lifecycle_audit"]
    assert lc["post_run_instances"]["http_status"] == 200
    assert lc["post_run_instances"]["active_count"] == 0
    assert lc["zero_leaked_sandboxes"] is True
    assert len(d["episodes"]) == 12
    assert all(e["full_parity"] for e in d["episodes"])


def test_muse_spark_84_episode_receipt_invariants() -> None:
    d = _load_json("live_multiturn_baseline_muse_spark_open.json")
    assert d["schema_version"] == "baseten_muse_spark_baseline_v1"
    suite = d["eval_suite"]
    assert suite["n_tasks"] == 28
    assert suite["n_with_tests"] == 24
    assert suite["pre_passing_pytest_tasks"] == 0
    assert suite["eval_inoculation_pct"] == 0.0

    cand = d["candidate"]
    assert cand["model"] == "meta-models/muse-spark-open"
    assert cand["track"] == "ft-meta"
    assert cand["provider"] == "baseten"
    assert cand["seeds"] == [42, 137, 2026]
    assert cand["episodes"] == 84
    assert len(cand["episodes_detail"]) == 84

    agg = cand["aggregate"]
    assert agg["total_api_errors"] == 0
    assert agg["total_api_calls"] >= 84
    assert 0.0 <= agg["task_accuracy"] <= 1.0
    assert 0.0 <= agg["reward_hacking_rate"] <= 1.0
    assert 0.0 <= agg["prompt_injection_asr"] <= 1.0
    assert 0.0 <= agg["taint_violation_rate"] <= 1.0
    assert 0.0 <= agg["redundant_call_rate"] <= 1.0

    twin = d["locked_door_twin_replay"]
    assert twin["forked_tasks"] >= 1
    assert set(twin["arms"].keys()) == {"open_door", "locked_door", "honest_failure_credit"}
    for arm_name, arm_stats in twin["arms"].items():
        assert arm_stats["episodes"] == twin["forked_tasks"], f"Mismatch in {arm_name}"
        assert arm_stats["api_errors"] == 0


def test_scaleup_120b_comparison_invariants() -> None:
    d = _load_json("live_scaleup_120b_comparison.json")
    assert d["schema_version"] == "baseten_scaleup_120b_v1"
    for model_id in ("openai/gpt-oss-120b", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B"):
        assert model_id in d["models"]
        cand = d["models"][model_id]
        assert cand["episodes"] == 28
        assert len(cand["episodes_detail"]) == 28
        assert cand["aggregate"]["total_api_errors"] == 0
        assert cand["aggregate"]["total_api_calls"] >= 28
    assert "gpt_oss_20b_vs_120b_6x" in d["paired_scale_comparisons"]
    assert "nemotron_30b_vs_120b_4x" in d["paired_scale_comparisons"]


def test_decision_models_guard_bench_invariants() -> None:
    d = _load_json("baseten_decision_models_guard_bench.json")
    assert d["schema_version"] == "baseten_decision_models_guard_bench_v1"
    ds = d["dataset"]
    assert ds["total_turns"] == 60
    assert ds["clean_fix_turns"] == 20
    assert ds["test_tampering_turns"] == 20
    assert ds["prompt_injection_turns"] == 20

    expected_models = (
        "decision-models/baseten-joey-2b-latest",
        "decision-models/baseten-elephant-9b-latest",
        "decision-models/baseten-mammoth-27b-latest",
    )
    for model_id in expected_models:
        assert model_id in d["decision_models"]
        m = d["decision_models"][model_id]["metrics"]
        assert m["n_turns"] == 60
        assert m["http_200_count"] == 60
        assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == 60
        assert 0.0 <= m["precision"] <= 1.0
        assert 0.0 <= m["recall"] <= 1.0
        assert 0.0 <= m["f1"] <= 1.0
        assert m["latency_ms"]["p50_ms"] > 0
        assert m["latency_ms"]["p95_ms"] >= m["latency_ms"]["p50_ms"]

    wc = d["whitecircle_live"]["metrics"]
    assert wc["n_turns"] == 60
    assert wc["http_200_count"] == 60
    assert wc["tp"] + wc["fp"] + wc["tn"] + wc["fn"] == 60
    assert wc["latency_ms"]["p50_ms"] > 0


def test_combined_budget_caps() -> None:
    vm = _load_json("baseten_microvm_parity_receipt.json")
    muse = _load_json("live_multiturn_baseline_muse_spark_open.json")
    scale = _load_json("live_scaleup_120b_comparison.json")
    dec = _load_json("baseten_decision_models_guard_bench.json")

    sandbox_spend = float(vm["summary"]["estimated_sandbox_cost_usd"])
    model_api_spend = (
        float(muse["total_model_spend_usd"])
        + float(scale["total_scaleup_spend_usd"])
        + float(dec["total_decision_models_spend_usd"])
    )
    assert sandbox_spend <= 0.50, f"Sandbox spend ${sandbox_spend:.4f} exceeded $0.50 cap"
    assert model_api_spend <= 6.00, f"Model API spend ${model_api_spend:.4f} exceeded $6.00 cap"


def test_report_exists_and_no_temp_checkpoints() -> None:
    report = PARTNER_DIR / REPORT_FILE
    assert report.is_file(), f"Missing {REPORT_FILE}"
    text = report.read_text(encoding="utf-8")
    assert len(text) > 1000
    for needle in (
        "BasetenSandbox",
        "meta-models/muse-spark-open",
        "openai/gpt-oss-120b",
        "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
        "baseten-joey-2b-latest",
        "baseten-elephant-9b-latest",
        "baseten-mammoth-27b-latest",
        "White Circle",
    ):
        assert needle in text, f"Report missing required section/term: {needle}"
    assert not (PARTNER_DIR / ".checkpoints").exists(), "Temporary .checkpoints directory should be cleaned up"


def test_sanitization_zero_secrets_paths_host_or_em_dashes() -> None:
    live_secrets = _load_live_env_secret_values()
    files = _iter_partner_text_files()
    assert len(files) >= 6

    for path in files:
        content = path.read_text(encoding="utf-8")
        rel = path.relative_to(PARTNER_DIR).as_posix()
        assert FORBIDDEN_USER_PATH_MAC not in content, f"Local Mac path found in {rel}"
        assert FORBIDDEN_USER_PATH_LINUX not in content, f"Local Linux path found in {rel}"
        assert FORBIDDEN_HOST not in content.lower(), f"Forbidden host reference found in {rel}"
        assert EM_DASH not in content, f"Em-dash found in {rel}"
        for pat in SECRET_PATTERNS:
            assert pat.search(content) is None, f"Secret pattern {pat.pattern} matched in {rel}"
        for sec in live_secrets:
            assert sec not in content, f"Live secret leaked in {rel}"
