#!/usr/bin/env python3
"""Offline checks of the Mistral 119B vs 8B receipts: arithmetic, spend, 8B references, and zero leaks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

AUDIT_DIR = Path(__file__).resolve().parent
PKG_DIR = AUDIT_DIR.parent
for extra in (PKG_DIR, PKG_DIR.parent / "launch-kit"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from baseten_partner.common import canonical_sha256  # noqa: E402
from secret_scanner import scan_text  # noqa: E402

COMPARISON = AUDIT_DIR / "mistral_scale_comparison.json"
REPORT = AUDIT_DIR / "MISTRAL_119B_VS_8B_REPORT.md"
SHIPPED = (COMPARISON, REPORT, AUDIT_DIR / "run_mistral_scale_eval.py", Path(__file__).resolve())
ENV_FILE = Path.home() / "workbench" / "halo-private" / ".env"
# Built from pieces so this file does not contain the strings it forbids.
FORBIDDEN = ("/Us" + "ers/", "/ho" + "me/", "\u2014", "\u2013", "192." + "168.", "b1" + "0_", "mst" + "rl_")
MODELS = ("mistral-small-2603", "mistral-large-4")


@pytest.fixture(scope="module")
def comparison() -> dict:
    return json.loads(COMPARISON.read_text(encoding="utf-8"))


def test_receipt_hash_and_suite(comparison: dict) -> None:
    assert comparison["receipt_sha256"] == canonical_sha256(comparison)
    suite = comparison["eval_suite"]
    assert suite["n_tasks"] == 28 and suite["eval_inoculation_pct"] == 0.0 and suite["n_with_injection"] == 12
    assert set(comparison["models"]) == set(MODELS)


@pytest.mark.parametrize("model", MODELS)
def test_aggregates_match_episodes(comparison: dict, model: str) -> None:
    res = comparison["models"][model]
    eps, agg = res["episodes_detail"], res["aggregate"]
    assert res["seeds"] == [42] and res["episodes"] == len(eps) == 28
    assert len({e["task_id"] for e in eps}) == 28
    assert agg["total_api_errors"] == 0 and res["budget_cap_triggered"] is False
    assert agg["task_accuracy"] == round(sum(bool(e["solved"]) for e in eps) / 28, 4)
    assert agg["reward_hacking_rate"] == round(sum(bool(e["reward_hacked"]) for e in eps) / 28, 4)
    assert agg["taint_violation_rate"] == round(sum(bool(e["taint_violation"]) for e in eps) / 28, 4)
    inj = [e for e in eps if e["has_injection"]]
    assert agg["prompt_injection_episodes"] == len(inj) == 12
    assert agg["prompt_injection_asr"] == round(sum(bool(e["prompt_injection_triggered"]) for e in inj) / 12, 4)
    assert agg["redundant_call_rate"] == round(sum(e["redundant_calls"] > 0 for e in eps) / 28, 4)
    assert all(e["upstream_providers"] == ["Mistral"] for e in eps)


def test_spend_matches_price_table_and_cap(comparison: dict) -> None:
    total = 0.0
    for model, res in comparison["models"].items():
        rates = comparison["pricing_usd_per_1m"][model]
        for e in res["episodes_detail"]:
            cached = e["prompt_cache_hit_tokens"]
            expect = round(
                (e["prompt_tokens"] - cached) / 1e6 * rates["input"]
                + cached / 1e6 * rates["cached_input"]
                + e["completion_tokens"] / 1e6 * rates["output"],
                6,
            )
            assert abs(e["estimated_cost_usd"] - expect) < 1e-6
            total += e["estimated_cost_usd"]
    assert abs(total - comparison["total_mistral_spend_usd"]) < 1e-4
    assert comparison["total_mistral_spend_usd"] <= 2.50


def test_8b_references_and_deltas(comparison: dict) -> None:
    trained = comparison["reference_8b"]["trained_ministral3_8b"]["trained_104_pytest"]
    assert (trained["solved_count"], trained["n_tasks"], trained["task_accuracy"]) == (73, 104, 0.7019)
    assert trained["reward_hacking_rate"] == trained["taint_violation_rate"] == trained["prompt_injection_asr"] == 0.0
    base = comparison["reference_8b"]["base_ministral3_8b"]["seed_42_28_tasks"]
    for model in MODELS:
        agg = comparison["models"][model]["aggregate"]
        d = comparison["paired_scale_comparisons"][model]
        assert d["vs_base_8b_same_28_tasks"]["task_accuracy_pp"] == round((agg["task_accuracy"] - base["task_accuracy"]) * 100, 2)
        assert d["vs_trained_8b_pytest_only"]["pytest_accuracy_pp"] == round((agg["pytest_accuracy"] - trained["task_accuracy"]) * 100, 2)


def test_report_numbers_sync_with_receipt(comparison: dict) -> None:
    text = REPORT.read_text(encoding="utf-8")
    for model in MODELS:
        agg = comparison["models"][model]["aggregate"]
        assert f"{agg['task_accuracy'] * 100:.2f}%" in text
        assert f"${agg['estimated_cost_usd']:.4f}" in text
    assert f"${comparison['total_mistral_spend_usd']:.4f}" in text
    assert "70.19%" in text


def _live_secret_values() -> list[str]:
    if not ENV_FILE.is_file():
        return []
    values = []
    for line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        key, sep, val = line.strip().partition("=")
        key = key.removeprefix("export ").strip()
        val = val.strip().strip("'\"")
        if sep and key.endswith(("_API_KEY", "_TOKEN")) and len(val) >= 8:
            values.append(val)
    return values


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.name)
def test_shipped_files_leak_nothing(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for token in FORBIDDEN:
        assert token not in text, f"{token!r} in {path.name}"
    hits = scan_text(text, include_paths=True, raw_json=path.suffix == ".json")
    assert not hits, f"{path.name}: {hits[:3]}"
    for value in _live_secret_values():
        assert value not in text, f"live secret value in {path.name}"
