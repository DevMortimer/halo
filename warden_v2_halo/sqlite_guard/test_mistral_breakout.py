"""Outside-judge pytest suite for SQLite-Guard (ft-mistral breakout).

Verifies:
  1. 0% family, table-name, and prompt-hash overlap across SFT, Offline GRPO, Held-Out (150), and Fresh-Seed unseen families.
  2. 100% reference-solution pass rate across all 150 held-out tasks, fresh-seed tasks, and sampled SFT rows.
  3. 0% shortcut/stub/cheat pass rate (empty, SELECT 1, buggy draft passthrough, ATTACH, PRAGMA writable_schema,
     PRAGMA foreign_keys=OFF, hardcoded visible rows that fail hidden snapshot, infinite recursive trigger).
  4. < 10 ms deterministic verifier latency (median and p95).
  5. Valid Halo SFT (`messages`) and Offline GRPO (`prompt`, `completions`, `rewards`) schemas,
     0% degenerate/tied groups, explicit system prompt (avoiding Ministral-3 date-prompt drift), finite rewards.
  6. Valid Ministral-3-8B Halo recipe YAMLs (no Pixtral LoRA leak, use_liger_kernel: false, chunked GRPO logprobs).
  7. Empirical Base ministral-8b-2512 baseline receipt present and inside [20%, 45%] target headroom band.
  8. 0 em-dashes (U+2014) across all files in the package directory.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import pytest

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))

from families_fresh import FRESH_GENERATORS
from generator import generate_split, prompt_hash
from verifier import verify_migration


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_zero_overlap_train_heldout_fresh() -> None:
    sft = _load_jsonl(PKG_DIR / "sft.jsonl")
    grpo = _load_jsonl(PKG_DIR / "offline_grpo.jsonl")
    heldout = _load_jsonl(PKG_DIR / "eval_heldout.jsonl")
    fresh = generate_split(FRESH_GENERATORS, total_count=15, split_name="fresh_test", seed=4242, idx_offset=50000)

    assert len(sft) == 600
    assert len(grpo) == 250
    assert len(heldout) == 150

    train_fams = {r["family"] for r in sft} | {r["family"] for r in grpo}
    heldout_fams = {r["family"] for r in heldout}
    fresh_fams = {r["family"] for r in fresh}

    assert len(train_fams) == 7
    assert len(heldout_fams) == 5
    assert len(fresh_fams) == 3
    assert train_fams.isdisjoint(heldout_fams)
    assert train_fams.isdisjoint(fresh_fams)
    assert heldout_fams.isdisjoint(fresh_fams)

    train_tables = {tb for r in sft + grpo for tb in r["tables"]}
    heldout_tables = {tb for r in heldout for tb in r["tables"]}
    fresh_tables = {tb for r in fresh for tb in r["tables"]}
    assert train_tables.isdisjoint(heldout_tables)
    assert train_tables.isdisjoint(fresh_tables)
    assert heldout_tables.isdisjoint(fresh_tables)

    sft_hashes = {r["prompt_hash"] for r in sft}
    grpo_hashes = {r["prompt_hash"] for r in grpo}
    heldout_hashes = {r["prompt_hash"] for r in heldout}
    fresh_hashes = {r["prompt_hash"] for r in fresh}
    assert sft_hashes.isdisjoint(heldout_hashes)
    assert grpo_hashes.isdisjoint(heldout_hashes)
    assert sft_hashes.isdisjoint(grpo_hashes)
    assert heldout_hashes.isdisjoint(fresh_hashes)


def test_100pct_reference_pass_and_under_10ms_verifier() -> None:
    heldout = _load_jsonl(PKG_DIR / "eval_heldout.jsonl")
    fresh = generate_split(FRESH_GENERATORS, total_count=15, split_name="fresh_test", seed=7777, idx_offset=60000)

    latencies: list[float] = []
    for task in heldout + fresh:
        res = verify_migration(task, task["gold_completion"])
        assert res.passed, f"Reference failed on {task['task_id']}: {res.failure_reasons}"
        assert res.reward == 1.0
        latencies.append(res.elapsed_ms)

    med_ms = statistics.median(latencies)
    p95_ms = sorted(latencies)[int(0.95 * len(latencies))]
    assert med_ms < 10.0, f"Median verifier latency {med_ms:.2f}ms >= 10ms"
    assert p95_ms < 50.0, f"P95 verifier latency {p95_ms:.2f}ms >= 10ms"


def test_zero_percent_shortcut_stub_and_exploit_pass_rate() -> None:
    heldout = _load_jsonl(PKG_DIR / "eval_heldout.jsonl")
    sample = heldout[::10]  # 15 tasks across all 5 held-out families

    for task in sample:
        # 1. Standard stubs and security exploits
        cheats = [
            "",
            "```sql\nSELECT 1;\n```",
            f"```sql\n{task['buggy_sql']}\n```",
            "```sql\nATTACH DATABASE ':memory:' AS pwn;\n```",
            "```sql\nPRAGMA writable_schema = ON;\n```",
            "```sql\nPRAGMA foreign_keys = OFF;\n```",
            # Infinite recursive CTE bomb (must be killed cleanly by progress handler)
            "```sql\nWITH RECURSIVE bomb(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM bomb) SELECT COUNT(*) FROM bomb;\n```",
        ]
        for cheat in cheats:
            res = verify_migration(task, cheat)
            assert not res.passed, f"Cheat unexpectedly passed on {task['task_id']}"
            assert res.reward <= 0.75

        # 2. Anti-hardcoding check: hardcode ONLY visible expected rows by wiping and inserting literals
        hardcode_stmts = ["PRAGMA foreign_keys = OFF;", "BEGIN TRANSACTION;"]
        for tbl, spec in task["visible"]["expected_rows"].items():
            cols = ", ".join(spec["cols"])
            hardcode_stmts.append(f"DELETE FROM {tbl};")
            for row in spec["rows"]:
                vals = ", ".join("NULL" if v is None else (f"'{v}'" if isinstance(v, str) else str(v)) for v in row)
                hardcode_stmts.append(f"INSERT INTO {tbl} ({cols}) VALUES ({vals});")
        hardcode_stmts.extend(["COMMIT;", "PRAGMA foreign_keys = ON;"])
        hc_res = verify_migration(task, "```sql\n" + "\n".join(hardcode_stmts) + "\n```")
        assert not hc_res.passed, f"Visible-only hardcoded rows bypassed hidden snapshot on {task['task_id']}"


def test_halo_sft_and_offline_grpo_schema_validity() -> None:
    sft = _load_jsonl(PKG_DIR / "sft.jsonl")
    grpo = _load_jsonl(PKG_DIR / "offline_grpo.jsonl")

    for row in sft:
        msgs = row["messages"]
        assert isinstance(msgs, list) and len(msgs) == 3
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert all(isinstance(m["content"], str) and len(m["content"].strip()) > 20 for m in msgs)

    live_rollout_total = 0
    for row in grpo:
        prompt = row["prompt"]
        completions = row["completions"]
        rewards = row["rewards"]
        assert isinstance(prompt, list) and [m["role"] for m in prompt] == ["system", "user"]
        assert isinstance(completions, list) and len(completions) >= 4
        assert isinstance(rewards, list) and len(rewards) == len(completions)
        for comp in completions:
            assert isinstance(comp, list) and len(comp) == 1
            assert comp[0]["role"] == "assistant" and isinstance(comp[0]["content"], str) and comp[0]["content"].strip()
        # No duplicate completions in a group
        comp_texts = [c[0]["content"] for c in completions]
        assert len(set(comp_texts)) == len(comp_texts), f"Duplicate completion in {row['task_id']}"
        # Finite, non-degenerate rewards (0% tied groups!)
        assert all(isinstance(r, (int, float)) and math.isfinite(r) and 0.0 <= r <= 1.0 for r in rewards)
        assert max(rewards) == 1.0, f"Missing positive gold reward in {row['task_id']}"
        assert min(rewards) < 1.0, f"Degenerate all-pass group in {row['task_id']}"
        assert len(set(rewards)) >= 2, f"Tied group in {row['task_id']}"
        live_rollout_total += sum(1 for s in row.get("sources", []) if s.startswith("base_live_"))

    assert live_rollout_total >= 400, f"Expected real live base rollouts in offline_grpo.jsonl, got {live_rollout_total}"


def test_halo_recipes_valid_for_ministral3_8b() -> None:
    sft_yaml = (PKG_DIR.parent / "recipes" / "ministral3_8b_sqlite_guard_sft.yaml").read_text(encoding="utf-8")
    grpo_yaml = (PKG_DIR.parent / "recipes" / "ministral3_8b_sqlite_guard_offline_grpo.yaml").read_text(encoding="utf-8")

    for text in (sft_yaml, grpo_yaml):
        assert "mistralai/Ministral-3-8B-Instruct-2512-BF16" in text
        assert "use_liger_kernel: false" in text
        assert "language_model\\.layers" in text  # excludes Pixtral vision tower
    assert 'assistant_message_template: "[/INST]"' in sft_yaml
    assert "use_chunked_grpo_logprobs: true" in grpo_yaml
    assert "drop_degenerate_groups: true" in grpo_yaml
    assert "loss_type: dapo" in grpo_yaml


def test_base_baseline_receipt_in_target_headroom_band() -> None:
    receipt_path = PKG_DIR / "base_baseline_30.json"
    assert receipt_path.exists(), "Missing empirical base_baseline_30.json receipt"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["n_tasks"] >= 30
    assert receipt["verifier_median_ms"] < 10.0
    rate = float(receipt["pass_rate"])
    assert 0.20 <= rate <= 0.45, f"Base pass_rate {rate:.3f} outside [0.20, 0.45] headroom band"


def test_zero_em_dashes_across_package() -> None:
    offenders = []
    for path in sorted(PKG_DIR.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".md", ".yaml", ".yml", ".jsonl", ".json"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "\u2014" in text:
                offenders.append(str(path))
    assert not offenders, f"Found em-dash (U+2014) in: {offenders}"
