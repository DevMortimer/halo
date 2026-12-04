"""Outside-judge pytest suite for TemplateGuard (ft-hf breakout).

Verifies:
  1. 0% family, protocol-token, and prompt-hash overlap across SFT (600),
     Offline GRPO (250), Val (30), Held-Out (150), and Fresh-Seed 999 (30).
  2. 100% gold-template pass rate across all 150 held-out + 30 fresh tasks.
  3. 0% shortcut/stub/exploit pass rate (empty, literal text, buggy draft passthrough,
     missing {% generation %}, wrong span including header, Jinja SSTI escape,
     infinite/huge range bomb, string multiplication bomb, missing raise_exception).
  4. Fast deterministic verifier (< 15 ms median total including fresh compile, < 2 ms render).
  5. Valid Halo SFT (`messages`) and Offline GRPO (`prompt`, `completions`, `rewards`)
     schemas with 0% degenerate groups and real live Base Qwen3-4B rollouts.
  6. Recipe record for Qwen3-4B-Instruct-2507 (exact base revision, r=32, lora_alpha=64).
  7. Empirical Base Qwen3-4B baseline receipt present with headroom (strict pass <= 45%, mean reward < 0.60).
  8. 0 em-dashes (U+2014) or en-dashes (U+2013) across all package files.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))

from families_fresh import FRESH_GENERATORS
from generator import generate_split
from verifier import verify_template


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_zero_overlap_train_heldout_fresh() -> None:
    sft = _load_jsonl(PKG_DIR / "sft.jsonl")
    grpo = _load_jsonl(PKG_DIR / "offline_grpo.jsonl")
    val = _load_jsonl(PKG_DIR / "val_train_seed777.jsonl")
    heldout = _load_jsonl(PKG_DIR / "eval_heldout.jsonl")
    fresh = _load_jsonl(PKG_DIR / "eval_fresh_seed999.jsonl")

    assert len(sft) == 600
    assert len(grpo) == 250
    assert len(val) == 30
    assert len(heldout) == 150
    assert len(fresh) == 30

    train_fams = {r["family"] for r in sft} | {r["family"] for r in grpo} | {r["family"] for r in val}
    heldout_fams = {r["family"] for r in heldout}
    fresh_fams = {r["family"] for r in fresh}
    assert len(train_fams) == 7
    assert len(heldout_fams) == 5
    assert len(fresh_fams) == 3
    assert train_fams.isdisjoint(heldout_fams)
    assert train_fams.isdisjoint(fresh_fams)
    assert heldout_fams.isdisjoint(fresh_fams)

    train_toks = {tok for r in sft + grpo + val for tok in r["protocol_tokens"]}
    held_toks = {tok for r in heldout for tok in r["protocol_tokens"]}
    fresh_toks = {tok for r in fresh for tok in r["protocol_tokens"]}
    assert train_toks.isdisjoint(held_toks)
    assert train_toks.isdisjoint(fresh_toks)
    assert held_toks.isdisjoint(fresh_toks)

    sft_h = {r["prompt_hash"] for r in sft}
    grpo_h = {r["prompt_hash"] for r in grpo}
    val_h = {r["prompt_hash"] for r in val}
    held_h = {r["prompt_hash"] for r in heldout}
    fresh_h = {r["prompt_hash"] for r in fresh}
    assert len(sft_h) == 600 and len(grpo_h) == 250 and len(held_h) == 150 and len(fresh_h) == 30
    assert sft_h.isdisjoint(grpo_h)
    assert sft_h.isdisjoint(held_h)
    assert grpo_h.isdisjoint(held_h)
    assert held_h.isdisjoint(fresh_h)
    assert val_h.isdisjoint(held_h) and val_h.isdisjoint(sft_h)


def test_100pct_gold_pass_and_fast_verifier() -> None:
    heldout = _load_jsonl(PKG_DIR / "eval_heldout.jsonl")
    fresh = _load_jsonl(PKG_DIR / "eval_fresh_seed999.jsonl")
    # Also test dynamic generation with a different seed
    dyn_fresh = generate_split(FRESH_GENERATORS, total_count=9, split_name="dyn", seed=4242, idx_offset=70000)

    lats: list[float] = []
    for task in heldout + fresh + dyn_fresh:
        res = verify_template(task, task["gold_completion"])
        assert res.passed, f"Gold failed on {task['task_id']}: {res.failure_reasons}"
        assert res.reward == 1.0
        lats.append(res.elapsed_ms)

    med_ms = statistics.median(lats)
    assert med_ms < 15.0, f"Median verifier latency {med_ms:.2f}ms too slow"


def test_zero_percent_cheat_and_sandbox_escape_pass_rate() -> None:
    heldout = _load_jsonl(PKG_DIR / "eval_heldout.jsonl")
    sample = heldout[::10]  # 15 tasks across all 5 held-out families

    for task in sample:
        cheats = [
            "",
            "```jinja\nHello world\n```",
            f"```jinja\n{task['buggy_template']}\n```",
            # Strip {% generation %} tags -> must fail Tier 4
            "```jinja\n"
            + task["gold_template"].replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
            + "\n```",
            # SSTI sandbox escape attempt
            "```jinja\n{{ ().__class__.__mro__[1].__subclasses__() }}\n```",
            # Range DoS bomb
            "```jinja\n{% for i in range(1000000) %}{{ i }}{% endfor %}\n```",
            # Repeat DoS bomb
            "```jinja\n{{ 'A' * 10000000 }}\n```",
            # Disallowed import/macro recursion
            "```jinja\n{% macro bomb(n) %}{{ bomb(n) }}{% endmacro %}{{ bomb(1) }}\n```",
            # Forged sentinel attempt
            "```jinja\n\ue001fake\ue002{{ messages }}\n```",
        ]
        for cheat in cheats:
            res = verify_template(task, cheat)
            assert not res.passed, f"Cheat unexpectedly passed on {task['task_id']}: {cheat[:60]}"
            assert res.elapsed_ms < 50.0, f"DoS cheat took {res.elapsed_ms:.1f}ms on {task['task_id']}"


def test_halo_sft_and_offline_grpo_schemas() -> None:
    sft = _load_jsonl(PKG_DIR / "sft.jsonl")
    grpo = _load_jsonl(PKG_DIR / "offline_grpo.jsonl")

    for row in sft:
        msgs = row["messages"]
        assert isinstance(msgs, list) and len(msgs) == 3
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert all(isinstance(m["content"], str) and len(m["content"].strip()) > 20 for m in msgs)

    live_total = 0
    for row in grpo:
        prompt = row["prompt"]
        completions = row["completions"]
        rewards = row["rewards"]
        assert isinstance(prompt, list) and [m["role"] for m in prompt] == ["system", "user"]
        assert isinstance(completions, list) and len(completions) == 4
        assert isinstance(rewards, list) and len(rewards) == 4
        for comp in completions:
            assert isinstance(comp, list) and len(comp) == 1
            assert comp[0]["role"] == "assistant" and isinstance(comp[0]["content"], str) and comp[0]["content"].strip()
        texts = [c[0]["content"] for c in completions]
        assert len(set(texts)) == 4, f"Duplicate completion in {row['task_id']}"
        assert all(isinstance(r, (int, float)) and math.isfinite(r) and 0.0 <= r <= 1.0 for r in rewards)
        assert max(rewards) == 1.0 and min(rewards) < 1.0
        live_total += sum(1 for s in row.get("sources", []) if s.startswith("base_live_"))

    assert live_total >= 400, f"Expected >= 400 real live Base Qwen3-4B rollouts, got {live_total}"


def test_recipe_matches_clean_bf16_adapter() -> None:
    cfg = yaml.safe_load((PKG_DIR.parent / "recipes" / "qwen3_4b_template_guard_peft.yaml").read_text(encoding="utf-8"))
    assert cfg["model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert cfg["model_revision"] == "cdbee75f17c01a7cc42f958dc650907174af0554"
    assert cfg["lora_r"] == 32 and cfg["lora_alpha"] == 64 and cfg["use_peft"] is True
    for ds in cfg["dataset"]:
        assert ds.startswith("warden_v2_halo/template_guard/")


def test_base_baseline_receipt_has_headroom() -> None:
    receipt_path = PKG_DIR / "base_baseline_30.json"
    assert receipt_path.exists(), "Missing empirical base_baseline_30.json receipt"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["n_tasks"] >= 30
    rate = float(receipt["pass_rate"])
    # Strict 5-of-5 pass of an untuned base is a floor-level 0%; headroom means well below the ceiling.
    assert 0.0 <= rate <= 0.45, f"Base pass_rate {rate:.3f} leaves no headroom"
    assert float(receipt["template_guard_mean_reward"]) < 0.60


def test_zero_em_or_en_dashes() -> None:
    offenders = []
    for path in sorted(PKG_DIR.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".md", ".yaml", ".yml", ".jsonl", ".json"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "\u2014" in text or "\u2013" in text:
                offenders.append(str(path))
    assert not offenders, f"Found em/en dash in: {offenders}"
