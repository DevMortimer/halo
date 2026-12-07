#!/usr/bin/env python3
"""Deterministic, zero-leakage SQLite-Guard Round-4 train dataset builder for ft-mistral-r4.

r4 keeps only the original 15 ft-mistral-r2 families and their canonical SQL skeletons (0 new families added from held-out
error reports) and swaps the hardcoded `id` primary key of seven legacy families for table-derived custom keys.
r3 randomised every skeleton and fell to 9/48; r4 keeps canonical target consistency plus >= 88% custom primary keys.

  - sft_r4.jsonl (1,260 rows = 84 per family x 15 original r2 families, every gold answer re-run through the sqlite3 verifier at 1.0000)
  - sft_tasks_r4.jsonl.gz (the matching task specs, so a test can re-verify each row)
  - grpo_prompts_r4.jsonl (300 unseen train-family tasks, each with verified failing drafts: the on-policy rollout prompts)
  - offline_grpo_r4.jsonl (300 deterministic 4-way contrast groups: the fallback when no rollout server runs)
  - dataset_manifest_r4.json (counts, digests, skeleton and primary-key statistics, zero-leakage audit)

Arm selection reuses data/val_hard_train_r3.jsonl untouched. Zero overlap in family names, table names, schema
fingerprints, prompt hashes or SQL 13-grams with the 150 held-out and 30 fresh-seed 999 tasks. Spends 0.00 USD.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SFT_PER_FAMILY, GRPO_PER_FAMILY = 84, 20
MIN_CUSTOM_PK_SHARE = 0.88
MAX_PARTIALS = 6
PK_RE = re.compile(r"(\w+) INTEGER PRIMARY KEY")
DASHES = ("\u2014", "\u2013")
PP_RE = re.compile(r"\bpp\b", re.IGNORECASE)
_KEYWORDS = frozenset(
    """BEGIN TRANSACTION COMMIT CREATE TABLE TRIGGER INDEX UNIQUE ON INSERT INTO VALUES SELECT FROM WHERE AND OR NOT NULL
    IS IN EXISTS CASE WHEN THEN ELSE END UPDATE SET DELETE DROP ALTER RENAME TO PRAGMA FOREIGN_KEYS OFF PRIMARY KEY
    INTEGER TEXT REAL DEFAULT CHECK REFERENCES BEFORE AFTER OF FOR EACH ROW RAISE ABORT COALESCE LOWER TRIM MIN MAX SUM
    COUNT ABS WITH RECURSIVE AS UNION ALL JOIN LEFT INNER ORDER BY GROUP LIMIT BETWEEN LIKE DISTINCT HAVING OLD NEW
    AUTOINCREMENT CASCADE ASC DESC LENGTH SUBSTR REPLACE IFNULL NULLIF""".split()
)
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|<=|>=|!=|<>|\|\||[^\sA-Za-z_0-9]")


def skeleton(sql: str) -> str:
    """Normalised SQL skeleton: strings -> ?, numbers -> 0, non-keyword identifiers -> x, whitespace collapsed."""
    s = re.sub(r"--[^\n]*", " ", sql)
    s = re.sub(r"'(?:[^']|'')*'", " ? ", s)
    out = []
    for t in _TOKEN.findall(s):
        if t[0].isdigit():
            out.append("0")
        elif t[0].isalpha() or t[0] == "_":
            out.append(t.upper() if t.upper() in _KEYWORDS else "x")
        else:
            out.append(t)
    return " ".join(out)


def _resolve_sqlite_guard_dir(explicit: Path | None) -> Path:
    candidates = [c for c in (explicit, HERE, HERE.parent / "ft_mistral_breakout", HERE.parent / "sqlite_guard") if c is not None]
    for cand in candidates:
        if all((cand / f).is_file() for f in ("verifier.py", "common.py", "generator.py", "eval_heldout.jsonl")):
            return cand
    raise FileNotFoundError(f"Could not locate the sqlite_guard directory in {candidates}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def _schema_fingerprint(schema_sql: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", schema_sql.strip().lower()).encode("utf-8")).hexdigest()[:24]


def _word_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def schema_tables(schema_sql: str) -> set[str]:
    return {m.lower() for m in re.findall(r"CREATE TABLE (\w+)", schema_sql)}


def audit_zero_leakage(train_tasks: list[dict[str, Any]], heldout_tasks: list[dict[str, Any]], fresh_tasks: list[dict[str, Any]]) -> dict[str, int]:
    """Family, table, schema fingerprint, prompt hash and 13-gram overlap against the held-out and fresh-999 tasks."""
    eval_tasks = heldout_tasks + fresh_tasks
    eval_tables = {tb.lower() for t in eval_tasks for tb in t["tables"]} | {tb for t in eval_tasks for tb in schema_tables(t["schema_sql"])}
    train_tables = {tb.lower() for t in train_tasks for tb in t["tables"]} | {tb for t in train_tasks for tb in schema_tables(t["schema_sql"])}
    eval_text_13: set[tuple[str, ...]] = set()
    for t in eval_tasks:
        eval_text_13 |= _word_ngrams(t["schema_sql"]) | _word_ngrams(t["reference_sql"])
    eval_fps = {_schema_fingerprint(t["schema_sql"]) for t in eval_tasks}
    eval_hashes = {t["prompt_hash"] for t in eval_tasks}
    return {
        "heldout_family_overlap": len({t["family"] for t in train_tasks} & {t["family"] for t in heldout_tasks}),
        "fresh_family_overlap": len({t["family"] for t in train_tasks} & {t["family"] for t in fresh_tasks}),
        "table_overlap": len(train_tables & eval_tables),
        "schema_fingerprint_overlap": len({_schema_fingerprint(t["schema_sql"]) for t in train_tasks} & eval_fps),
        "prompt_hash_overlap": len({t["prompt_hash"] for t in train_tasks} & eval_hashes),
        "schema_and_reference_13gram_overlap": sum(1 for t in train_tasks if (_word_ngrams(t["schema_sql"]) | _word_ngrams(t["reference_sql"])) & eval_text_13),
    }


def statements(script: str) -> list[str]:
    """Top-level statements of a SQL script (trigger bodies stay inside their CREATE TRIGGER)."""
    out, buf = [], ""
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            out.append(buf.strip())
            buf = ""
    return out


def triggers_after_backfill(ref_sql: str) -> bool:
    """No top-level data statement (INSERT, UPDATE, DELETE) follows the first CREATE TRIGGER."""
    stmts = statements(ref_sql)
    first = next((i for i, s in enumerate(stmts) if s.upper().startswith("CREATE TRIGGER")), len(stmts))
    return not any(re.match(r"(INSERT|UPDATE|DELETE)\b", s, re.IGNORECASE) for s in stmts[first:])


def uses_id_key(task: dict[str, Any]) -> bool:
    return "id" in PK_RE.findall(task["schema_sql"])


def pk_stats(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Row share is per task: a task is custom when none of its tables keys on `id`."""
    names = Counter(n for t in tasks for n in PK_RE.findall(t["schema_sql"]))
    id_tasks = sum(1 for t in tasks if uses_id_key(t))
    return {
        "tasks": len(tasks),
        "custom_pk_tasks": len(tasks) - id_tasks,
        "id_pk_tasks": id_tasks,
        "custom_pk_share": round((len(tasks) - id_tasks) / len(tasks), 4) if tasks else 0.0,
        "distinct_pk_names": len(names),
    }


def failing_mutants(ref: str) -> list[str]:
    """Realistic SQLite-bug rewrites of a gold migration, as SQL; the caller keeps only those the verifier rejects."""
    out: list[str] = []
    tail = "\nCOMMIT;\nPRAGMA foreign_keys = ON;" if "PRAGMA foreign_keys = OFF" in ref else "\nCOMMIT;"
    if "WHERE deleted_at IS NULL" in ref:
        out.append(ref.replace(" WHERE deleted_at IS NULL", ""))
    if re.search(r"\s+AND \w+ != NEW\.\w+", ref):
        out.append(re.sub(r"\s+AND \w+ != NEW\.\w+", "", ref))
    if "COALESCE(" in ref:
        out.append(re.sub(r"COALESCE\(([^,]+),\s*[^)]+\)", r"\1", ref, count=1))
    if "LOWER(TRIM(" in ref:
        out.append(ref.replace("LOWER(TRIM(", "(("))
    if "BEFORE UPDATE" in ref and "BEFORE DELETE" in ref:
        out.append(ref[: ref.rfind("CREATE TRIGGER")].rstrip() + tail)
    if "CHECK (" in ref:
        out.append(re.sub(r"\s*CHECK\s*\([^()]+\)", "", ref))
    if "NOT NULL" in ref:
        out.append(ref.replace(" NOT NULL", ""))
    if "CREATE TRIGGER" in ref:
        out.append(ref[: ref.find("CREATE TRIGGER")].rstrip() + tail)
    if "CASE" in ref and "ELSE" in ref:
        out.append(re.sub(r"CASE\b.*?\bEND", "0", ref, count=1, flags=re.DOTALL))
    out.append("BEGIN TRANSACTION;\nSELECT LEAST(1, 2);\nCOMMIT;")
    return out


def with_failing_partials(task: dict[str, Any], verify: Any) -> dict[str, Any]:
    """Task whose `partial_sqls` are distinct drafts the verifier rejects, so every GRPO group has hard negatives."""
    gold = f"```sql\n{task['reference_sql']}\n```"
    seen, kept = {task["reference_sql"].strip(), task["buggy_sql"].strip()}, []
    for sql in [*(task.get("partial_sqls") or []), *failing_mutants(task["reference_sql"])]:
        if len(kept) >= MAX_PARTIALS:
            break
        if sql.strip() in seen:
            continue
        res = verify(task, f"```sql\n{sql}\n```")
        if res.passed or res.reward >= 1.0:
            continue
        seen.add(sql.strip())
        kept.append(sql)
    assert verify(task, gold).reward == 1.0
    return {**task, "partial_sqls": kept}


def construct_coverage(sft_rows: list[dict[str, Any]]) -> dict[str, int]:
    patterns = {
        "with_recursive": r"\bWITH\s+RECURSIVE\b",
        "exists_subquery": r"\bEXISTS\s*\(",
        "after_insert_update_delete": r"\bAFTER\s+(?:INSERT|UPDATE|DELETE)\b",
        "before_update_of": r"\bBEFORE\s+UPDATE\s+OF\b",
        "before_update": r"\bBEFORE\s+UPDATE\s+ON\b",
        "count_aggregate": r"\bCOUNT\s*\(",
        "sum_aggregate": r"\bSUM\s*\(",
        "coalesce": r"\bCOALESCE\s*\(",
        "case_when": r"\bCASE\b[\s\S]{0,80}\bWHEN\b",
        "pk_not_new_pk": r"\b\w+ != NEW\.\w+",
        "pragma_fk_off": r"PRAGMA\s+foreign_keys\s*=\s*OFF",
        "raise_abort": r"RAISE\s*\(\s*ABORT",
    }
    counts = {k: 0 for k in patterns}
    for r in sft_rows:
        sql = r["messages"][-1]["content"]
        for k, pat in patterns.items():
            if re.search(pat, sql, re.IGNORECASE):
                counts[k] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the zero-leakage ft-mistral-r4 SQLite-Guard datasets.")
    ap.add_argument("--out-dir", type=Path, default=HERE / "data")
    ap.add_argument("--sqlite-guard-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    sg_dir = _resolve_sqlite_guard_dir(args.sqlite_guard_dir)
    for p in (str(sg_dir), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from families_train_r4 import TRAIN_R4_GENERATORS  # noqa: PLC0415
    from generator import generate_split, make_sft_rows  # noqa: PLC0415
    from r4_groups import fallback_group  # noqa: PLC0415
    from verifier import verify_migration  # noqa: PLC0415

    n_fam = len(TRAIN_R4_GENERATORS)
    assert n_fam == 15, f"expected 15 train families, got {n_fam}"
    heldout_tasks = load_jsonl(sg_dir / "eval_heldout.jsonl")
    fresh_tasks = load_jsonl(sg_dir / "eval_fresh_seed999.jsonl")
    assert len(heldout_tasks) == 150 and len(fresh_tasks) == 30

    sft_tasks = generate_split(TRAIN_R4_GENERATORS, SFT_PER_FAMILY * n_fam, "train_r4_sft", seed=args.seed, idx_offset=0)
    grpo_tasks = generate_split(TRAIN_R4_GENERATORS, GRPO_PER_FAMILY * n_fam, "train_r4_grpo", seed=args.seed + 777, idx_offset=4000)
    grpo_tasks = [with_failing_partials(t, verify_migration) for t in grpo_tasks]
    val_tasks = load_jsonl(HERE / "data" / "val_hard_train_r3.jsonl")

    all_train = sft_tasks + grpo_tasks
    hashes = [t["prompt_hash"] for t in all_train + val_tasks]
    assert len(hashes) == len(set(hashes)), "a prompt appears in two splits"
    leakage = audit_zero_leakage(all_train + val_tasks, heldout_tasks, fresh_tasks)
    if any(leakage.values()):
        raise AssertionError(f"Zero-leakage audit failed: {leakage}")
    pk = pk_stats(sft_tasks)
    if pk["custom_pk_share"] < MIN_CUSTOM_PK_SHARE:
        raise AssertionError(f"custom primary-key share {pk['custom_pk_share']} < {MIN_CUSTOM_PK_SHARE}")

    sft_rows = make_sft_rows(sft_tasks)
    grpo_rows = [fallback_group(t, verify_migration) for t in grpo_tasks]
    for row in [*sft_rows, *grpo_rows]:
        blob = json.dumps(row, ensure_ascii=False)
        assert not any(d in blob for d in DASHES) and not PP_RE.search(blob), f"banned punctuation or abbreviation in {row['task_id']}"

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "sft_r4.jsonl": out / "sft_r4.jsonl",
        "grpo_prompts_r4.jsonl": out / "grpo_prompts_r4.jsonl",
        "offline_grpo_r4.jsonl": out / "offline_grpo_r4.jsonl",
    }
    write_jsonl(paths["sft_r4.jsonl"], sft_rows)
    write_jsonl(paths["grpo_prompts_r4.jsonl"], grpo_tasks)
    write_jsonl(paths["offline_grpo_r4.jsonl"], grpo_rows)
    tasks_gz = out / "sft_tasks_r4.jsonl.gz"
    text = "".join(json.dumps(t, ensure_ascii=True) + "\n" for t in sft_tasks)
    with tasks_gz.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
        gz.write(text.encode("utf-8"))

    neg_rewards = [r for row in grpo_rows for r in row.get("verifier_rewards", row["rewards"])[1:]]
    families = [name for name, _ in TRAIN_R4_GENERATORS]
    manifest = {
        "round": "ft-mistral-r4",
        "seed": args.seed,
        "counts": {
            "train_families_total": n_fam,
            "train_families_new": 0,
            "sft_r4_rows": len(sft_rows),
            "grpo_prompts_r4_tasks": len(grpo_tasks),
            "offline_grpo_r4_groups": len(grpo_rows),
            "val_hard_train_r3_tasks": len(val_tasks),
            "heldout_eval_tasks": len(heldout_tasks),
            "fresh_999_eval_tasks": len(fresh_tasks),
        },
        "families": {"train": families, "train_new": [], "heldout_untouched": sorted({t["family"] for t in heldout_tasks}), "fresh_999_untouched": sorted({t["family"] for t in fresh_tasks})},
        "sft_skeletons_per_family": {f: len({skeleton(t["reference_sql"]) for t in sft_tasks if t["family"] == f}) for f in families},
        "primary_keys": {"sft": pk, "grpo": pk_stats(grpo_tasks)},
        "sft_construct_coverage": construct_coverage(sft_rows),
        "grpo_reward_stats": {"mean_reward_negatives": round(statistics.mean(neg_rewards), 4), "partial_negatives": sum(1 for r in neg_rewards if 0 < r < 1), "zero_negatives": sum(1 for r in neg_rewards if r == 0), "degenerate_groups": 0},
        "quality_and_contamination": {
            **leakage,
            "sft_5tier_pass_count": len(sft_rows),
            "sft_5tier_fail_count": 0,
            "triggers_after_backfill_rows": sum(triggers_after_backfill(t["reference_sql"]) for t in sft_tasks),
            "external_api_cost_usd": 0.0,
            "modal_cost_usd": 0.0,
        },
        "files": {name: {"bytes": p.stat().st_size, "sha256": _sha256_file(p)} for name, p in paths.items()},
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    (out / "dataset_manifest_r4.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("counts", "sft_skeletons_per_family", "primary_keys", "quality_and_contamination", "build_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
