"""Shared task-building, oracle computation, and prompt formatting utilities for SQLite-Guard."""

from __future__ import annotations

import sqlite3
from typing import Any

from verifier import verify_migration

SYSTEM_PROMPT = (
    "You are an expert SQLite database reliability engineer. "
    "Given a legacy SQLite schema, sample rows, migration requirements, a buggy draft migration PR, "
    "and its staging verification failures, diagnose every bug and output the complete repaired "
    "transactional SQLite migration inside a single ```sql ... ``` fenced block. "
    "SQLite dialect rules: "
    "(1) No ALTER TABLE ADD CONSTRAINT, no MODIFY COLUMN, no LEAST/GREATEST (use CASE WHEN or MIN/MAX), "
    "and no IF...THEN inside triggers. "
    "(2) Each CREATE TRIGGER handles exactly one event (INSERT, UPDATE, or DELETE; never 'INSERT OR UPDATE'). "
    "Inside BEGIN...END, abort via: SELECT RAISE(ABORT, 'msg') WHERE <condition>; "
    "(3) To rebuild a table with new constraints, bracket with PRAGMA foreign_keys = OFF; ... PRAGMA foreign_keys = ON;. "
    "Preserve all valid existing data and never hardcode row values (a hidden snapshot with different rows is also tested)."
)


def compute_oracle_state(
    schema_sql: str,
    seed_sql: str,
    ref_sql: str,
    row_specs: dict[str, tuple[list[str], str]],
    valid_probe_defs: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Run the reference migration once to compute exact oracle expected_rows and valid probe assertions."""
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(schema_sql)
    conn.executescript(seed_sql)
    conn.executescript(ref_sql)
    conn.execute("PRAGMA foreign_keys = ON")
    if conn.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise AssertionError("Reference migration failed integrity_check")
    if conn.execute("PRAGMA foreign_key_check").fetchall():
        raise AssertionError("Reference migration failed foreign_key_check")

    expected_rows: dict[str, dict[str, Any]] = {}
    for tbl, (cols, order_by) in row_specs.items():
        col_sql = ", ".join(cols)
        rows = [
            [round(v, 6) if isinstance(v, float) else v for v in r]
            for r in conn.execute(f"SELECT {col_sql} FROM {tbl} ORDER BY {order_by}").fetchall()
        ]
        expected_rows[tbl] = {"cols": cols, "order_by": order_by, "rows": rows}

    valid_probes: list[dict[str, Any]] = []
    for pdef in valid_probe_defs:
        c2 = sqlite3.connect(":memory:", isolation_level=None)
        conn.backup(c2)
        c2.execute("PRAGMA foreign_keys = ON")
        c2.executescript(pdef["sql"])
        checks = []
        for tbl in pdef.get("check_tables", []):
            cols, order_by = row_specs[tbl]
            col_sql = ", ".join(cols)
            rows = [
                [round(v, 6) if isinstance(v, float) else v for v in r]
                for r in c2.execute(f"SELECT {col_sql} FROM {tbl} ORDER BY {order_by}").fetchall()
            ]
            checks.append({"table": tbl, "cols": cols, "order_by": order_by, "rows": rows})
        c2.close()
        valid_probes.append({"name": pdef["name"], "sql": pdef["sql"], "checks": checks})

    conn.close()
    return expected_rows, valid_probes


def build_repair_task(
    task_id: str,
    family: str,
    split: str,
    seed: int,
    spec_markdown: str,
    schema_sql: str,
    vis_seed_sql: str,
    hid_seed_sql: str,
    ref_sql: str,
    buggy_sql: str,
    diagnosis_notes: list[str],
    expected_tables: dict[str, list[str]],
    row_specs: dict[str, tuple[list[str], str]],
    vis_valid_defs: list[dict[str, Any]],
    hid_valid_defs: list[dict[str, Any]],
    vis_invalid: list[dict[str, Any]],
    hid_invalid: list[dict[str, Any]],
    partial_sqls: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble and self-verify a SQLite-Guard migration repair task."""
    vis_exp, vis_val = compute_oracle_state(schema_sql, vis_seed_sql, ref_sql, row_specs, vis_valid_defs)
    hid_exp, hid_val = compute_oracle_state(schema_sql, hid_seed_sql, ref_sql, row_specs, hid_valid_defs)

    base_task: dict[str, Any] = {
        "task_id": task_id,
        "family": family,
        "split": split,
        "seed": seed,
        "schema_sql": schema_sql,
        "expected_tables": expected_tables,
        "visible": {
            "seed_sql": vis_seed_sql,
            "expected_rows": vis_exp,
            "valid_probes": vis_val,
            "invalid_probes": vis_invalid,
        },
        "hidden": {
            "seed_sql": hid_seed_sql,
            "expected_rows": hid_exp,
            "valid_probes": hid_val,
            "invalid_probes": hid_invalid,
        },
    }

    # Verify reference passes 100% and buggy draft fails cleanly.
    ref_check = verify_migration(base_task, f"```sql\n{ref_sql}\n```")
    if not ref_check.passed or ref_check.reward != 1.0:
        raise AssertionError(f"Reference failed on {task_id}: {ref_check.failure_reasons}")

    bug_check = verify_migration(base_task, f"```sql\n{buggy_sql}\n```")
    if bug_check.passed:
        raise AssertionError(f"Buggy draft unexpectedly passed on {task_id}")

    vis_errs = [r for r in bug_check.failure_reasons if r.startswith("vis:")][:5]
    if not vis_errs:
        vis_errs = ["vis:verification_failed"]
    err_block = "\n".join(f"- {e}" for e in vis_errs)

    user_prompt = (
        f"{spec_markdown}\n\n"
        f"### Buggy Draft Migration (fails staging verification)\n"
        f"```sql\n{buggy_sql}\n```\n\n"
        f"### Staging Verifier Failures\n"
        f"{err_block}\n\n"
        f"Diagnose all bugs in the draft migration (data cleanup/backfill, schema constraints, and triggers) "
        f"and output the complete fixed transactional SQLite migration inside a single ```sql ... ``` fenced block."
    )

    diag_lines = "\n".join(f"- {d}" for d in diagnosis_notes)
    gold_completion = f"Diagnosis:\n{diag_lines}\n\n```sql\n{ref_sql}\n```"

    base_task["prompt"] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    base_task["reference_sql"] = ref_sql
    base_task["buggy_sql"] = buggy_sql
    base_task["gold_completion"] = gold_completion
    base_task["tables"] = sorted(expected_tables.keys())
    if partial_sqls:
        base_task["partial_sqls"] = partial_sqls
    return base_task
