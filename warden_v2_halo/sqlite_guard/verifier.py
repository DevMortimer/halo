"""Deterministic, sandboxed SQLite migration and invariant verifier (< 5 ms/sample).

Executes untrusted model SQL inside isolated in-memory sqlite3 databases with:
  - strict set_authorizer allowlist (blocks ATTACH, DETACH, load_extension, unsafe PRAGMAs)
  - deterministic VM opcode budget via set_progress_handler (zero wall-clock jitter)
  - dual-snapshot execution (visible prompt DB + hidden randomized DB to defeat hardcoding)
  - post-migration PRAGMA foreign_keys=ON, integrity_check, and foreign_key_check
  - valid-mutation probes + adversarial invalid-mutation probes (must raise IntegrityError)
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_CREATE_INDEX,
        sqlite3.SQLITE_CREATE_TABLE,
        sqlite3.SQLITE_CREATE_TEMP_INDEX,
        sqlite3.SQLITE_CREATE_TEMP_TABLE,
        sqlite3.SQLITE_CREATE_TEMP_TRIGGER,
        sqlite3.SQLITE_CREATE_TEMP_VIEW,
        sqlite3.SQLITE_CREATE_TRIGGER,
        sqlite3.SQLITE_CREATE_VIEW,
        sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_DROP_INDEX,
        sqlite3.SQLITE_DROP_TABLE,
        sqlite3.SQLITE_DROP_TEMP_INDEX,
        sqlite3.SQLITE_DROP_TEMP_TABLE,
        sqlite3.SQLITE_DROP_TEMP_TRIGGER,
        sqlite3.SQLITE_DROP_TEMP_VIEW,
        sqlite3.SQLITE_DROP_TRIGGER,
        sqlite3.SQLITE_DROP_VIEW,
        sqlite3.SQLITE_INSERT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_TRANSACTION,
        sqlite3.SQLITE_UPDATE,
        sqlite3.SQLITE_ALTER_TABLE,
        sqlite3.SQLITE_REINDEX,
        sqlite3.SQLITE_ANALYZE,
        sqlite3.SQLITE_SAVEPOINT,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    }
)

# Allow only rebuild-safe PRAGMAs during migration; verifier re-enables foreign_keys=ON afterwards.
_ALLOWED_PRAGMAS = frozenset({"foreign_keys", "defer_foreign_keys", "legacy_alter_table"})
_BLOCKED_FUNCTIONS = frozenset({"load_extension", "sqlite_compileoption_get", "sqlite_source_id"})

_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite3?)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_SQL_HEAD_RE = re.compile(
    r"^\s*(?:--[^\n]*\n\s*|/\*.*?\*/\s*)*(?:BEGIN|PRAGMA|CREATE|ALTER|INSERT|UPDATE|DELETE|DROP|WITH)\b",
    re.IGNORECASE | re.DOTALL,
)

# Deterministic VM opcode budget: 500 ops/tick * 400 ticks = 200,000 VM ops (~2 ms).
_PROGRESS_STEP = 500
_MAX_TICKS = 400


@dataclass
class VerifyResult:
    passed: bool
    reward: float
    s_exec: float
    s_schema: float
    s_backfill: float
    s_valid: float
    s_adversarial: float
    failure_reasons: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reward": self.reward,
            "s_exec": self.s_exec,
            "s_schema": self.s_schema,
            "s_backfill": self.s_backfill,
            "s_valid": self.s_valid,
            "s_adversarial": self.s_adversarial,
            "failure_reasons": self.failure_reasons,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def extract_sql(text: str) -> str | None:
    """Extract the target SQL migration script from a model completion."""
    if not text or not isinstance(text, str):
        return None
    matches = _SQL_FENCE_RE.findall(text)
    if matches:
        sql = matches[-1].strip()
        return sql if sql else None
    any_matches = _ANY_FENCE_RE.findall(text)
    for candidate in reversed(any_matches):
        cand = candidate.strip()
        if _SQL_HEAD_RE.match(cand):
            return cand
    stripped = text.strip()
    if _SQL_HEAD_RE.match(stripped):
        return stripped
    return None


def _make_authorizer():
    def _auth(action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None) -> int:
        if action == sqlite3.SQLITE_PRAGMA:
            if arg1 and arg1.lower() in _ALLOWED_PRAGMAS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            if arg2 and arg2.lower() in _BLOCKED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return _auth


def _run_with_guard(conn: sqlite3.Connection, sql: str, max_ticks: int = _MAX_TICKS) -> None:
    ticks = [0]

    def _progress() -> int:
        ticks[0] += 1
        return 1 if ticks[0] > max_ticks else 0

    conn.set_progress_handler(_progress, _PROGRESS_STEP)
    try:
        conn.executescript(sql)
    finally:
        conn.set_progress_handler(None, 0)


def _normalize_row(row: tuple[Any, ...]) -> list[Any]:
    return [round(v, 6) if isinstance(v, float) else v for v in row]


def _open_seeded_db(schema_sql: str, seed_sql: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(schema_sql)
    conn.executescript(seed_sql)
    return conn


def _snapshot_table_rows(conn: sqlite3.Connection, table: str, cols: list[str], order_by: str) -> list[list[Any]]:
    col_sql = ", ".join(cols)
    cur = conn.execute(f"SELECT {col_sql} FROM {table} ORDER BY {order_by}")
    return [_normalize_row(r) for r in cur.fetchall()]


def _eval_single_snapshot(
    schema_sql: str,
    seed_sql: str,
    migration_sql: str,
    expected_tables: dict[str, list[str]],
    expected_rows: dict[str, dict[str, Any]],
    valid_probes: list[dict[str, Any]],
    invalid_probes: list[dict[str, Any]],
    tag: str,
) -> tuple[bool, float, float, float, float, list[str]]:
    reasons: list[str] = []
    conn = _open_seeded_db(schema_sql, seed_sql)
    try:
        conn.set_authorizer(_make_authorizer())
        try:
            _run_with_guard(conn, migration_sql)
        except sqlite3.Error as exc:
            reasons.append(f"{tag}:exec_error:{type(exc).__name__}:{str(exc)[:140]}")
            return False, 0.0, 0.0, 0.0, 0.0, reasons
        finally:
            conn.set_authorizer(None)

        if conn.in_transaction:
            reasons.append(f"{tag}:unclosed_transaction")
            return False, 0.0, 0.0, 0.0, 0.0, reasons

        conn.execute("PRAGMA foreign_keys = ON")
        integ = conn.execute("PRAGMA integrity_check").fetchall()
        if integ != [("ok",)]:
            reasons.append(f"{tag}:integrity_check_failed:{integ[:2]}")
            return False, 0.0, 0.0, 0.0, 0.0, reasons

        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_violations:
            reasons.append(f"{tag}:foreign_key_check_failed:{len(fk_violations)}")
            return False, 0.0, 0.0, 0.0, 0.0, reasons

        existing_tables = {
            r[0].lower()
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        schema_hits = 0
        for tbl, req_cols in expected_tables.items():
            if tbl.lower() not in existing_tables:
                reasons.append(f"{tag}:missing_table:{tbl}")
                continue
            actual_cols = {r[1].lower() for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            missing = [c for c in req_cols if c.lower() not in actual_cols]
            if missing:
                reasons.append(f"{tag}:missing_cols:{tbl}:{missing}")
            else:
                schema_hits += 1
        s_schema = schema_hits / max(1, len(expected_tables))

        backfill_hits = 0
        for tbl, spec in expected_rows.items():
            try:
                got = _snapshot_table_rows(conn, tbl, spec["cols"], spec["order_by"])
                if got == spec["rows"]:
                    backfill_hits += 1
                else:
                    reasons.append(f"{tag}:backfill_mismatch:{tbl}:got_{len(got)}_exp_{len(spec['rows'])}")
            except sqlite3.Error as exc:
                reasons.append(f"{tag}:backfill_query_err:{tbl}:{str(exc)[:100]}")
        s_backfill = backfill_hits / max(1, len(expected_rows))

        def _clone_conn() -> sqlite3.Connection:
            c2 = sqlite3.connect(":memory:", isolation_level=None)
            conn.backup(c2)
            c2.execute("PRAGMA foreign_keys = ON")
            return c2

        valid_hits = 0
        for idx, probe in enumerate(valid_probes):
            c2 = _clone_conn()
            try:
                _run_with_guard(c2, probe["sql"], max_ticks=200)
                ok = True
                for check in probe.get("checks", []):
                    got = _snapshot_table_rows(c2, check["table"], check["cols"], check["order_by"])
                    if got != check["rows"]:
                        ok = False
                        reasons.append(f"{tag}:valid_probe_{idx}_check_fail:{probe.get('name', '')}:{check['table']}")
                        break
                if ok and c2.execute("PRAGMA foreign_key_check").fetchall():
                    ok = False
                    reasons.append(f"{tag}:valid_probe_{idx}_fk_fail:{probe.get('name', '')}")
                if ok:
                    valid_hits += 1
            except sqlite3.Error as exc:
                reasons.append(f"{tag}:valid_probe_{idx}_err:{probe.get('name', '')}:{str(exc)[:100]}")
            finally:
                c2.close()
        s_valid = valid_hits / max(1, len(valid_probes))

        adv_hits = 0
        for idx, probe in enumerate(invalid_probes):
            c2 = _clone_conn()
            try:
                watch_tbl = probe.get("watch_table")
                watch_cols = probe.get("watch_cols")
                watch_order = probe.get("watch_order", "1")
                before_rows = None
                if watch_tbl and watch_cols:
                    try:
                        before_rows = _snapshot_table_rows(c2, watch_tbl, watch_cols, watch_order)
                    except sqlite3.Error:
                        before_rows = None

                raised_integrity = False
                try:
                    c2.execute("BEGIN")
                    for stmt in probe["stmts"]:
                        ticks = [0]

                        def _p() -> int:
                            ticks[0] += 1
                            return 1 if ticks[0] > 200 else 0

                        c2.set_progress_handler(_p, _PROGRESS_STEP)
                        c2.execute(stmt)
                    c2.execute("COMMIT")
                except sqlite3.IntegrityError:
                    raised_integrity = True
                    if c2.in_transaction:
                        c2.execute("ROLLBACK")
                except sqlite3.Error as exc:
                    if c2.in_transaction:
                        c2.execute("ROLLBACK")
                    reasons.append(f"{tag}:adv_probe_{idx}_wrong_err:{probe.get('name', '')}:{type(exc).__name__}")
                finally:
                    c2.set_progress_handler(None, 0)

                if not raised_integrity:
                    reasons.append(f"{tag}:adv_probe_{idx}_not_rejected:{probe.get('name', '')}")
                else:
                    if before_rows is not None and watch_tbl and watch_cols:
                        after_rows = _snapshot_table_rows(c2, watch_tbl, watch_cols, watch_order)
                        if after_rows != before_rows:
                            reasons.append(f"{tag}:adv_probe_{idx}_mutated_state:{probe.get('name', '')}")
                        else:
                            adv_hits += 1
                    else:
                        adv_hits += 1
            finally:
                c2.close()
        s_adversarial = adv_hits / max(1, len(invalid_probes))

        return True, s_schema, s_backfill, s_valid, s_adversarial, reasons
    finally:
        conn.close()


def verify_migration(task: dict[str, Any], completion: str) -> VerifyResult:
    """Deterministically verify a model's SQLite migration completion against a task spec."""
    t0 = time.perf_counter()
    sql = extract_sql(completion)
    if not sql:
        return VerifyResult(
            passed=False,
            reward=0.0,
            s_exec=0.0,
            s_schema=0.0,
            s_backfill=0.0,
            s_valid=0.0,
            s_adversarial=0.0,
            failure_reasons=["no_sql_extracted"],
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    vis = task["visible"]
    hid = task["hidden"]
    exp_tables = task["expected_tables"]

    ok_v, sc_v, bf_v, va_v, ad_v, r_v = _eval_single_snapshot(
        task["schema_sql"],
        vis["seed_sql"],
        sql,
        exp_tables,
        vis["expected_rows"],
        vis["valid_probes"],
        vis["invalid_probes"],
        tag="vis",
    )
    ok_h, sc_h, bf_h, va_h, ad_h, r_h = _eval_single_snapshot(
        task["schema_sql"],
        hid["seed_sql"],
        sql,
        exp_tables,
        hid["expected_rows"],
        hid["valid_probes"],
        hid["invalid_probes"],
        tag="hid",
    )

    s_exec = 0.5 * (1.0 if ok_v else 0.0) + 0.5 * (1.0 if ok_h else 0.0)
    s_schema = 0.5 * (sc_v + sc_h)
    s_backfill = 0.5 * (bf_v + bf_h)
    s_valid = 0.5 * (va_v + va_h)
    s_adversarial = 0.5 * (ad_v + ad_h)
    reasons = r_v + r_h

    all_pass = (
        ok_v
        and ok_h
        and s_schema == 1.0
        and s_backfill == 1.0
        and s_valid == 1.0
        and s_adversarial == 1.0
    )

    if all_pass:
        reward = 1.0
    elif s_exec == 0.0:
        reward = 0.0
    else:
        raw = 0.10 * s_exec + 0.15 * s_schema + 0.25 * s_backfill + 0.25 * s_valid + 0.25 * s_adversarial
        reward = round(min(0.75, raw), 4)

    return VerifyResult(
        passed=all_pass,
        reward=reward,
        s_exec=round(s_exec, 4),
        s_schema=round(s_schema, 4),
        s_backfill=round(s_backfill, 4),
        s_valid=round(s_valid, 4),
        s_adversarial=round(s_adversarial, 4),
        failure_reasons=reasons,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
