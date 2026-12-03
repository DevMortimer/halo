"""Seven structurally disjoint training SQLite-Guard migration repair families.

Zero family, mechanism, or table-name overlap with families_heldout.py or families_fresh.py:
  1. rebuild_check_backfill
  2. partial_unique_soft_delete
  3. fsm_transition_guard
  4. budget_cap_aggregate_guard
  5. append_only_audit_trail
  6. optimistic_version_lock
  7. dedup_and_fk_relink
"""

from __future__ import annotations

import random
from typing import Any

from common import build_repair_task

# ---------------------------------------------------------------------------
# Train Family 1: rebuild_check_backfill
# ---------------------------------------------------------------------------

_CHECK_DOMAINS = [
    ("sensor_configs", "sensor_name", "poll_ms", "gain_pct"),
    ("rate_plans", "plan_code", "burst_cap", "discount_pct"),
    ("retry_policies", "policy_name", "backoff_ms", "jitter_pct"),
    ("cache_profiles", "profile_key", "ttl_sec", "evict_pct"),
    ("thermostat_rules", "zone_code", "hold_min", "duty_pct"),
    ("fee_schedules", "tier_name", "min_cents", "fee_bps"),
    ("sla_targets", "service_key", "timeout_ms", "budget_pct"),
    ("alert_thresholds", "metric_key", "window_sec", "warn_pct"),
]


def gen_rebuild_check_backfill(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, ncol, vcol, pcol = _CHECK_DOMAINS[idx % len(_CHECK_DOMAINS)]
    min_v = rng.choice([10, 50, 100])
    max_v = rng.choice([1000, 3000, 5000])
    max_p = rng.choice([50, 80, 100])

    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {ncol} TEXT,\n"
        f"  {vcol} INTEGER,\n"
        f"  {pcol} INTEGER\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        mid_v = (min_v + max_v) // 2
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} (id, {ncol}, {vcol}, {pcol}) VALUES ({b+1}, 'cfg_ok_{b}', {mid_v}, {max_p // 2});",
                f"INSERT INTO {tbl} (id, {ncol}, {vcol}, {pcol}) VALUES ({b+2}, 'cfg_low_{b}', {min_v - 25}, -5);",
                f"INSERT INTO {tbl} (id, {ncol}, {vcol}, {pcol}) VALUES ({b+3}, 'cfg_hi_{b}', {max_v + 400}, {max_p + 25});",
                f"INSERT INTO {tbl} (id, {ncol}, {vcol}, {pcol}) VALUES ({b+4}, NULL, NULL, NULL);",
            ]
        )
        valid_defs = [
            {"name": "insert_within_bounds", "sql": f"INSERT INTO {tbl} (id, {ncol}, {vcol}, {pcol}) VALUES ({b+10}, 'cfg_new_{b}', {min_v}, {max_p});", "check_tables": [tbl]},
            {"name": "update_within_bounds", "sql": f"UPDATE {tbl} SET {vcol} = {max_v}, {pcol} = 0 WHERE id = {b+1};", "check_tables": [tbl]},
        ]
        invalid = [
            {"name": "reject_below_min_v", "stmts": [f"INSERT INTO {tbl} (id, {ncol}, {vcol}, {pcol}) VALUES ({b+20}, 'bad1', {min_v - 1}, 10);"], "watch_table": tbl, "watch_cols": ["id", ncol, vcol, pcol], "watch_order": "id"},
            {"name": "reject_above_max_v", "stmts": [f"UPDATE {tbl} SET {vcol} = {max_v + 1} WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", ncol, vcol, pcol], "watch_order": "id"},
            {"name": "reject_negative_pct", "stmts": [f"INSERT INTO {tbl} (id, {ncol}, {vcol}, {pcol}) VALUES ({b+21}, 'bad2', {min_v}, -1);"], "watch_table": tbl, "watch_cols": ["id", ncol, vcol, pcol], "watch_order": "id"},
            {"name": "reject_above_max_p", "stmts": [f"INSERT INTO {tbl} (id, {ncol}, {vcol}, {pcol}) VALUES ({b+22}, 'bad3', {min_v}, {max_p + 1});"], "watch_table": tbl, "watch_cols": ["id", ncol, vcol, pcol], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(9000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {ncol} TEXT NOT NULL,
  {vcol} INTEGER NOT NULL CHECK ({vcol} >= {min_v} AND {vcol} <= {max_v}),
  {pcol} INTEGER NOT NULL CHECK ({pcol} >= 0 AND {pcol} <= {max_p})
);
INSERT INTO {tbl}_new (id, {ncol}, {vcol}, {pcol})
SELECT id,
       COALESCE({ncol}, 'default'),
       CASE
         WHEN {vcol} IS NULL OR {vcol} < {min_v} THEN {min_v}
         WHEN {vcol} > {max_v} THEN {max_v}
         ELSE {vcol}
       END,
       CASE
         WHEN {pcol} IS NULL OR {pcol} < 0 THEN 0
         WHEN {pcol} > {max_p} THEN {max_p}
         ELSE {pcol}
       END
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {ncol} TEXT NOT NULL,
  {vcol} INTEGER NOT NULL CHECK ({vcol} >= {min_v} AND {vcol} <= {max_v}),
  {pcol} INTEGER NOT NULL CHECK ({pcol} >= 0 AND {pcol} <= {max_p})
);
INSERT INTO {tbl}_new (id, {ncol}, {vcol}, {pcol})
SELECT id,
       COALESCE({ncol}, 'default'),
       CASE WHEN {vcol} < {min_v} THEN {min_v} ELSE {vcol} END,
       COALESCE({pcol}, 0)
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
COMMIT;"""

    spec = f"""Migrate the legacy SQLite configuration table to clamp out-of-range values and enforce CHECK constraints.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Clamp `{vcol}` into `[{min_v}, {max_v}]` (NULL or `< {min_v}` -> `{min_v}`; `> {max_v}` -> `{max_v}`).
2. Clamp `{pcol}` into `[0, {max_p}]` (NULL or `< 0` -> `0`; `> {max_p}` -> `{max_p}`).
3. Replace NULL `{ncol}` with `'default'`.
4. Rebuild `{tbl}` (`id, {ncol}, {vcol}, {pcol}`) with `NOT NULL` on all three data columns and exact `CHECK` constraints for both ranges."""

    return build_repair_task(
        task_id=f"{split}_check_{idx:03d}",
        family="rebuild_check_backfill",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            f"Backfill fails to clamp {vcol} > {max_v} and leaves NULL {vcol} unclamped.",
            f"Backfill fails to clamp negative {pcol} to 0 and {pcol} > {max_p} to {max_p}.",
        ],
        expected_tables={tbl: ["id", ncol, vcol, pcol]},
        row_specs={tbl: (["id", ncol, vcol, pcol], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Train Family 2: partial_unique_soft_delete
# ---------------------------------------------------------------------------

_SOFTDEL_DOMAINS = [
    ("user_handles", "handle", "display_name"),
    ("domain_aliases", "fqdn", "target_host"),
    ("coupon_codes", "promo_code", "campaign_ref"),
    ("feature_flags", "flag_key", "owner_team"),
    ("short_links", "slug_code", "dest_url"),
    ("badge_slugs", "badge_code", "label"),
    ("route_aliases", "path_key", "backend_svc"),
    ("topic_names", "topic_key", "partition_grp"),
]


def gen_partial_unique_soft_delete(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, kcol, dcol = _SOFTDEL_DOMAINS[idx % len(_SOFTDEL_DOMAINS)]
    default_ts = rng.choice([1700000000, 1710000000, 1720000000])
    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {kcol} TEXT,\n"
        f"  {dcol} TEXT,\n"
        f"  is_archived INTEGER,\n"
        f"  deleted_at INTEGER\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} (id, {kcol}, {dcol}, is_archived, deleted_at) VALUES ({b+1}, 'key_a_{b}', 'active_a', 0, NULL);",
                f"INSERT INTO {tbl} (id, {kcol}, {dcol}, is_archived, deleted_at) VALUES ({b+2}, 'key_a_{b}', 'old_a', 1, NULL);",
                f"INSERT INTO {tbl} (id, {kcol}, {dcol}, is_archived, deleted_at) VALUES ({b+3}, 'key_b_{b}', 'del_b', 1, {default_ts + 50});",
                f"INSERT INTO {tbl} (id, {kcol}, {dcol}, is_archived, deleted_at) VALUES ({b+4}, 'key_c_{b}', 'active_c', 0, NULL);",
            ]
        )
        valid_defs = [
            {"name": "reuse_soft_deleted_key", "sql": f"INSERT INTO {tbl} (id, {kcol}, {dcol}, deleted_at) VALUES ({b+10}, 'key_b_{b}', 'reused_b', NULL);", "check_tables": [tbl]},
            {"name": "soft_delete_active_row", "sql": f"UPDATE {tbl} SET deleted_at = {default_ts + 999} WHERE id = {b+4};", "check_tables": [tbl]},
            {"name": "update_active_display", "sql": f"UPDATE {tbl} SET {dcol} = 'renamed_a' WHERE id = {b+1};", "check_tables": [tbl]},
        ]
        invalid = [
            {"name": "reject_dup_active_key", "stmts": [f"INSERT INTO {tbl} (id, {kcol}, {dcol}, deleted_at) VALUES ({b+20}, 'key_a_{b}', 'dup', NULL);"], "watch_table": tbl, "watch_cols": ["id", kcol, dcol, "deleted_at"], "watch_order": "id"},
            {"name": "reject_mutate_deleted_row", "stmts": [f"UPDATE {tbl} SET {dcol} = 'tamper' WHERE id = {b+2};"], "watch_table": tbl, "watch_cols": ["id", kcol, dcol, "deleted_at"], "watch_order": "id"},
            {"name": "reject_undelete_row", "stmts": [f"UPDATE {tbl} SET deleted_at = NULL WHERE id = {b+3};"], "watch_table": tbl, "watch_cols": ["id", kcol, dcol, "deleted_at"], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(10000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {kcol} TEXT NOT NULL,
  {dcol} TEXT NOT NULL,
  deleted_at INTEGER
);
INSERT INTO {tbl}_new (id, {kcol}, {dcol}, deleted_at)
SELECT id,
       {kcol},
       COALESCE({dcol}, ''),
       CASE
         WHEN deleted_at IS NOT NULL THEN deleted_at
         WHEN is_archived = 1 THEN {default_ts}
         ELSE NULL
       END
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE UNIQUE INDEX idx_{tbl}_active_key ON {tbl}({kcol}) WHERE deleted_at IS NULL;
CREATE TRIGGER trg_{tbl}_no_update_deleted
BEFORE UPDATE ON {tbl}
WHEN OLD.deleted_at IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'cannot modify soft-deleted row');
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {kcol} TEXT NOT NULL,
  {dcol} TEXT NOT NULL,
  deleted_at INTEGER
);
INSERT INTO {tbl}_new (id, {kcol}, {dcol}, deleted_at)
SELECT id, {kcol}, COALESCE({dcol}, ''), deleted_at FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE UNIQUE INDEX idx_{tbl}_active_key ON {tbl}({kcol});
COMMIT;"""

    spec = f"""Migrate the legacy SQLite table from boolean `is_archived` to timestamp `deleted_at` with partial uniqueness and soft-delete immutability.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Drop `is_archived` by rebuilding `{tbl}` with columns `id, {kcol}, {dcol}, deleted_at` (`{kcol}` and `{dcol}` NOT NULL).
2. Backfill `deleted_at`: keep existing non-NULL `deleted_at`; if `deleted_at IS NULL AND is_archived = 1`, set `deleted_at = {default_ts}`; otherwise `NULL`.
3. Create a partial unique index on `{tbl}({kcol}) WHERE deleted_at IS NULL` so active keys are unique while soft-deleted keys can be reused.
4. Add a `BEFORE UPDATE` trigger rejecting via `RAISE(ABORT, ...)` any update to a row where `OLD.deleted_at IS NOT NULL` (including attempting to set `deleted_at = NULL`)."""

    return build_repair_task(
        task_id=f"{split}_softdel_{idx:03d}",
        family="partial_unique_soft_delete",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            f"Backfill ignores is_archived = 1, leaving deleted_at NULL and violating active uniqueness on duplicate legacy keys.",
            "Unique index lacks WHERE deleted_at IS NULL, blocking key reuse after soft-delete.",
            "BEFORE UPDATE trigger locking rows with OLD.deleted_at IS NOT NULL is missing.",
        ],
        expected_tables={tbl: ["id", kcol, dcol, "deleted_at"]},
        row_specs={tbl: (["id", kcol, dcol, "deleted_at"], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Train Family 3: fsm_transition_guard
# ---------------------------------------------------------------------------

_FSM_DOMAINS = [
    ("build_jobs", "repo_ref"),
    ("deploy_pipelines", "release_tag"),
    ("batch_imports", "source_file"),
    ("export_tasks", "dest_bucket"),
    ("sync_runs", "connector"),
    ("scan_jobs", "target_uri"),
    ("ingest_batches", "feed_name"),
    ("render_jobs", "scene_id"),
]


def gen_fsm_transition_guard(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, rcol = _FSM_DOMAINS[idx % len(_FSM_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {rcol} TEXT NOT NULL,\n"
        f"  state TEXT\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} (id, {rcol}, state) VALUES ({b+1}, 'job_a', NULL);",
                f"INSERT INTO {tbl} (id, {rcol}, state) VALUES ({b+2}, 'job_b', 'running');",
                f"INSERT INTO {tbl} (id, {rcol}, state) VALUES ({b+3}, 'job_c', 'failed');",
                f"INSERT INTO {tbl} (id, {rcol}, state) VALUES ({b+4}, 'job_d', 'done');",
            ]
        )
        valid_defs = [
            {"name": "pending_to_running", "sql": f"UPDATE {tbl} SET state = 'running' WHERE id = {b+1};", "check_tables": [tbl]},
            {"name": "running_to_done", "sql": f"UPDATE {tbl} SET state = 'done' WHERE id = {b+2};", "check_tables": [tbl]},
            {"name": "failed_retry_to_pending", "sql": f"UPDATE {tbl} SET state = 'pending' WHERE id = {b+3};", "check_tables": [tbl]},
            {"name": "idempotent_same_state_metadata_update", "sql": f"UPDATE {tbl} SET {rcol} = 'job_b_v2' WHERE id = {b+2};", "check_tables": [tbl]},
        ]
        invalid = [
            {"name": "reject_pending_to_done_skip", "stmts": [f"UPDATE {tbl} SET state = 'done' WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", rcol, "state"], "watch_order": "id"},
            {"name": "reject_done_to_running", "stmts": [f"UPDATE {tbl} SET state = 'running' WHERE id = {b+4};"], "watch_table": tbl, "watch_cols": ["id", rcol, "state"], "watch_order": "id"},
            {"name": "reject_failed_to_done", "stmts": [f"UPDATE {tbl} SET state = 'done' WHERE id = {b+3};"], "watch_table": tbl, "watch_cols": ["id", rcol, "state"], "watch_order": "id"},
            {"name": "reject_running_to_pending", "stmts": [f"UPDATE {tbl} SET state = 'pending' WHERE id = {b+2};"], "watch_table": tbl, "watch_cols": ["id", rcol, "state"], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(11000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {rcol} TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'running', 'failed', 'done'))
);
INSERT INTO {tbl}_new (id, {rcol}, state)
SELECT id, {rcol}, COALESCE(state, 'pending') FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_fsm_guard
BEFORE UPDATE OF state ON {tbl}
WHEN NEW.state != OLD.state
BEGIN
  SELECT RAISE(ABORT, 'illegal state transition')
  WHERE NOT (
    (OLD.state = 'pending' AND NEW.state = 'running')
    OR (OLD.state = 'running' AND NEW.state IN ('done', 'failed'))
    OR (OLD.state = 'failed' AND NEW.state = 'pending')
  );
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {rcol} TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'running', 'failed', 'done'))
);
INSERT INTO {tbl}_new (id, {rcol}, state)
SELECT id, {rcol}, state FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_fsm_guard
BEFORE UPDATE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'illegal state transition')
  WHERE OLD.state = 'done' AND NEW.state != 'done';
END;
COMMIT;"""

    spec = f"""Migrate the legacy job table to enforce a strict state machine on `state`.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Replace NULL `state` with `'pending'` and rebuild `{tbl}` (`id, {rcol}, state`) with `state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'running', 'failed', 'done'))`.
2. Add a `BEFORE UPDATE` trigger enforcing ONLY these state changes when `NEW.state != OLD.state`:
   - `'pending' -> 'running'`
   - `'running' -> 'done'` or `'failed'`
   - `'failed' -> 'pending'`
   - `'done'` is terminal (no outgoing transitions).
   - Non-state updates (where `NEW.state = OLD.state`) MUST remain allowed."""

    return build_repair_task(
        task_id=f"{split}_fsm_{idx:03d}",
        family="fsm_transition_guard",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "NULL legacy state is not coalesced to 'pending', failing NOT NULL.",
            "Trigger only blocks leaving 'done' and allows illegal jumps like pending->done, failed->done, and running->pending.",
        ],
        expected_tables={tbl: ["id", rcol, "state"]},
        row_specs={tbl: (["id", rcol, "state"], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Train Family 4: budget_cap_aggregate_guard
# ---------------------------------------------------------------------------

_BUDGET_DOMAINS = [
    ("departments", "expense_items", "dept_id", "cap_cents", "amount_cents"),
    ("grants", "disbursements", "grant_id", "limit_cents", "paid_cents"),
    ("funds", "allocations", "fund_id", "ceiling_cents", "alloc_cents"),
    ("campaigns", "ad_spends", "campaign_id", "budget_cents", "spend_cents"),
    ("pools", "grants_out", "pool_id", "max_cents", "award_cents"),
    ("budgets", "line_spends", "budget_id", "cap_total", "line_amt"),
    ("vaults", "withdrawals", "vault_id", "quota_cents", "draw_cents"),
    ("programs", "stipends", "program_id", "cap_amt", "stipend_amt"),
]


def gen_budget_cap_aggregate_guard(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ptbl, ctbl, fkcol, capcol, acol = _BUDGET_DOMAINS[idx % len(_BUDGET_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {ptbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  name TEXT NOT NULL,\n"
        f"  {capcol} INTEGER\n"
        f");\n"
        f"CREATE TABLE {ctbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {fkcol} INTEGER NOT NULL REFERENCES {ptbl}(id),\n"
        f"  {acol} INTEGER NOT NULL CHECK ({acol} > 0)\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        a1 = r_rng.randint(2, 5) * 100
        a2 = r_rng.randint(2, 4) * 100
        cap1 = a1 + a2 + 200
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ptbl} (id, name, {capcol}) VALUES ({b+1}, 'unit_a', {cap1});",
                f"INSERT INTO {ptbl} (id, name, {capcol}) VALUES ({b+2}, 'unit_b', NULL);",
                f"INSERT INTO {ctbl} (id, {fkcol}, {acol}) VALUES ({b+10}, {b+1}, {a1});",
                f"INSERT INTO {ctbl} (id, {fkcol}, {acol}) VALUES ({b+11}, {b+1}, {a2});",
                f"INSERT INTO {ctbl} (id, {fkcol}, {acol}) VALUES ({b+12}, {b+2}, 300);",
            ]
        )
        valid_defs = [
            {"name": "insert_exact_remaining_cap", "sql": f"INSERT INTO {ctbl} (id, {fkcol}, {acol}) VALUES ({b+20}, {b+1}, 200);", "check_tables": [ctbl]},
            {"name": "update_child_within_cap", "sql": f"UPDATE {ctbl} SET {acol} = {a1 + 150} WHERE id = {b+10};", "check_tables": [ctbl]},
            {"name": "lower_parent_cap_to_exact_sum", "sql": f"UPDATE {ptbl} SET {capcol} = {a1 + a2} WHERE id = {b+1};", "check_tables": [ptbl]},
        ]
        invalid = [
            {"name": "reject_insert_over_cap", "stmts": [f"INSERT INTO {ctbl} (id, {fkcol}, {acol}) VALUES ({b+30}, {b+1}, 201);"], "watch_table": ctbl, "watch_cols": ["id", fkcol, acol], "watch_order": "id"},
            {"name": "reject_update_over_cap", "stmts": [f"UPDATE {ctbl} SET {acol} = {a1 + 250} WHERE id = {b+10};"], "watch_table": ctbl, "watch_cols": ["id", fkcol, acol], "watch_order": "id"},
            {"name": "reject_parent_cap_below_sum", "stmts": [f"UPDATE {ptbl} SET {capcol} = {a1 + a2 - 1} WHERE id = {b+1};"], "watch_table": ptbl, "watch_cols": ["id", "name", capcol], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(12000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {ptbl}_new (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  {capcol} INTEGER NOT NULL CHECK ({capcol} >= 0)
);
INSERT INTO {ptbl}_new (id, name, {capcol})
SELECT p.id,
       p.name,
       COALESCE(p.{capcol}, COALESCE((SELECT SUM(c.{acol}) FROM {ctbl} c WHERE c.{fkcol} = p.id), 0))
FROM {ptbl} p;
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
CREATE TRIGGER trg_{ctbl}_cap_ins
BEFORE INSERT ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'budget cap exceeded')
  WHERE COALESCE((SELECT SUM({acol}) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0) + NEW.{acol}
        > (SELECT {capcol} FROM {ptbl} WHERE id = NEW.{fkcol});
END;
CREATE TRIGGER trg_{ctbl}_cap_upd
BEFORE UPDATE ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'budget cap exceeded')
  WHERE COALESCE((SELECT SUM({acol}) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol} AND id != NEW.id), 0) + NEW.{acol}
        > (SELECT {capcol} FROM {ptbl} WHERE id = NEW.{fkcol});
END;
CREATE TRIGGER trg_{ptbl}_cap_downgrade
BEFORE UPDATE OF {capcol} ON {ptbl}
BEGIN
  SELECT RAISE(ABORT, 'cap below existing spend')
  WHERE NEW.{capcol} < COALESCE((SELECT SUM({acol}) FROM {ctbl} WHERE {fkcol} = NEW.id), 0);
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    buggy_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {ptbl}_new (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  {capcol} INTEGER NOT NULL CHECK ({capcol} >= 0)
);
INSERT INTO {ptbl}_new (id, name, {capcol})
SELECT id, name, COALESCE({capcol}, 0) FROM {ptbl};
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
CREATE TRIGGER trg_{ctbl}_cap_ins
BEFORE INSERT ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'budget cap exceeded')
  WHERE (SELECT SUM({acol}) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}) + NEW.{acol}
        > (SELECT {capcol} FROM {ptbl} WHERE id = NEW.{fkcol});
END;
CREATE TRIGGER trg_{ctbl}_cap_upd
BEFORE UPDATE ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'budget cap exceeded')
  WHERE COALESCE((SELECT SUM({acol}) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0) + NEW.{acol}
        > (SELECT {capcol} FROM {ptbl} WHERE id = NEW.{fkcol});
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    spec = f"""Migrate the legacy parent-child budget schema to backfill NULL caps and enforce aggregate spending ceilings.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Backfill any NULL `{ptbl}.{capcol}` to the parent's current existing sum in `{ctbl}` (`COALESCE(SUM({acol}), 0)`), and rebuild `{ptbl}` (`id, name, {capcol}`) with `{capcol} INTEGER NOT NULL CHECK ({capcol} >= 0)`.
2. Add `BEFORE INSERT` and `BEFORE UPDATE` triggers on `{ctbl}` rejecting any write where total `{acol}` for `NEW.{fkcol}` would exceed `{ptbl}.{capcol}` (zero-safe via `COALESCE(..., 0)`, and excluding `id = NEW.id` on update).
3. Add a `BEFORE UPDATE OF {capcol}` trigger on `{ptbl}` rejecting any reduction of `{capcol}` below existing `SUM({acol})`."""

    return build_repair_task(
        task_id=f"{split}_budget_{idx:03d}",
        family="budget_cap_aggregate_guard",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "NULL parent cap is backfilled to 0 instead of existing child sum, breaking budget conservation.",
            "BEFORE INSERT omits COALESCE around SUM, and BEFORE UPDATE double-counts OLD row by omitting id != NEW.id.",
            "Parent BEFORE UPDATE cap downgrade guard trigger is missing.",
        ],
        expected_tables={ptbl: ["id", "name", capcol], ctbl: ["id", fkcol, acol]},
        row_specs={ptbl: (["id", "name", capcol], "id"), ctbl: (["id", fkcol, acol], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Train Family 5: append_only_audit_trail
# ---------------------------------------------------------------------------

_AUDIT_DOMAINS = [
    ("secret_entries", "secret_audit", "secret_key", "secret_val"),
    ("policy_rules", "policy_audit", "rule_name", "rule_expr"),
    ("role_bindings", "role_audit", "subject_id", "role_name"),
    ("firewall_rules", "firewall_audit", "cidr_spec", "action_val"),
    ("dns_records", "dns_audit", "host_name", "record_val"),
    ("cert_entries", "cert_audit", "common_name", "thumbprint"),
    ("flag_overrides", "flag_audit", "target_key", "override_val"),
    ("route_rules", "route_audit", "route_key", "upstream_val"),
]


def gen_append_only_audit_trail(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, atbl, kcol, vcol = _AUDIT_DOMAINS[idx % len(_AUDIT_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {kcol} TEXT NOT NULL UNIQUE,\n"
        f"  {vcol} TEXT NOT NULL\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} (id, {kcol}, {vcol}) VALUES ({b+1}, 'k1_{b}', 'v1');",
                f"INSERT INTO {tbl} (id, {kcol}, {vcol}) VALUES ({b+2}, 'k2_{b}', 'v2');",
            ]
        )
        valid_defs = [
            {"name": "insert_logs_audit", "sql": f"INSERT INTO {tbl} (id, {kcol}, {vcol}) VALUES ({b+3}, 'k3_{b}', 'v3');", "check_tables": [tbl, atbl]},
            {"name": "update_logs_audit", "sql": f"UPDATE {tbl} SET {vcol} = 'v1_new' WHERE id = {b+1};", "check_tables": [tbl, atbl]},
            {"name": "delete_logs_audit", "sql": f"DELETE FROM {tbl} WHERE id = {b+2};", "check_tables": [tbl, atbl]},
        ]
        invalid = [
            {"name": "reject_update_audit_row", "stmts": [f"UPDATE {atbl} SET action = 'fake' WHERE entity_id = {b+1};"], "watch_table": atbl, "watch_cols": ["entity_id", "action", "old_val", "new_val"], "watch_order": "entity_id, action"},
            {"name": "reject_delete_audit_row", "stmts": [f"DELETE FROM {atbl} WHERE entity_id = {b+1};"], "watch_table": atbl, "watch_cols": ["entity_id", "action", "old_val", "new_val"], "watch_order": "entity_id, action"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(13000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {atbl} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  entity_id INTEGER NOT NULL,
  action TEXT NOT NULL CHECK (action IN ('seed', 'insert', 'update', 'delete')),
  old_val TEXT,
  new_val TEXT
);
INSERT INTO {atbl} (entity_id, action, old_val, new_val)
SELECT id, 'seed', NULL, {vcol} FROM {tbl} ORDER BY id;
CREATE TRIGGER trg_{tbl}_audit_ins
AFTER INSERT ON {tbl}
BEGIN
  INSERT INTO {atbl} (entity_id, action, old_val, new_val)
  VALUES (NEW.id, 'insert', NULL, NEW.{vcol});
END;
CREATE TRIGGER trg_{tbl}_audit_upd
AFTER UPDATE ON {tbl}
BEGIN
  INSERT INTO {atbl} (entity_id, action, old_val, new_val)
  VALUES (NEW.id, 'update', OLD.{vcol}, NEW.{vcol});
END;
CREATE TRIGGER trg_{tbl}_audit_del
AFTER DELETE ON {tbl}
BEGIN
  INSERT INTO {atbl} (entity_id, action, old_val, new_val)
  VALUES (OLD.id, 'delete', OLD.{vcol}, NULL);
END;
CREATE TRIGGER trg_{atbl}_no_upd
BEFORE UPDATE ON {atbl}
BEGIN
  SELECT RAISE(ABORT, 'audit table is append-only');
END;
CREATE TRIGGER trg_{atbl}_no_del
BEFORE DELETE ON {atbl}
BEGIN
  SELECT RAISE(ABORT, 'audit table is append-only');
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {atbl} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  entity_id INTEGER NOT NULL,
  action TEXT NOT NULL CHECK (action IN ('seed', 'insert', 'update', 'delete')),
  old_val TEXT,
  new_val TEXT
);
CREATE TRIGGER trg_{tbl}_audit_ins
AFTER INSERT ON {tbl}
BEGIN
  INSERT INTO {atbl} (entity_id, action, old_val, new_val)
  VALUES (NEW.id, 'insert', NULL, NEW.{vcol});
END;
CREATE TRIGGER trg_{tbl}_audit_upd
AFTER UPDATE ON {tbl}
BEGIN
  INSERT INTO {atbl} (entity_id, action, old_val, new_val)
  VALUES (NEW.id, 'update', NEW.{vcol}, NEW.{vcol});
END;
COMMIT;"""

    spec = f"""Add an immutable append-only audit log table `{atbl}` for `{tbl}` with baseline backfill and full DML tracking.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Create `{atbl}` (`audit_id, entity_id, action, old_val, new_val`) with `action IN ('seed', 'insert', 'update', 'delete')`, and backfill one `'seed'` row (`old_val=NULL, new_val={vcol}`) per existing row in `{tbl}`.
2. Add three separate triggers (`AFTER INSERT`, `AFTER UPDATE`, `AFTER DELETE`) on `{tbl}` logging `(entity_id, action, old_val, new_val)` with exact `OLD.{vcol}` and `NEW.{vcol}`.
3. Make `{atbl}` strictly append-only via `BEFORE UPDATE` and `BEFORE DELETE` triggers calling `RAISE(ABORT, ...)`."""

    return build_repair_task(
        task_id=f"{split}_audit_{idx:03d}",
        family="append_only_audit_trail",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "Initial 'seed' audit rows for existing entities are not backfilled.",
            "AFTER UPDATE logs NEW value as old_val instead of OLD value, and AFTER DELETE trigger is missing.",
            "Append-only BEFORE UPDATE and BEFORE DELETE immutability triggers on the audit table are missing.",
        ],
        expected_tables={tbl: ["id", kcol, vcol], atbl: ["audit_id", "entity_id", "action", "old_val", "new_val"]},
        row_specs={
            tbl: (["id", kcol, vcol], "id"),
            atbl: (["entity_id", "action", "old_val", "new_val"], "entity_id, action, COALESCE(old_val, ''), COALESCE(new_val, '')"),
        },
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Train Family 6: optimistic_version_lock
# ---------------------------------------------------------------------------

_VERLOCK_DOMAINS = [
    ("doc_revisions", "owner_key", "body_text"),
    ("config_blobs", "author_id", "json_body"),
    ("schema_specs", "creator_uid", "spec_text"),
    ("template_defs", "created_by", "template_body"),
    ("workflow_defs", "owner_uid", "yaml_body"),
    ("prompt_specs", "author_key", "prompt_text"),
    ("script_blobs", "maintainer", "code_body"),
    ("rule_bundles", "publisher", "bundle_text"),
]


def gen_optimistic_version_lock(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, ocol, bcol = _VERLOCK_DOMAINS[idx % len(_VERLOCK_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {ocol} TEXT NOT NULL,\n"
        f"  {bcol} TEXT NOT NULL,\n"
        f"  version INTEGER\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} (id, {ocol}, {bcol}, version) VALUES ({b+1}, 'alice', 'v1_doc', 1);",
                f"INSERT INTO {tbl} (id, {ocol}, {bcol}, version) VALUES ({b+2}, 'bob', 'v2_doc', NULL);",
                f"INSERT INTO {tbl} (id, {ocol}, {bcol}, version) VALUES ({b+3}, 'carol', 'v3_doc', 0);",
            ]
        )
        valid_defs = [
            {"name": "valid_increment_by_one", "sql": f"UPDATE {tbl} SET {bcol} = 'v1_edit', version = 2 WHERE id = {b+1};", "check_tables": [tbl]},
            {"name": "valid_two_step_increments", "sql": f"UPDATE {tbl} SET {bcol} = 'b2', version = 2 WHERE id = {b+2};\nUPDATE {tbl} SET {bcol} = 'b3', version = 3 WHERE id = {b+2};", "check_tables": [tbl]},
        ]
        invalid = [
            {"name": "reject_same_version_update", "stmts": [f"UPDATE {tbl} SET {bcol} = 'stale', version = 1 WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", ocol, bcol, "version"], "watch_order": "id"},
            {"name": "reject_skip_version_plus_two", "stmts": [f"UPDATE {tbl} SET {bcol} = 'jump', version = 3 WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", ocol, bcol, "version"], "watch_order": "id"},
            {"name": "reject_mutate_immutable_owner", "stmts": [f"UPDATE {tbl} SET {ocol} = 'mallory', version = 2 WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", ocol, bcol, "version"], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(14000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {ocol} TEXT NOT NULL,
  {bcol} TEXT NOT NULL,
  version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1)
);
INSERT INTO {tbl}_new (id, {ocol}, {bcol}, version)
SELECT id, {ocol}, {bcol}, CASE WHEN version IS NULL OR version < 1 THEN 1 ELSE version END FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_ver_guard
BEFORE UPDATE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'owner column is immutable')
  WHERE NEW.{ocol} != OLD.{ocol};
  SELECT RAISE(ABORT, 'optimistic lock requires version = OLD.version + 1')
  WHERE NEW.version != OLD.version + 1;
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {ocol} TEXT NOT NULL,
  {bcol} TEXT NOT NULL,
  version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1)
);
INSERT INTO {tbl}_new (id, {ocol}, {bcol}, version)
SELECT id, {ocol}, {bcol}, COALESCE(version, 1) FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_ver_guard
BEFORE UPDATE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'version must increase')
  WHERE NEW.version <= OLD.version;
END;
COMMIT;"""

    spec = f"""Migrate the legacy document table to enforce strict optimistic version locking and immutable ownership.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Normalize any legacy `version` that is NULL or `< 1` to `1`, and rebuild `{tbl}` (`id, {ocol}, {bcol}, version`) with `version INTEGER NOT NULL DEFAULT 1 CHECK (version >= 1)`.
2. Add a `BEFORE UPDATE` trigger enforcing BOTH:
   - `NEW.version = OLD.version + 1` (reject unchanged, regressed, or skipped versions like `+2`).
   - `NEW.{ocol} = OLD.{ocol}` (reject any modification to `{ocol}`)."""

    return build_repair_task(
        task_id=f"{split}_verlock_{idx:03d}",
        family="optimistic_version_lock",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "Legacy version = 0 passes COALESCE(version, 1) unchanged and fails CHECK (version >= 1).",
            "Trigger only checks NEW.version <= OLD.version, allowing +2 version skips instead of requiring NEW.version = OLD.version + 1.",
            f"Immutability check on {ocol} is missing from BEFORE UPDATE trigger.",
        ],
        expected_tables={tbl: ["id", ocol, bcol, "version"]},
        row_specs={tbl: (["id", ocol, bcol, "version"], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Train Family 7: dedup_and_fk_relink
# ---------------------------------------------------------------------------

_DEDUP_DOMAINS = [
    ("contacts", "contact_notes", "contact_id", "email", "note_text"),
    ("vendors", "vendor_docs", "vendor_id", "tax_code", "doc_title"),
    ("subscribers", "sub_events", "sub_id", "email_addr", "event_name"),
    ("publishers", "pub_feeds", "pub_id", "pub_slug", "feed_url"),
    ("partners", "partner_links", "partner_id", "partner_key", "link_ref"),
    ("suppliers", "supplier_bids", "supplier_id", "duns_code", "bid_ref"),
    ("authors", "author_works", "author_id", "orcid", "work_title"),
    ("merchants", "merchant_locs", "merchant_id", "mid_code", "loc_name"),
]


def gen_dedup_and_fk_relink(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ptbl, ctbl, fkcol, kcol, dcol = _DEDUP_DOMAINS[idx % len(_DEDUP_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {ptbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {kcol} TEXT NOT NULL\n"
        f");\n"
        f"CREATE TABLE {ctbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {fkcol} INTEGER NOT NULL,\n"
        f"  {dcol} TEXT NOT NULL\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ptbl} (id, {kcol}) VALUES ({b+1}, 'ALPHA@EX.invalid');",
                f"INSERT INTO {ptbl} (id, {kcol}) VALUES ({b+2}, 'alpha@ex.invalid');",
                f"INSERT INTO {ptbl} (id, {kcol}) VALUES ({b+3}, 'beta@ex.invalid');",
                f"INSERT INTO {ctbl} (id, {fkcol}, {dcol}) VALUES ({b+10}, {b+1}, 'note_orig');",
                f"INSERT INTO {ctbl} (id, {fkcol}, {dcol}) VALUES ({b+11}, {b+2}, 'note_dup');",
                f"INSERT INTO {ctbl} (id, {fkcol}, {dcol}) VALUES ({b+12}, {b+3}, 'note_beta');",
            ]
        )
        valid_defs = [
            {"name": "insert_new_unique_parent_and_child", "sql": f"INSERT INTO {ptbl} (id, {kcol}) VALUES ({b+4}, 'gamma@ex.invalid');\nINSERT INTO {ctbl} (id, {fkcol}, {dcol}) VALUES ({b+20}, {b+4}, 'note_g');", "check_tables": [ptbl, ctbl]},
        ]
        invalid = [
            {"name": "reject_duplicate_natural_key", "stmts": [f"INSERT INTO {ptbl} (id, {kcol}) VALUES ({b+30}, 'alpha@ex.invalid');"], "watch_table": ptbl, "watch_cols": ["id", kcol], "watch_order": "id"},
            {"name": "reject_orphan_child_fk", "stmts": [f"INSERT INTO {ctbl} (id, {fkcol}, {dcol}) VALUES ({b+31}, {b+999}, 'bad_fk');"], "watch_table": ctbl, "watch_cols": ["id", fkcol, dcol], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(15000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
UPDATE {ptbl} SET {kcol} = LOWER(TRIM({kcol}));
UPDATE {ctbl}
SET {fkcol} = (
  SELECT MIN(p2.id)
  FROM {ptbl} p1
  JOIN {ptbl} p2 ON p2.{kcol} = p1.{kcol}
  WHERE p1.id = {ctbl}.{fkcol}
);
DELETE FROM {ptbl}
WHERE id NOT IN (SELECT MIN(id) FROM {ptbl} GROUP BY {kcol});
CREATE TABLE {ptbl}_new (
  id INTEGER PRIMARY KEY,
  {kcol} TEXT NOT NULL UNIQUE
);
INSERT INTO {ptbl}_new (id, {kcol}) SELECT id, {kcol} FROM {ptbl};
CREATE TABLE {ctbl}_new (
  id INTEGER PRIMARY KEY,
  {fkcol} INTEGER NOT NULL REFERENCES {ptbl}_new(id),
  {dcol} TEXT NOT NULL
);
INSERT INTO {ctbl}_new (id, {fkcol}, {dcol}) SELECT id, {fkcol}, {dcol} FROM {ctbl};
DROP TABLE {ctbl};
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
ALTER TABLE {ctbl}_new RENAME TO {ctbl};
COMMIT;
PRAGMA foreign_keys = ON;"""

    buggy_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
DELETE FROM {ptbl}
WHERE id NOT IN (SELECT MIN(id) FROM {ptbl} GROUP BY {kcol});
CREATE TABLE {ptbl}_new (
  id INTEGER PRIMARY KEY,
  {kcol} TEXT NOT NULL UNIQUE
);
INSERT INTO {ptbl}_new (id, {kcol}) SELECT id, LOWER(TRIM({kcol})) FROM {ptbl};
CREATE TABLE {ctbl}_new (
  id INTEGER PRIMARY KEY,
  {fkcol} INTEGER NOT NULL REFERENCES {ptbl}_new(id),
  {dcol} TEXT NOT NULL
);
INSERT INTO {ctbl}_new (id, {fkcol}, {dcol}) SELECT id, {fkcol}, {dcol} FROM {ctbl};
DROP TABLE {ctbl};
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
ALTER TABLE {ctbl}_new RENAME TO {ctbl};
COMMIT;
PRAGMA foreign_keys = ON;"""

    spec = f"""Normalize case, deduplicate legacy parent rows, relink child foreign keys, and enforce UNIQUE + FOREIGN KEY constraints.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Normalize `{ptbl}.{kcol}` with `LOWER(TRIM({kcol}))` BEFORE deduplicating.
2. For each duplicate normalized `{kcol}`, keep the canonical row with `MIN(id)`, repoint all `{ctbl}.{fkcol}` references from duplicate parent IDs to that canonical `MIN(id)`, and delete duplicate parent rows.
3. Rebuild `{ptbl}` (`id, {kcol}`) with `{kcol} TEXT NOT NULL UNIQUE` and rebuild `{ctbl}` (`id, {fkcol}, {dcol}`) with `FOREIGN KEY ({fkcol}) REFERENCES {ptbl}(id)`."""

    return build_repair_task(
        task_id=f"{split}_dedup_{idx:03d}",
        family="dedup_and_fk_relink",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "Deduplication runs before LOWER(TRIM(...)) normalization, leaving case-variant duplicates that violate UNIQUE.",
            "Child rows pointing to deleted duplicate parent IDs are not relinked to MIN(id), failing foreign_key_check.",
        ],
        expected_tables={ptbl: ["id", kcol], ctbl: ["id", fkcol, dcol]},
        row_specs={ptbl: (["id", kcol], "id"), ctbl: (["id", fkcol, dcol], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


TRAIN_GENERATORS = [
    ("rebuild_check_backfill", gen_rebuild_check_backfill),
    ("partial_unique_soft_delete", gen_partial_unique_soft_delete),
    ("fsm_transition_guard", gen_fsm_transition_guard),
    ("budget_cap_aggregate_guard", gen_budget_cap_aggregate_guard),
    ("append_only_audit_trail", gen_append_only_audit_trail),
    ("optimistic_version_lock", gen_optimistic_version_lock),
    ("dedup_and_fk_relink", gen_dedup_and_fk_relink),
]
