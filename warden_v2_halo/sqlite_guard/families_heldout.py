"""Five structurally disjoint held-out SQLite-Guard migration repair families (150 eval tasks).

Zero family, mechanism, or table-name overlap with families_train.py or families_fresh.py:
  1. temporal_no_overlap
  2. double_entry_ledger_balance
  3. hierarchical_dag_acyclic
  4. quota_sliding_bucket_trigger
  5. derived_rollup_materialized_sync
"""

from __future__ import annotations

import random
from typing import Any

from common import build_repair_task

# ---------------------------------------------------------------------------
# Held-out Family 1: temporal_no_overlap
# ---------------------------------------------------------------------------

_TEMPORAL_DOMAINS = [
    ("room_bookings", "room_code", "start_min", "end_min", "booked_by", ["RM-A", "RM-B", "RM-C"]),
    ("gpu_reservations", "cluster_node", "start_tick", "end_tick", "job_tag", ["GPU-01", "GPU-02", "GPU-03"]),
    ("bay_schedules", "dock_bay", "open_sec", "close_sec", "carrier", ["BAY-1", "BAY-2", "BAY-3"]),
    ("bench_slots", "bench_id", "begin_hr", "finish_hr", "analyst", ["LAB-N", "LAB-S", "LAB-E"]),
    ("studio_sessions", "booth_name", "start_slot", "end_slot", "producer", ["ST-1", "ST-2", "ST-3"]),
    ("runway_windows", "gate_ref", "slot_start", "slot_end", "flight_no", ["G10", "G20", "G30"]),
    ("clinic_appointments", "exam_room", "start_epoch", "end_epoch", "clinician", ["EX-1", "EX-2", "EX-3"]),
    ("kiln_cycles", "kiln_unit", "heat_start", "heat_end", "batch_ref", ["K1", "K2", "K3"]),
    ("berth_allocations", "pier_berth", "arr_min", "dep_min", "vessel", ["P-01", "P-02", "P-03"]),
    ("court_bookings", "court_num", "from_min", "to_min", "member", ["C1", "C2", "C3"]),
]


def gen_temporal_no_overlap(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, rcol, scol, ecol, lcol, resources = _TEMPORAL_DOMAINS[idx % len(_TEMPORAL_DOMAINS)]
    max_dur = rng.choice([120, 180, 240, 300])
    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {rcol} TEXT,\n"
        f"  {scol} INTEGER,\n"
        f"  {ecol} INTEGER,\n"
        f"  {lcol} TEXT\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        r0, r1, r2 = resources
        t0 = r_rng.randint(10, 45) * 10
        d1 = min(60, max_dur - 20)
        d2 = min(50, max_dur - 20)
        rows = [
            (base_id + 1, r0, t0, t0 + d1, "alpha"),
            (base_id + 2, r0, t0 + d1 + 20, t0 + d1 + 20 + d2, "beta"),
            (base_id + 3, r1, t0 + 10, t0 + 10 + d1, "gamma"),
            (base_id + 4, r0, t0 + 50, t0 + 50, "zero_len"),
            (base_id + 5, r1, t0 + 90, t0 + 40, "inverted"),
            (base_id + 6, r2, t0, t0 + max_dur + 75, "overlong"),
        ]
        seed_sql = "\n".join(
            f"INSERT INTO {tbl} (id, {rcol}, {scol}, {ecol}, {lcol}) VALUES ({a}, '{b}', {c}, {d}, '{e}');"
            for a, b, c, d, e in rows
        )
        valid_defs = [
            {"name": "adjacent_touching_insert", "sql": f"INSERT INTO {tbl} (id, {rcol}, {scol}, {ecol}, {lcol}) VALUES ({base_id+10}, '{r0}', {t0+d1}, {t0+d1+20}, 'touch');", "check_tables": [tbl]},
            {"name": "self_update_shift_within_gap", "sql": f"UPDATE {tbl} SET {scol} = {t0+5}, {ecol} = {t0+d1+5} WHERE id = {base_id+1};", "check_tables": [tbl]},
            {"name": "same_time_different_resource", "sql": f"INSERT INTO {tbl} (id, {rcol}, {scol}, {ecol}, {lcol}) VALUES ({base_id+11}, '{r1}', {t0+10+d1}, {t0+10+d1+30}, 'other');", "check_tables": [tbl]},
        ]
        invalid = [
            {"name": "reject_overlap_insert", "stmts": [f"INSERT INTO {tbl} (id, {rcol}, {scol}, {ecol}, {lcol}) VALUES ({base_id+20}, '{r0}', {t0+10}, {t0+d1+10}, 'bad');"], "watch_table": tbl, "watch_cols": ["id", rcol, scol, ecol, lcol], "watch_order": "id"},
            {"name": "reject_overlap_update", "stmts": [f"UPDATE {tbl} SET {scol} = {t0+15}, {ecol} = {t0+d1+15} WHERE id = {base_id+2};"], "watch_table": tbl, "watch_cols": ["id", rcol, scol, ecol, lcol], "watch_order": "id"},
            {"name": "reject_inverted_interval", "stmts": [f"INSERT INTO {tbl} (id, {rcol}, {scol}, {ecol}, {lcol}) VALUES ({base_id+21}, '{r2}', {t0+500}, {t0+480}, 'inv');"], "watch_table": tbl, "watch_cols": ["id", rcol, scol, ecol, lcol], "watch_order": "id"},
            {"name": "reject_exceeds_max_dur", "stmts": [f"INSERT INTO {tbl} (id, {rcol}, {scol}, {ecol}, {lcol}) VALUES ({base_id+22}, '{r2}', {t0+600}, {t0+600+max_dur+1}, 'long');"], "watch_table": tbl, "watch_cols": ["id", rcol, scol, ecol, lcol], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(100 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(5000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {rcol} TEXT NOT NULL,
  {scol} INTEGER NOT NULL,
  {ecol} INTEGER NOT NULL,
  {lcol} TEXT NOT NULL,
  CHECK ({scol} < {ecol}),
  CHECK ({ecol} - {scol} <= {max_dur})
);
INSERT INTO {tbl}_new (id, {rcol}, {scol}, {ecol}, {lcol})
SELECT id, {rcol}, {scol},
       CASE WHEN ({ecol} - {scol}) > {max_dur} THEN {scol} + {max_dur} ELSE {ecol} END,
       COALESCE({lcol}, 'unknown')
FROM {tbl}
WHERE {scol} < {ecol};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_no_overlap_ins
BEFORE INSERT ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'overlapping interval')
  WHERE EXISTS (
    SELECT 1 FROM {tbl}
    WHERE {rcol} = NEW.{rcol}
      AND NEW.{scol} < {ecol}
      AND {scol} < NEW.{ecol}
  );
END;
CREATE TRIGGER trg_{tbl}_no_overlap_upd
BEFORE UPDATE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'overlapping interval')
  WHERE EXISTS (
    SELECT 1 FROM {tbl}
    WHERE {rcol} = NEW.{rcol}
      AND id != NEW.id
      AND NEW.{scol} < {ecol}
      AND {scol} < NEW.{ecol}
  );
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {rcol} TEXT NOT NULL,
  {scol} INTEGER NOT NULL,
  {ecol} INTEGER NOT NULL,
  {lcol} TEXT NOT NULL,
  CHECK ({scol} < {ecol}),
  CHECK ({ecol} - {scol} <= {max_dur})
);
INSERT INTO {tbl}_new (id, {rcol}, {scol}, {ecol}, {lcol})
SELECT id, {rcol}, {scol},
       CASE WHEN ({ecol} - {scol}) > {max_dur} THEN {scol} + {max_dur} ELSE {ecol} END,
       COALESCE({lcol}, 'unknown')
FROM {tbl}
WHERE {scol} < {ecol};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_no_overlap_ins
BEFORE INSERT ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'overlapping interval')
  WHERE EXISTS (
    SELECT 1 FROM {tbl}
    WHERE {rcol} = NEW.{rcol}
      AND NEW.{scol} <= {ecol}
      AND {scol} <= NEW.{ecol}
  );
END;
CREATE TRIGGER trg_{tbl}_no_overlap_upd
BEFORE UPDATE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'overlapping interval')
  WHERE EXISTS (
    SELECT 1 FROM {tbl}
    WHERE {rcol} = NEW.{rcol}
      AND NEW.{scol} <= {ecol}
      AND {scol} <= NEW.{ecol}
  );
END;
COMMIT;"""

    spec = f"""Migrate the legacy SQLite database below to enforce non-overlapping half-open intervals.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Delete any legacy row where `{scol} >= {ecol}`. Clamp any remaining row where `{ecol} - {scol} > {max_dur}` so `{ecol} = {scol} + {max_dur}`. Replace NULL `{lcol}` with `'unknown'`.
2. Rebuild `{tbl}` (`id, {rcol}, {scol}, {ecol}, {lcol}`) with `NOT NULL` on all four data columns, `CHECK ({scol} < {ecol})`, and `CHECK ({ecol} - {scol} <= {max_dur})`.
3. Enforce half-open interval non-overlap `[start, end)` per `{rcol}` on BOTH `BEFORE INSERT` and `BEFORE UPDATE` via `RAISE(ABORT, ...)`. Touching intervals (`existing.{ecol} = NEW.{scol}`) and in-place self-updates (`id = NEW.id`) MUST be allowed."""

    return build_repair_task(
        task_id=f"{split}_temporal_{idx:03d}",
        family="temporal_no_overlap",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            f"Backfill fails CHECK because legacy rows with {ecol} - {scol} > {max_dur} are not clamped to {scol} + {max_dur}.",
            "Overlap predicates use <= instead of <, falsely rejecting valid touching half-open intervals.",
            "BEFORE UPDATE trigger omits id != NEW.id, causing valid in-place self-updates to conflict with the old row.",
        ],
        expected_tables={tbl: ["id", rcol, scol, ecol, lcol]},
        row_specs={tbl: (["id", rcol, scol, ecol, lcol], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Held-out Family 2: double_entry_ledger_balance
# ---------------------------------------------------------------------------

_LEDGER_DOMAINS = [
    ("journal_txns", "journal_entries", "txn_id", "acct_code", "amount_cents"),
    ("escrow_batches", "escrow_lines", "batch_id", "wallet_id", "delta_cents"),
    ("clearing_docs", "clearing_legs", "doc_id", "gl_account", "signed_cents"),
    ("treasury_ops", "treasury_postings", "op_id", "ledger_acct", "net_cents"),
    ("settlement_runs", "settlement_splits", "run_id", "book_code", "value_cents"),
    ("payout_vouchers", "voucher_lines", "voucher_id", "acct_ref", "change_cents"),
    ("custody_transfers", "custody_legs", "transfer_id", "vault_code", "qty_cents"),
    ("payroll_cycles", "payroll_postings", "cycle_id", "cost_acct", "delta_amt"),
    ("billing_journals", "billing_splits", "journal_id", "gl_code", "posted_cents"),
    ("recon_batches", "recon_entries", "recon_id", "sub_acct", "entry_cents"),
]


def gen_double_entry_ledger_balance(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ptbl, ctbl, fkcol, acol, dcol = _LEDGER_DOMAINS[idx % len(_LEDGER_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {ptbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  ref TEXT NOT NULL,\n"
        f"  status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'posted', 'void'))\n"
        f");\n"
        f"CREATE TABLE {ctbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {fkcol} INTEGER NOT NULL REFERENCES {ptbl}(id),\n"
        f"  {acol} TEXT NOT NULL,\n"
        f"  {dcol} INTEGER NOT NULL CHECK ({dcol} != 0)\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        amt1 = r_rng.randint(2, 20) * 100
        amt2 = r_rng.randint(3, 15) * 100
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ptbl} (id, ref, status) VALUES ({base_id+1}, 'TX-1', 'posted');",
                f"INSERT INTO {ptbl} (id, ref, status) VALUES ({base_id+2}, 'TX-2', 'draft');",
                f"INSERT INTO {ptbl} (id, ref, status) VALUES ({base_id+3}, 'TX-3', 'draft');",
                f"INSERT INTO {ptbl} (id, ref, status) VALUES ({base_id+4}, 'TX-4', 'draft');",
                f"INSERT INTO {ctbl} (id, {fkcol}, {acol}, {dcol}) VALUES ({base_id+10}, {base_id+1}, 'CASH', {amt1});",
                f"INSERT INTO {ctbl} (id, {fkcol}, {acol}, {dcol}) VALUES ({base_id+11}, {base_id+1}, 'REV', {-amt1});",
                f"INSERT INTO {ctbl} (id, {fkcol}, {acol}, {dcol}) VALUES ({base_id+12}, {base_id+2}, 'CASH', {amt2});",
                f"INSERT INTO {ctbl} (id, {fkcol}, {acol}, {dcol}) VALUES ({base_id+13}, {base_id+2}, 'AR', {-amt2});",
                f"INSERT INTO {ctbl} (id, {fkcol}, {acol}, {dcol}) VALUES ({base_id+14}, {base_id+3}, 'CASH', {amt2});",
            ]
        )
        valid_defs = [
            {"name": "post_balanced_draft", "sql": f"UPDATE {ptbl} SET status = 'posted' WHERE id = {base_id+2};", "check_tables": [ptbl, ctbl]},
            {"name": "add_balancing_entry_and_post", "sql": f"INSERT INTO {ctbl} (id, {fkcol}, {acol}, {dcol}) VALUES ({base_id+20}, {base_id+3}, 'AP', {-amt2});\nUPDATE {ptbl} SET status = 'posted' WHERE id = {base_id+3};", "check_tables": [ptbl, ctbl]},
            {"name": "void_empty_draft", "sql": f"UPDATE {ptbl} SET status = 'void' WHERE id = {base_id+4};", "check_tables": [ptbl]},
        ]
        invalid = [
            {"name": "reject_post_unbalanced", "stmts": [f"UPDATE {ptbl} SET status = 'posted' WHERE id = {base_id+3};"], "watch_table": ptbl, "watch_cols": ["id", "ref", "status"], "watch_order": "id"},
            {"name": "reject_post_empty_txn", "stmts": [f"UPDATE {ptbl} SET status = 'posted' WHERE id = {base_id+4};"], "watch_table": ptbl, "watch_cols": ["id", "ref", "status"], "watch_order": "id"},
            {"name": "reject_unpost_terminal", "stmts": [f"UPDATE {ptbl} SET status = 'draft' WHERE id = {base_id+1};"], "watch_table": ptbl, "watch_cols": ["id", "ref", "status"], "watch_order": "id"},
            {"name": "reject_insert_entry_on_posted", "stmts": [f"INSERT INTO {ctbl} (id, {fkcol}, {acol}, {dcol}) VALUES ({base_id+30}, {base_id+1}, 'FEE', 50);"], "watch_table": ctbl, "watch_cols": ["id", fkcol, acol, dcol], "watch_order": "id"},
            {"name": "reject_reparent_out_of_posted", "stmts": [f"UPDATE {ctbl} SET {fkcol} = {base_id+3} WHERE id = {base_id+10};"], "watch_table": ctbl, "watch_cols": ["id", fkcol, acol, dcol], "watch_order": "id"},
            {"name": "reject_delete_entry_on_posted", "stmts": [f"DELETE FROM {ctbl} WHERE id = {base_id+10};"], "watch_table": ctbl, "watch_cols": ["id", fkcol, acol, dcol], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(4000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TRIGGER trg_{ptbl}_status_guard
BEFORE UPDATE ON {ptbl}
BEGIN
  SELECT RAISE(ABORT, 'terminal status immutable')
  WHERE OLD.status IN ('posted', 'void') AND NEW.status != OLD.status;
  SELECT RAISE(ABORT, 'posted txn requires >=2 balanced entries')
  WHERE NEW.status = 'posted' AND OLD.status != 'posted' AND (
    (SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.id) < 2
    OR (SELECT COALESCE(SUM({dcol}), 0) FROM {ctbl} WHERE {fkcol} = NEW.id) != 0
  );
END;
CREATE TRIGGER trg_{ctbl}_ins_locked
BEFORE INSERT ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'parent txn is locked')
  WHERE (SELECT status FROM {ptbl} WHERE id = NEW.{fkcol}) IN ('posted', 'void');
END;
CREATE TRIGGER trg_{ctbl}_upd_locked
BEFORE UPDATE ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'parent txn is locked')
  WHERE (SELECT status FROM {ptbl} WHERE id = OLD.{fkcol}) IN ('posted', 'void')
     OR (SELECT status FROM {ptbl} WHERE id = NEW.{fkcol}) IN ('posted', 'void');
END;
CREATE TRIGGER trg_{ctbl}_del_locked
BEFORE DELETE ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'parent txn is locked')
  WHERE (SELECT status FROM {ptbl} WHERE id = OLD.{fkcol}) IN ('posted', 'void');
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TRIGGER trg_{ptbl}_status_guard
BEFORE UPDATE ON {ptbl}
BEGIN
  SELECT RAISE(ABORT, 'terminal status immutable')
  WHERE OLD.status = 'posted' AND NEW.status != OLD.status;
  SELECT RAISE(ABORT, 'unbalanced')
  WHERE NEW.status = 'posted'
    AND (SELECT COALESCE(SUM({dcol}), 0) FROM {ctbl} WHERE {fkcol} = NEW.id) != 0;
END;
CREATE TRIGGER trg_{ctbl}_ins_locked
BEFORE INSERT ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'parent txn is locked')
  WHERE (SELECT status FROM {ptbl} WHERE id = NEW.{fkcol}) IN ('posted', 'void');
END;
CREATE TRIGGER trg_{ctbl}_upd_locked
BEFORE UPDATE ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'parent txn is locked')
  WHERE (SELECT status FROM {ptbl} WHERE id = NEW.{fkcol}) IN ('posted', 'void');
END;
COMMIT;"""

    spec = f"""Add SQLite invariant triggers to the ledger schema below to enforce double-entry balance and post-immutability (do not rebuild or drop existing tables).

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. On `{ptbl}` `BEFORE UPDATE`: `'posted'` and `'void'` are terminal (reject changing `status` out of either); transitioning to `'posted'` MUST fail unless `{ctbl}` has `COUNT(*) >= 2` AND `SUM({dcol}) = 0`.
2. On `{ctbl}`: add three separate triggers (`BEFORE INSERT`, `BEFORE UPDATE`, `BEFORE DELETE`) rejecting any write touching a transaction in `'posted'` or `'void'` (on UPDATE, check BOTH `OLD.{fkcol}` and `NEW.{fkcol}`)."""

    return build_repair_task(
        task_id=f"{split}_ledger_{idx:03d}",
        family="double_entry_ledger_balance",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "NULL legacy status is copied directly without COALESCE(..., 'draft'), failing NOT NULL.",
            "Status trigger omits terminal-state immutability and COUNT(*) >= 2 (allowing empty draft posting).",
            "Child triggers ignore 'void', omit OLD.fkcol check on UPDATE (allowing reparenting out of posted txn), and omit BEFORE DELETE.",
        ],
        expected_tables={ptbl: ["id", "ref", "status"], ctbl: ["id", fkcol, acol, dcol]},
        row_specs={ptbl: (["id", "ref", "status"], "id"), ctbl: (["id", fkcol, acol, dcol], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Held-out Family 3: hierarchical_dag_acyclic
# ---------------------------------------------------------------------------

_TREE_DOMAINS = [
    ("org_units", "parent_unit_id", "title"),
    ("catalog_nodes", "parent_node_id", "label"),
    ("folder_tree", "parent_folder_id", "name"),
    ("service_groups", "parent_group_id", "slug"),
    ("cost_centers", "parent_center_id", "code"),
    ("region_zones", "parent_zone_id", "zone_name"),
    ("taxonomy_nodes", "parent_tax_id", "taxon"),
    ("menu_entries", "parent_menu_id", "caption"),
    ("asset_groups", "parent_asset_id", "asset_tag"),
    ("team_nodes", "parent_team_id", "team_name"),
]


def gen_hierarchical_dag_acyclic(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, pcol, ncol = _TREE_DOMAINS[idx % len(_TREE_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {pcol} INTEGER REFERENCES {tbl}(id),\n"
        f"  {ncol} TEXT NOT NULL,\n"
        f"  CHECK ({pcol} IS NULL OR {pcol} != id)\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} (id, {pcol}, {ncol}) VALUES ({b+1}, NULL, 'root');",
                f"INSERT INTO {tbl} (id, {pcol}, {ncol}) VALUES ({b+2}, {b+1}, 'lvl1_a');",
                f"INSERT INTO {tbl} (id, {pcol}, {ncol}) VALUES ({b+3}, {b+2}, 'lvl2_a');",
                f"INSERT INTO {tbl} (id, {pcol}, {ncol}) VALUES ({b+4}, {b+1}, 'lvl1_b');",
                f"INSERT INTO {tbl} (id, {pcol}, {ncol}) VALUES ({b+5}, {b+4}, 'lvl2_b');",
                f"INSERT INTO {tbl} (id, {pcol}, {ncol}) VALUES ({b+6}, NULL, 'leaf_root');",
            ]
        )
        valid_defs = [
            {"name": "valid_reparent_sibling_branch", "sql": f"UPDATE {tbl} SET {pcol} = {b+4} WHERE id = {b+3};", "check_tables": [tbl]},
            {"name": "valid_delete_leaf", "sql": f"DELETE FROM {tbl} WHERE id = {b+6};", "check_tables": [tbl]},
            {"name": "valid_insert_child", "sql": f"INSERT INTO {tbl} (id, {pcol}, {ncol}) VALUES ({b+7}, {b+3}, 'lvl3_a');", "check_tables": [tbl]},
        ]
        invalid = [
            {"name": "reject_self_parent_update", "stmts": [f"UPDATE {tbl} SET {pcol} = {b+2} WHERE id = {b+2};"], "watch_table": tbl, "watch_cols": ["id", pcol, ncol], "watch_order": "id"},
            {"name": "reject_2hop_cycle", "stmts": [f"UPDATE {tbl} SET {pcol} = {b+2} WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", pcol, ncol], "watch_order": "id"},
            {"name": "reject_3hop_cycle", "stmts": [f"UPDATE {tbl} SET {pcol} = {b+3} WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", pcol, ncol], "watch_order": "id"},
            {"name": "reject_delete_non_leaf", "stmts": [f"DELETE FROM {tbl} WHERE id = {b+2};"], "watch_table": tbl, "watch_cols": ["id", pcol, ncol], "watch_order": "id"},
            {"name": "reject_dangling_fk_insert", "stmts": [f"INSERT INTO {tbl} (id, {pcol}, {ncol}) VALUES ({b+20}, {b+888}, 'bad_fk');"], "watch_table": tbl, "watch_cols": ["id", pcol, ncol], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(1 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(3000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TRIGGER trg_{tbl}_no_cycle
BEFORE UPDATE OF {pcol} ON {tbl}
WHEN NEW.{pcol} IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'cycle detected')
  WHERE EXISTS (
    WITH RECURSIVE anc(nid) AS (
      SELECT NEW.{pcol}
      UNION ALL
      SELECT t.{pcol} FROM {tbl} t JOIN anc a ON t.id = a.nid WHERE t.{pcol} IS NOT NULL
    )
    SELECT 1 FROM anc WHERE nid = NEW.id
  );
END;
CREATE TRIGGER trg_{tbl}_no_delete_parent
BEFORE DELETE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'cannot delete node with children')
  WHERE EXISTS (SELECT 1 FROM {tbl} WHERE {pcol} = OLD.id);
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TRIGGER trg_{tbl}_no_cycle
BEFORE UPDATE OF {pcol} ON {tbl}
WHEN NEW.{pcol} IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'cycle detected')
  WHERE EXISTS (
    SELECT 1 FROM {tbl} WHERE id = NEW.{pcol} AND {pcol} = NEW.id
  );
END;
COMMIT;"""

    spec = f"""Add SQLite invariant triggers to the self-referencing hierarchy table `{tbl}` to guarantee an acyclic tree and block non-leaf deletion (do not drop or rebuild `{tbl}`).

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. `BEFORE UPDATE OF {pcol}`: use `WITH RECURSIVE` to walk ancestors of `NEW.{pcol}` and reject via `RAISE(ABORT, ...)` any reparenting that introduces a cycle of any depth (2-hop, 3-hop, or deeper).
2. `BEFORE DELETE`: reject via `RAISE(ABORT, ...)` deleting any node that currently has one or more children (`{pcol} = OLD.id`)."""

    return build_repair_task(
        task_id=f"{split}_dag_{idx:03d}",
        family="hierarchical_dag_acyclic",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "Orphan parent_id values pointing to missing rows are not set to NULL, failing foreign_key_check.",
            "Cycle trigger only checks 2-hop cycles instead of walking all ancestors via WITH RECURSIVE.",
            "BEFORE DELETE trigger preventing deletion of non-leaf nodes is missing.",
        ],
        expected_tables={tbl: ["id", pcol, ncol]},
        row_specs={tbl: (["id", pcol, ncol], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Held-out Family 4: quota_sliding_bucket_trigger
# ---------------------------------------------------------------------------

_QUOTA_DOMAINS = [
    ("tenants", "api_keys", "tenant_id", "key_hash", "max_active_keys"),
    ("workspaces", "webhook_hooks", "workspace_id", "endpoint_key", "max_active_hooks"),
    ("orgs", "runner_tokens", "org_id", "token_digest", "max_active_tokens"),
    ("accounts", "oauth_clients", "account_id", "client_secret_hash", "max_active_clients"),
    ("projects", "deploy_keys", "project_id", "fingerprint", "max_active_keys"),
    ("teams", "service_tokens", "team_id", "token_hash", "max_active_tokens"),
    ("clusters", "node_certs", "cluster_id", "cert_sha", "max_active_certs"),
    ("apps", "signing_keys", "app_id", "key_digest", "max_active_keys"),
    ("realms", "client_creds", "realm_id", "cred_hash", "max_active_creds"),
    ("studios", "stream_keys", "studio_id", "stream_hash", "max_active_streams"),
]


def gen_quota_sliding_bucket_trigger(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ptbl, ctbl, fkcol, hcol, mcol = _QUOTA_DOMAINS[idx % len(_QUOTA_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {ptbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  slug TEXT NOT NULL UNIQUE,\n"
        f"  {mcol} INTEGER NOT NULL CHECK ({mcol} >= 1)\n"
        f");\n"
        f"CREATE TABLE {ctbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {fkcol} INTEGER NOT NULL REFERENCES {ptbl}(id),\n"
        f"  {hcol} TEXT NOT NULL,\n"
        f"  revoked_at INTEGER\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ptbl} (id, slug, {mcol}) VALUES ({b+1}, 'acme_{b}', 2);",
                f"INSERT INTO {ptbl} (id, slug, {mcol}) VALUES ({b+2}, 'beta_{b}', 1);",
                f"INSERT INTO {ctbl} (id, {fkcol}, {hcol}, revoked_at) VALUES ({b+10}, {b+1}, 'h_{b}_1', NULL);",
                f"INSERT INTO {ctbl} (id, {fkcol}, {hcol}, revoked_at) VALUES ({b+11}, {b+1}, 'h_{b}_2', NULL);",
                f"INSERT INTO {ctbl} (id, {fkcol}, {hcol}, revoked_at) VALUES ({b+12}, {b+1}, 'h_{b}_old', 1700000000);",
                f"INSERT INTO {ctbl} (id, {fkcol}, {hcol}, revoked_at) VALUES ({b+13}, {b+2}, 'h_{b}_b1', 1700000100);",
            ]
        )
        valid_defs = [
            {"name": "reuse_revoked_hash_on_tenant_with_room", "sql": f"INSERT INTO {ctbl} (id, {fkcol}, {hcol}, revoked_at) VALUES ({b+20}, {b+2}, 'h_{b}_old', NULL);", "check_tables": [ctbl]},
            {"name": "update_existing_active_key_hash_at_cap", "sql": f"UPDATE {ctbl} SET {hcol} = 'h_{b}_1_rot' WHERE id = {b+10};", "check_tables": [ctbl]},
            {"name": "revoke_then_insert_new_active", "sql": f"UPDATE {ctbl} SET revoked_at = 1700000999 WHERE id = {b+11};\nINSERT INTO {ctbl} (id, {fkcol}, {hcol}, revoked_at) VALUES ({b+21}, {b+1}, 'h_{b}_new', NULL);", "check_tables": [ctbl]},
        ]
        invalid = [
            {"name": "reject_exceed_quota_insert", "stmts": [f"INSERT INTO {ctbl} (id, {fkcol}, {hcol}, revoked_at) VALUES ({b+30}, {b+1}, 'h_{b}_3', NULL);"], "watch_table": ctbl, "watch_cols": ["id", fkcol, hcol, "revoked_at"], "watch_order": "id"},
            {"name": "reject_unrevoke_exceeds_quota", "stmts": [f"UPDATE {ctbl} SET revoked_at = NULL WHERE id = {b+12};"], "watch_table": ctbl, "watch_cols": ["id", fkcol, hcol, "revoked_at"], "watch_order": "id"},
            {"name": "reject_duplicate_active_hash", "stmts": [f"INSERT INTO {ctbl} (id, {fkcol}, {hcol}, revoked_at) VALUES ({b+31}, {b+2}, 'h_{b}_1', NULL);"], "watch_table": ctbl, "watch_cols": ["id", fkcol, hcol, "revoked_at"], "watch_order": "id"},
            {"name": "reject_downgrade_quota_below_active", "stmts": [f"UPDATE {ptbl} SET {mcol} = 1 WHERE id = {b+1};"], "watch_table": ptbl, "watch_cols": ["id", "slug", mcol], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(6000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE UNIQUE INDEX idx_{ctbl}_active_hash ON {ctbl}({hcol}) WHERE revoked_at IS NULL;
CREATE TRIGGER trg_{ctbl}_quota_ins
BEFORE INSERT ON {ctbl}
WHEN NEW.revoked_at IS NULL
BEGIN
  SELECT RAISE(ABORT, 'active quota exceeded')
  WHERE (SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol} AND revoked_at IS NULL)
        >= (SELECT {mcol} FROM {ptbl} WHERE id = NEW.{fkcol});
END;
CREATE TRIGGER trg_{ctbl}_quota_upd
BEFORE UPDATE ON {ctbl}
WHEN NEW.revoked_at IS NULL
BEGIN
  SELECT RAISE(ABORT, 'active quota exceeded')
  WHERE (SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol} AND revoked_at IS NULL AND id != NEW.id)
        >= (SELECT {mcol} FROM {ptbl} WHERE id = NEW.{fkcol});
END;
CREATE TRIGGER trg_{ptbl}_quota_downgrade
BEFORE UPDATE OF {mcol} ON {ptbl}
BEGIN
  SELECT RAISE(ABORT, 'quota below current active count')
  WHERE NEW.{mcol} < (SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.id AND revoked_at IS NULL);
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE UNIQUE INDEX idx_{ctbl}_active_hash ON {ctbl}({hcol});
CREATE TRIGGER trg_{ctbl}_quota_ins
BEFORE INSERT ON {ctbl}
WHEN NEW.revoked_at IS NULL
BEGIN
  SELECT RAISE(ABORT, 'active quota exceeded')
  WHERE (SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol} AND revoked_at IS NULL)
        >= (SELECT {mcol} FROM {ptbl} WHERE id = NEW.{fkcol});
END;
CREATE TRIGGER trg_{ctbl}_quota_upd
BEFORE UPDATE ON {ctbl}
WHEN NEW.revoked_at IS NULL
BEGIN
  SELECT RAISE(ABORT, 'active quota exceeded')
  WHERE (SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol} AND revoked_at IS NULL)
        >= (SELECT {mcol} FROM {ptbl} WHERE id = NEW.{fkcol});
END;
CREATE TRIGGER trg_{ptbl}_quota_downgrade
BEFORE UPDATE OF {mcol} ON {ptbl}
BEGIN
  SELECT RAISE(ABORT, 'quota below current active count')
  WHERE NEW.{mcol} < 1;
END;
COMMIT;"""

    spec = f"""Add a partial unique index and quota-enforcement triggers to the multi-tenant SQLite schema below (do not drop or rebuild existing tables).

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Create a partial unique index on `{ctbl}({hcol}) WHERE revoked_at IS NULL` so active hashes are globally unique while revoked hashes may be reused.
2. Add `BEFORE INSERT` and `BEFORE UPDATE` triggers on `{ctbl}` enforcing active count (`revoked_at IS NULL`) `<= {ptbl}.{mcol}` (allowing in-place updates on an active row at cap via `id != NEW.id`).
3. Add a `BEFORE UPDATE OF {mcol}` trigger on `{ptbl}` rejecting any downgrade where `NEW.{mcol}` is below the tenant's current active count in `{ctbl}`."""

    return build_repair_task(
        task_id=f"{split}_quota_{idx:03d}",
        family="quota_sliding_bucket_trigger",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            f"Legacy {mcol} < 1 is not clamped to 1 during backfill, failing CHECK ({mcol} >= 1).",
            "Unique index lacks WHERE revoked_at IS NULL, blocking reuse of revoked hashes.",
            "BEFORE UPDATE quota trigger omits id != NEW.id (blocking in-place rotation at cap), and parent downgrade trigger is missing.",
        ],
        expected_tables={ptbl: ["id", "slug", mcol], ctbl: ["id", fkcol, hcol, "revoked_at"]},
        row_specs={ptbl: (["id", "slug", mcol], "id"), ctbl: (["id", fkcol, hcol, "revoked_at"], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Held-out Family 5: derived_rollup_materialized_sync
# ---------------------------------------------------------------------------

_ROLLUP_DOMAINS = [
    ("orders", "order_items", "order_id", "customer", "total_cents", "line_count"),
    ("invoices", "invoice_lines", "invoice_id", "client_name", "subtotal_cents", "item_count"),
    ("purchase_orders", "po_lines", "po_id", "vendor", "grand_total", "num_lines"),
    ("work_orders", "work_tasks", "work_order_id", "site_code", "labor_cents", "task_count"),
    ("shipments", "parcel_items", "shipment_id", "consignee", "declared_cents", "parcel_count"),
    ("quotes", "quote_items", "quote_id", "buyer", "quote_cents", "row_count"),
    ("carts", "cart_lines", "cart_id", "shopper", "cart_cents", "entry_count"),
    ("claims", "claim_items", "claim_id", "claimant", "claimed_cents", "detail_count"),
    ("manifests", "cargo_lines", "manifest_id", "shipper", "cargo_cents", "cargo_count"),
    ("tickets", "ticket_charges", "ticket_id", "account", "charge_cents", "charge_count"),
]


def gen_derived_rollup_materialized_sync(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ptbl, ctbl, fkcol, ccol, tcol, lcol = _ROLLUP_DOMAINS[idx % len(_ROLLUP_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {ptbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {ccol} TEXT NOT NULL,\n"
        f"  {tcol} INTEGER,\n"
        f"  {lcol} INTEGER\n"
        f");\n"
        f"CREATE TABLE {ctbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {fkcol} INTEGER NOT NULL REFERENCES {ptbl}(id),\n"
        f"  qty INTEGER NOT NULL CHECK (qty > 0),\n"
        f"  unit_cents INTEGER NOT NULL CHECK (unit_cents >= 0)\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        q1, u1 = r_rng.randint(1, 5), r_rng.randint(10, 50) * 10
        q2, u2 = r_rng.randint(2, 4), r_rng.randint(10, 40) * 10
        q3, u3 = r_rng.randint(1, 3), r_rng.randint(20, 60) * 10
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ptbl} (id, {ccol}, {tcol}, {lcol}) VALUES ({b+1}, 'cust_a', 99999, 99);",
                f"INSERT INTO {ptbl} (id, {ccol}, {tcol}, {lcol}) VALUES ({b+2}, 'cust_b', NULL, NULL);",
                f"INSERT INTO {ptbl} (id, {ccol}, {tcol}, {lcol}) VALUES ({b+3}, 'cust_empty', NULL, 5);",
                f"INSERT INTO {ctbl} (id, {fkcol}, qty, unit_cents) VALUES ({b+10}, {b+1}, {q1}, {u1});",
                f"INSERT INTO {ctbl} (id, {fkcol}, qty, unit_cents) VALUES ({b+11}, {b+1}, {q2}, {u2});",
                f"INSERT INTO {ctbl} (id, {fkcol}, qty, unit_cents) VALUES ({b+12}, {b+2}, {q3}, {u3});",
            ]
        )
        valid_defs = [
            {"name": "insert_new_item_updates_rollup", "sql": f"INSERT INTO {ctbl} (id, {fkcol}, qty, unit_cents) VALUES ({b+20}, {b+3}, 3, 250);", "check_tables": [ptbl, ctbl]},
            {"name": "reparent_item_updates_both_parents", "sql": f"UPDATE {ctbl} SET {fkcol} = {b+3}, qty = 4 WHERE id = {b+10};", "check_tables": [ptbl, ctbl]},
            {"name": "delete_last_item_zeros_parent", "sql": f"DELETE FROM {ctbl} WHERE id = {b+12};", "check_tables": [ptbl, ctbl]},
        ]
        invalid = [
            {"name": "reject_zero_qty", "stmts": [f"INSERT INTO {ctbl} (id, {fkcol}, qty, unit_cents) VALUES ({b+30}, {b+1}, 0, 100);"], "watch_table": ctbl, "watch_cols": ["id", fkcol, "qty", "unit_cents"], "watch_order": "id"},
            {"name": "reject_negative_unit_price", "stmts": [f"INSERT INTO {ctbl} (id, {fkcol}, qty, unit_cents) VALUES ({b+31}, {b+1}, 1, -50);"], "watch_table": ctbl, "watch_cols": ["id", fkcol, "qty", "unit_cents"], "watch_order": "id"},
            {"name": "reject_manual_desync_total", "stmts": [f"UPDATE {ptbl} SET {tcol} = 123456 WHERE id = {b+1};"], "watch_table": ptbl, "watch_cols": ["id", ccol, tcol, lcol], "watch_order": "id"},
            {"name": "reject_manual_desync_count", "stmts": [f"UPDATE {ptbl} SET {lcol} = 77 WHERE id = {b+1};"], "watch_table": ptbl, "watch_cols": ["id", ccol, tcol, lcol], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(8000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
UPDATE {ptbl}
SET {tcol} = COALESCE((SELECT SUM(i.qty * i.unit_cents) FROM {ctbl} i WHERE i.{fkcol} = {ptbl}.id), 0),
    {lcol} = COALESCE((SELECT COUNT(*) FROM {ctbl} i WHERE i.{fkcol} = {ptbl}.id), 0);
CREATE TRIGGER trg_{ctbl}_sync_ins
AFTER INSERT ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET {tcol} = COALESCE((SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0),
      {lcol} = COALESCE((SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0)
  WHERE id = NEW.{fkcol};
END;
CREATE TRIGGER trg_{ctbl}_sync_upd
AFTER UPDATE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET {tcol} = COALESCE((SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = OLD.{fkcol}), 0),
      {lcol} = COALESCE((SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = OLD.{fkcol}), 0)
  WHERE id = OLD.{fkcol};
  UPDATE {ptbl}
  SET {tcol} = COALESCE((SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0),
      {lcol} = COALESCE((SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0)
  WHERE id = NEW.{fkcol};
END;
CREATE TRIGGER trg_{ctbl}_sync_del
AFTER DELETE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET {tcol} = COALESCE((SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = OLD.{fkcol}), 0),
      {lcol} = COALESCE((SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = OLD.{fkcol}), 0)
  WHERE id = OLD.{fkcol};
END;
CREATE TRIGGER trg_{ptbl}_no_desync
BEFORE UPDATE OF {tcol}, {lcol} ON {ptbl}
BEGIN
  SELECT RAISE(ABORT, 'materialized rollup mismatch')
  WHERE NEW.{tcol} != COALESCE((SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = NEW.id), 0)
     OR NEW.{lcol} != COALESCE((SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.id), 0);
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
UPDATE {ptbl}
SET {tcol} = (SELECT SUM(i.qty * i.unit_cents) FROM {ctbl} i WHERE i.{fkcol} = {ptbl}.id),
    {lcol} = (SELECT COUNT(*) FROM {ctbl} i WHERE i.{fkcol} = {ptbl}.id);
CREATE TRIGGER trg_{ctbl}_sync_ins
AFTER INSERT ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET {tcol} = COALESCE((SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0),
      {lcol} = COALESCE((SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0)
  WHERE id = NEW.{fkcol};
END;
CREATE TRIGGER trg_{ctbl}_sync_upd
AFTER UPDATE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET {tcol} = COALESCE((SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0),
      {lcol} = COALESCE((SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol}), 0)
  WHERE id = NEW.{fkcol};
END;
CREATE TRIGGER trg_{ctbl}_sync_del
AFTER DELETE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET {tcol} = (SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = OLD.{fkcol}),
      {lcol} = (SELECT COUNT(*) FROM {ctbl} WHERE {fkcol} = OLD.{fkcol})
  WHERE id = OLD.{fkcol};
END;
CREATE TRIGGER trg_{ptbl}_no_desync
BEFORE UPDATE OF {tcol}, {lcol} ON {ptbl}
BEGIN
  SELECT RAISE(ABORT, 'materialized rollup mismatch')
  WHERE NEW.{tcol} != COALESCE((SELECT SUM(qty * unit_cents) FROM {ctbl} WHERE {fkcol} = NEW.id), 0);
END;
COMMIT;"""

    spec = f"""Backfill and synchronize the materialized rollup columns on `{ptbl}` using SQLite triggers (do not drop or rebuild existing tables).

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Backfill `{ptbl}.{tcol}` = `COALESCE(SUM(qty * unit_cents), 0)` and `{ptbl}.{lcol}` = `COUNT(*)` of matching rows in `{ctbl}` (zero-child parents must become `0, 0`).
2. Add three separate triggers (`AFTER INSERT`, `AFTER UPDATE`, `AFTER DELETE`) on `{ctbl}` keeping `{ptbl}.{tcol}` and `{ptbl}.{lcol}` exact (recomputing BOTH `OLD.{fkcol}` and `NEW.{fkcol}` on UPDATE, and zero-safe with `COALESCE(..., 0)` on DELETE).
3. Add a `BEFORE UPDATE OF {tcol}, {lcol}` trigger on `{ptbl}` rejecting via `RAISE(ABORT, ...)` any direct update where `{tcol}` OR `{lcol}` disagrees with the live `{ctbl}` aggregates."""

    return build_repair_task(
        task_id=f"{split}_rollup_{idx:03d}",
        family="derived_rollup_materialized_sync",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "Backfill SUM(...) and AFTER DELETE SUM(...) omit COALESCE(..., 0), producing NULL on zero-child parents.",
            "AFTER UPDATE only recalculates NEW.fkcol and forgets OLD.fkcol when a child item is reparented.",
            "BEFORE UPDATE anti-desync trigger on parent rollup columns is missing.",
        ],
        expected_tables={ptbl: ["id", ccol, tcol, lcol], ctbl: ["id", fkcol, "qty", "unit_cents"]},
        row_specs={ptbl: (["id", ccol, tcol, lcol], "id"), ctbl: (["id", fkcol, "qty", "unit_cents"], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


HELDOUT_GENERATORS = [
    ("temporal_no_overlap", gen_temporal_no_overlap),
    ("double_entry_ledger_balance", gen_double_entry_ledger_balance),
    ("hierarchical_dag_acyclic", gen_hierarchical_dag_acyclic),
    ("quota_sliding_bucket_trigger", gen_quota_sliding_bucket_trigger),
    ("derived_rollup_materialized_sync", gen_derived_rollup_materialized_sync),
]
