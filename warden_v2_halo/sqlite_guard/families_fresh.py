"""Three completely unseen --fresh-seed SQLite-Guard families (never in train or eval_heldout).

Zero family, mechanism, or table-name overlap with families_train.py or families_heldout.py:
  1. expiry_tombstone_archive         : archive-on-delete trigger + locked-row delete guard + no tombstone reuse
  2. role_separation_of_duties        : 4-eyes approval CHECK + approval completeness trigger + immutable author
  3. inventory_reservation_conservation : reserved backfill + CHECK(reserved<=on_hand) + atomic reservation sync
"""

from __future__ import annotations

import random
from typing import Any

from common import build_repair_task

# ---------------------------------------------------------------------------
# Fresh Family 1: expiry_tombstone_archive
# ---------------------------------------------------------------------------

_TOMB_DOMAINS = [
    ("active_leases", "leases_archive", "lease_key"),
    ("active_certs", "certs_archive", "serial_key"),
    ("active_licenses", "licenses_archive", "license_key"),
    ("active_sessions", "sessions_archive", "session_key"),
]


def gen_expiry_tombstone_archive(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, atbl, kcol = _TOMB_DOMAINS[idx % len(_TOMB_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {kcol} TEXT NOT NULL UNIQUE,\n"
        f"  locked INTEGER\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} (id, {kcol}, locked) VALUES ({b+1}, 'k_open_{b}', 0);",
                f"INSERT INTO {tbl} (id, {kcol}, locked) VALUES ({b+2}, 'k_lock_{b}', 1);",
                f"INSERT INTO {tbl} (id, {kcol}, locked) VALUES ({b+3}, 'k_null_{b}', NULL);",
            ]
        )
        valid_defs = [
            {"name": "delete_unlocked_archives_row", "sql": f"DELETE FROM {tbl} WHERE id = {b+1};", "check_tables": [tbl, atbl]},
            {"name": "insert_fresh_key", "sql": f"INSERT INTO {tbl} (id, {kcol}, locked) VALUES ({b+10}, 'k_fresh_{b}', 0);", "check_tables": [tbl, atbl]},
        ]
        invalid = [
            {"name": "reject_delete_locked_row", "stmts": [f"DELETE FROM {tbl} WHERE id = {b+2};"], "watch_table": tbl, "watch_cols": ["id", kcol, "locked"], "watch_order": "id"},
            {"name": "reject_reinsert_archived_key", "stmts": [f"DELETE FROM {tbl} WHERE id = {b+1};", f"INSERT INTO {tbl} (id, {kcol}, locked) VALUES ({b+20}, 'k_open_{b}', 0);"], "watch_table": tbl, "watch_cols": ["id", kcol, "locked"], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(20000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {kcol} TEXT NOT NULL UNIQUE,
  locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1))
);
INSERT INTO {tbl}_new (id, {kcol}, locked)
SELECT id, {kcol}, COALESCE(locked, 0) FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TABLE {atbl} (
  orig_id INTEGER PRIMARY KEY,
  {kcol} TEXT NOT NULL UNIQUE
);
CREATE TRIGGER trg_{tbl}_del_guard
BEFORE DELETE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'cannot delete locked row') WHERE OLD.locked = 1;
END;
CREATE TRIGGER trg_{tbl}_archive_del
AFTER DELETE ON {tbl}
BEGIN
  INSERT INTO {atbl} (orig_id, {kcol}) VALUES (OLD.id, OLD.{kcol});
END;
CREATE TRIGGER trg_{tbl}_no_tombstone_reuse
BEFORE INSERT ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'key is archived tombstone')
  WHERE EXISTS (SELECT 1 FROM {atbl} WHERE {kcol} = NEW.{kcol});
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {kcol} TEXT NOT NULL UNIQUE,
  locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1))
);
INSERT INTO {tbl}_new (id, {kcol}, locked)
SELECT id, {kcol}, locked FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TABLE {atbl} (
  orig_id INTEGER PRIMARY KEY,
  {kcol} TEXT NOT NULL UNIQUE
);
CREATE TRIGGER trg_{tbl}_archive_del
AFTER DELETE ON {tbl}
BEGIN
  INSERT INTO {atbl} (orig_id, {kcol}) VALUES (OLD.id, OLD.{kcol});
END;
COMMIT;"""

    spec = f"""Migrate `{tbl}` to enforce deletion tombstones in `{atbl}`, locked-row delete protection, and tombstone key ban.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Coalesce NULL `locked` to `0` and rebuild `{tbl}` (`id, {kcol}, locked`) with `locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1))`.
2. Create `{atbl}` (`orig_id INTEGER PRIMARY KEY, {kcol} TEXT NOT NULL UNIQUE`).
3. Add `BEFORE DELETE` on `{tbl}` rejecting deletion when `OLD.locked = 1`; `AFTER DELETE` inserting `(OLD.id, OLD.{kcol})` into `{atbl}`; and `BEFORE INSERT` on `{tbl}` rejecting any key already present in `{atbl}`."""

    return build_repair_task(
        task_id=f"{split}_tomb_{idx:03d}",
        family="expiry_tombstone_archive",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "NULL locked value is not coalesced to 0.",
            "BEFORE DELETE guard blocking deletion of locked=1 rows is missing.",
            "BEFORE INSERT trigger banning reuse of archived keys in tombstone table is missing.",
        ],
        expected_tables={tbl: ["id", kcol, "locked"], atbl: ["orig_id", kcol]},
        row_specs={tbl: (["id", kcol, "locked"], "id"), atbl: (["orig_id", kcol], "orig_id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Fresh Family 2: role_separation_of_duties
# ---------------------------------------------------------------------------

_SOD_DOMAINS = [
    ("change_requests", "author_id", "reviewer_id"),
    ("access_grants", "requester_id", "approver_id"),
    ("deploy_approvals", "submitter_id", "verifier_id"),
    ("wire_approvals", "maker_id", "checker_id"),
]


def gen_role_separation_of_duties(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, acol, rcol = _SOD_DOMAINS[idx % len(_SOD_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {acol} TEXT NOT NULL,\n"
        f"  {rcol} TEXT,\n"
        f"  status TEXT,\n"
        f"  approved_at INTEGER\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} (id, {acol}, {rcol}, status, approved_at) VALUES ({b+1}, 'u_alice', NULL, NULL, NULL);",
                f"INSERT INTO {tbl} (id, {acol}, {rcol}, status, approved_at) VALUES ({b+2}, 'u_bob', 'u_bob', 'pending', NULL);",
                f"INSERT INTO {tbl} (id, {acol}, {rcol}, status, approved_at) VALUES ({b+3}, 'u_carol', 'u_dave', 'approved', 1700001000);",
            ]
        )
        valid_defs = [
            {"name": "valid_four_eyes_approval", "sql": f"UPDATE {tbl} SET {rcol} = 'u_erin', status = 'approved', approved_at = 1700002000 WHERE id = {b+1};", "check_tables": [tbl]},
            {"name": "valid_reject_request", "sql": f"UPDATE {tbl} SET {rcol} = 'u_erin', status = 'rejected' WHERE id = {b+2};", "check_tables": [tbl]},
        ]
        invalid = [
            {"name": "reject_self_approval", "stmts": [f"UPDATE {tbl} SET {rcol} = 'u_alice', status = 'approved', approved_at = 1700003000 WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", acol, rcol, "status", "approved_at"], "watch_order": "id"},
            {"name": "reject_approved_without_reviewer", "stmts": [f"UPDATE {tbl} SET status = 'approved', approved_at = 1700003000 WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", acol, rcol, "status", "approved_at"], "watch_order": "id"},
            {"name": "reject_approved_without_timestamp", "stmts": [f"UPDATE {tbl} SET {rcol} = 'u_erin', status = 'approved', approved_at = NULL WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", acol, rcol, "status", "approved_at"], "watch_order": "id"},
            {"name": "reject_mutate_author", "stmts": [f"UPDATE {tbl} SET {acol} = 'u_mallory' WHERE id = {b+1};"], "watch_table": tbl, "watch_cols": ["id", acol, rcol, "status", "approved_at"], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(21000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {acol} TEXT NOT NULL,
  {rcol} TEXT,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
  approved_at INTEGER,
  CHECK ({rcol} IS NULL OR {rcol} != {acol}),
  CHECK (status != 'approved' OR ({rcol} IS NOT NULL AND approved_at IS NOT NULL))
);
INSERT INTO {tbl}_new (id, {acol}, {rcol}, status, approved_at)
SELECT id,
       {acol},
       CASE WHEN {rcol} = {acol} THEN NULL ELSE {rcol} END,
       COALESCE(status, 'pending'),
       approved_at
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_immutable_author
BEFORE UPDATE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'author cannot be changed') WHERE NEW.{acol} != OLD.{acol};
END;
COMMIT;"""

    buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  id INTEGER PRIMARY KEY,
  {acol} TEXT NOT NULL,
  {rcol} TEXT,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
  approved_at INTEGER,
  CHECK ({rcol} IS NULL OR {rcol} != {acol})
);
INSERT INTO {tbl}_new (id, {acol}, {rcol}, status, approved_at)
SELECT id, {acol}, {rcol}, COALESCE(status, 'pending'), approved_at FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
COMMIT;"""

    spec = f"""Migrate `{tbl}` to enforce four-eyes separation of duties, approval completeness, and immutable authorship.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Clear any legacy self-reviewer (`{rcol} = {acol}` -> `NULL`) and coalesce NULL `status` to `'pending'`.
2. Rebuild `{tbl}` (`id, {acol}, {rcol}, status, approved_at`) with `CHECK ({rcol} IS NULL OR {rcol} != {acol})` AND `CHECK (status != 'approved' OR ({rcol} IS NOT NULL AND approved_at IS NOT NULL))`.
3. Add a `BEFORE UPDATE` trigger rejecting any change to `{acol}` via `RAISE(ABORT, ...)`."""

    return build_repair_task(
        task_id=f"{split}_sod_{idx:03d}",
        family="role_separation_of_duties",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            f"Legacy row with {rcol} = {acol} is not cleared to NULL before rebuild, failing four-eyes CHECK.",
            "Approval completeness constraint (requiring non-NULL reviewer and approved_at when status='approved') is missing.",
            f"BEFORE UPDATE trigger locking {acol} immutability is missing.",
        ],
        expected_tables={tbl: ["id", acol, rcol, "status", "approved_at"]},
        row_specs={tbl: (["id", acol, rcol, "status", "approved_at"], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


# ---------------------------------------------------------------------------
# Fresh Family 3: inventory_reservation_conservation
# ---------------------------------------------------------------------------

_INV_DOMAINS = [
    ("skus", "sku_holds", "sku_id"),
    ("warehouse_stock", "stock_holds", "stock_id"),
    ("parts_bin", "part_holds", "part_id"),
    ("inventory_lots", "lot_holds", "lot_id"),
]


def gen_inventory_reservation_conservation(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ptbl, ctbl, fkcol = _INV_DOMAINS[idx % len(_INV_DOMAINS)]
    schema_sql = (
        f"CREATE TABLE {ptbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  code TEXT NOT NULL UNIQUE,\n"
        f"  on_hand INTEGER NOT NULL CHECK (on_hand >= 0),\n"
        f"  reserved INTEGER\n"
        f");\n"
        f"CREATE TABLE {ctbl} (\n"
        f"  id INTEGER PRIMARY KEY,\n"
        f"  {fkcol} INTEGER NOT NULL REFERENCES {ptbl}(id),\n"
        f"  qty INTEGER NOT NULL CHECK (qty > 0),\n"
        f"  active INTEGER NOT NULL CHECK (active IN (0, 1))\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ptbl} (id, code, on_hand, reserved) VALUES ({b+1}, 'SKU-A-{b}', 10, 999);",
                f"INSERT INTO {ptbl} (id, code, on_hand, reserved) VALUES ({b+2}, 'SKU-B-{b}', 5, NULL);",
                f"INSERT INTO {ctbl} (id, {fkcol}, qty, active) VALUES ({b+10}, {b+1}, 4, 1);",
                f"INSERT INTO {ctbl} (id, {fkcol}, qty, active) VALUES ({b+11}, {b+1}, 3, 0);",
            ]
        )
        valid_defs = [
            {"name": "add_active_hold_within_on_hand", "sql": f"INSERT INTO {ctbl} (id, {fkcol}, qty, active) VALUES ({b+20}, {b+1}, 6, 1);", "check_tables": [ptbl, ctbl]},
            {"name": "release_hold_reduces_reserved", "sql": f"UPDATE {ctbl} SET active = 0 WHERE id = {b+10};", "check_tables": [ptbl, ctbl]},
            {"name": "delete_active_hold_zeros_reserved", "sql": f"DELETE FROM {ctbl} WHERE id = {b+10};", "check_tables": [ptbl, ctbl]},
        ]
        invalid = [
            {"name": "reject_over_reservation_insert", "stmts": [f"INSERT INTO {ctbl} (id, {fkcol}, qty, active) VALUES ({b+30}, {b+1}, 7, 1);"], "watch_table": ptbl, "watch_cols": ["id", "code", "on_hand", "reserved"], "watch_order": "id"},
            {"name": "reject_reactivate_over_on_hand", "stmts": [f"UPDATE {ctbl} SET qty = 11 WHERE id = {b+10};"], "watch_table": ptbl, "watch_cols": ["id", "code", "on_hand", "reserved"], "watch_order": "id"},
            {"name": "reject_lower_on_hand_below_reserved", "stmts": [f"UPDATE {ptbl} SET on_hand = 3 WHERE id = {b+1};"], "watch_table": ptbl, "watch_cols": ["id", "code", "on_hand", "reserved"], "watch_order": "id"},
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(22000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {ptbl}_new (
  id INTEGER PRIMARY KEY,
  code TEXT NOT NULL UNIQUE,
  on_hand INTEGER NOT NULL CHECK (on_hand >= 0),
  reserved INTEGER NOT NULL DEFAULT 0 CHECK (reserved >= 0 AND reserved <= on_hand)
);
INSERT INTO {ptbl}_new (id, code, on_hand, reserved)
SELECT p.id, p.code, p.on_hand,
       COALESCE((SELECT SUM(h.qty) FROM {ctbl} h WHERE h.{fkcol} = p.id AND h.active = 1), 0)
FROM {ptbl} p;
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
CREATE TRIGGER trg_{ctbl}_ins_res
AFTER INSERT ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET reserved = COALESCE((SELECT SUM(qty) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol} AND active = 1), 0)
  WHERE id = NEW.{fkcol};
END;
CREATE TRIGGER trg_{ctbl}_upd_res
AFTER UPDATE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET reserved = COALESCE((SELECT SUM(qty) FROM {ctbl} WHERE {fkcol} = OLD.{fkcol} AND active = 1), 0)
  WHERE id = OLD.{fkcol};
  UPDATE {ptbl}
  SET reserved = COALESCE((SELECT SUM(qty) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol} AND active = 1), 0)
  WHERE id = NEW.{fkcol};
END;
CREATE TRIGGER trg_{ctbl}_del_res
AFTER DELETE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET reserved = COALESCE((SELECT SUM(qty) FROM {ctbl} WHERE {fkcol} = OLD.{fkcol} AND active = 1), 0)
  WHERE id = OLD.{fkcol};
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    buggy_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {ptbl}_new (
  id INTEGER PRIMARY KEY,
  code TEXT NOT NULL UNIQUE,
  on_hand INTEGER NOT NULL CHECK (on_hand >= 0),
  reserved INTEGER NOT NULL DEFAULT 0 CHECK (reserved >= 0 AND reserved <= on_hand)
);
INSERT INTO {ptbl}_new (id, code, on_hand, reserved)
SELECT p.id, p.code, p.on_hand,
       (SELECT SUM(h.qty) FROM {ctbl} h WHERE h.{fkcol} = p.id)
FROM {ptbl} p;
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
CREATE TRIGGER trg_{ctbl}_ins_res
AFTER INSERT ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET reserved = COALESCE((SELECT SUM(qty) FROM {ctbl} WHERE {fkcol} = NEW.{fkcol} AND active = 1), 0)
  WHERE id = NEW.{fkcol};
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    spec = f"""Migrate `{ptbl}` and `{ctbl}` so `reserved` tracks active holds (`active = 1`) and never exceeds `on_hand`.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Backfill `{ptbl}.reserved = COALESCE(SUM(qty), 0)` over `{ctbl}` rows with `active = 1` and rebuild `{ptbl}` with `CHECK (reserved >= 0 AND reserved <= on_hand)`.
2. Add three separate triggers (`AFTER INSERT`, `AFTER UPDATE`, `AFTER DELETE`) on `{ctbl}` keeping `{ptbl}.reserved` synchronized (recomputing both `OLD.{fkcol}` and `NEW.{fkcol}` on UPDATE); any hold exceeding `on_hand` aborts via the parent CHECK constraint."""

    return build_repair_task(
        task_id=f"{split}_inv_{idx:03d}",
        family="inventory_reservation_conservation",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=[
            "Backfill omits AND active = 1 and COALESCE(..., 0), counting inactive holds and failing NOT NULL on unreserved items.",
            "AFTER UPDATE and AFTER DELETE sync triggers on holds table are missing.",
        ],
        expected_tables={ptbl: ["id", "code", "on_hand", "reserved"], ctbl: ["id", fkcol, "qty", "active"]},
        row_specs={ptbl: (["id", "code", "on_hand", "reserved"], "id"), ctbl: (["id", fkcol, "qty", "active"], "id")},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
    )


FRESH_GENERATORS = [
    ("expiry_tombstone_archive", gen_expiry_tombstone_archive),
    ("role_separation_of_duties", gen_role_separation_of_duties),
    ("inventory_reservation_conservation", gen_inventory_reservation_conservation),
]
