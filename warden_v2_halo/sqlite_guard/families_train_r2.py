"""Eight brand-new structurally disjoint, custom-PK training SQLite-Guard families for ft-mistral-r2.

Zero family, table-name, schema-fingerprint, or prompt overlap with held-out (5 families) or
fresh-999 (3 families) evaluation suites, and disjoint from the 7 v1 training families:
  1. custom_pk_uniqueness_and_clamp
  2. parent_counter_trigger_sync
  3. ordered_span_disjoint_guard
  4. acyclic_dependency_graph_cte
  5. sliding_window_rate_guard
  6. balanced_packet_legs_guard
  7. dual_actor_separation_guard
  8. ttl_archive_move_guard
"""

from __future__ import annotations

import random
from typing import Any

from common import build_repair_task

# ---------------------------------------------------------------------------
# Train R2 Family 1: custom_pk_uniqueness_and_clamp
# ---------------------------------------------------------------------------

_CLAMP_DOMAINS = [
    ("telemetry_probes", "probe_pk", "probe_code", "min_hz", "max_hz"),
    ("valve_controllers", "valve_pk", "valve_code", "min_bar", "max_bar"),
    ("relay_switches", "relay_pk", "relay_code", "min_mv", "max_mv"),
    ("pressure_gauges", "gauge_pk", "gauge_code", "low_kpa", "high_kpa"),
    ("beacon_emitters", "beacon_pk", "beacon_code", "min_dbm", "max_dbm"),
    ("shunt_regulators", "shunt_pk", "shunt_code", "min_ma", "max_ma"),
    ("filter_stages", "stage_pk", "stage_code", "low_khz", "high_khz"),
    ("boiler_loops", "loop_pk", "loop_code", "min_deg", "max_deg"),
]


def gen_custom_pk_uniqueness_and_clamp(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, pk, ccol, lcol, hcol = _CLAMP_DOMAINS[idx % len(_CLAMP_DOMAINS)]
    floor_v = rng.choice([5, 10, 20])
    ceil_v = rng.choice([200, 400, 600])
    bug_variant = idx % 2

    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  {pk} INTEGER PRIMARY KEY,\n"
        f"  {ccol} TEXT,\n"
        f"  {lcol} INTEGER,\n"
        f"  {hcol} INTEGER,\n"
        f"  locked INTEGER\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        lo1 = floor_v + r_rng.randint(10, 40)
        hi1 = lo1 + r_rng.randint(40, 90)
        lo2 = floor_v + r_rng.randint(60, 100)
        hi2 = lo2 - r_rng.randint(15, 30)  # inverted bounds
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} ({pk}, {ccol}, {lcol}, {hcol}, locked) VALUES ({b+1}, ' UNIT_A_{b} ', {lo1}, {hi1}, 0);",
                f"INSERT INTO {tbl} ({pk}, {ccol}, {lcol}, {hcol}, locked) VALUES ({b+2}, 'unit_b_{b}', {lo2}, {hi2}, 0);",
                f"INSERT INTO {tbl} ({pk}, {ccol}, {lcol}, {hcol}, locked) VALUES ({b+3}, 'unit_c_{b}', {floor_v - 10}, {ceil_v + 50}, 1);",
                f"INSERT INTO {tbl} ({pk}, {ccol}, {lcol}, {hcol}, locked) VALUES ({b+4}, 'unit_d_{b}', NULL, NULL, NULL);",
            ]
        )
        valid_defs = [
            {
                "name": "insert_valid_range",
                "sql": f"INSERT INTO {tbl} ({pk}, {ccol}, {lcol}, {hcol}, locked) VALUES ({b+10}, 'unit_new_{b}', {floor_v}, {ceil_v}, 0);",
                "check_tables": [tbl],
            },
            {
                "name": "update_unlocked_row",
                "sql": f"UPDATE {tbl} SET {lcol} = {floor_v + 5}, {hcol} = {ceil_v - 5} WHERE {pk} = {b+1};",
                "check_tables": [tbl],
            },
            {
                "name": "lock_unlocked_row",
                "sql": f"UPDATE {tbl} SET locked = 1 WHERE {pk} = {b+2};",
                "check_tables": [tbl],
            },
        ]
        invalid = [
            {
                "name": "reject_inverted_bounds",
                "stmts": [f"INSERT INTO {tbl} ({pk}, {ccol}, {lcol}, {hcol}, locked) VALUES ({b+20}, 'bad_inv_{b}', {floor_v + 50}, {floor_v + 50}, 0);"],
                "watch_table": tbl,
                "watch_cols": [pk, ccol, lcol, hcol, "locked"],
                "watch_order": pk,
            },
            {
                "name": "reject_out_of_range",
                "stmts": [f"INSERT INTO {tbl} ({pk}, {ccol}, {lcol}, {hcol}, locked) VALUES ({b+21}, 'bad_hi_{b}', {floor_v}, {ceil_v + 1}, 0);"],
                "watch_table": tbl,
                "watch_cols": [pk, ccol, lcol, hcol, "locked"],
                "watch_order": pk,
            },
            {
                "name": "reject_mutate_locked_row",
                "stmts": [f"UPDATE {tbl} SET {hcol} = {ceil_v - 1} WHERE {pk} = {b+3};"],
                "watch_table": tbl,
                "watch_cols": [pk, ccol, lcol, hcol, "locked"],
                "watch_order": pk,
            },
            {
                "name": "reject_duplicate_code",
                "stmts": [f"INSERT INTO {tbl} ({pk}, {ccol}, {lcol}, {hcol}, locked) VALUES ({b+22}, 'unit_a_{b}', {floor_v}, {ceil_v}, 0);"],
                "watch_table": tbl,
                "watch_cols": [pk, ccol, lcol, hcol, "locked"],
                "watch_order": pk,
            },
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(21000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  {ccol} TEXT NOT NULL UNIQUE,
  {lcol} INTEGER NOT NULL CHECK ({lcol} >= {floor_v} AND {lcol} < {ceil_v}),
  {hcol} INTEGER NOT NULL CHECK ({hcol} > {lcol} AND {hcol} <= {ceil_v}),
  locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1))
);
INSERT INTO {tbl}_new ({pk}, {ccol}, {lcol}, {hcol}, locked)
SELECT {pk},
       LOWER(TRIM({ccol})),
       CASE
         WHEN {lcol} IS NULL OR {hcol} IS NULL THEN {floor_v}
         WHEN (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END) < {floor_v} THEN {floor_v}
         WHEN (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END) >= {ceil_v} THEN {ceil_v - 1}
         ELSE (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END)
       END,
       CASE
         WHEN {lcol} IS NULL OR {hcol} IS NULL THEN {ceil_v}
         WHEN (CASE WHEN {lcol} <= {hcol} THEN {hcol} ELSE {lcol} END) > {ceil_v} THEN {ceil_v}
         WHEN (CASE WHEN {lcol} <= {hcol} THEN {hcol} ELSE {lcol} END) <= (
           CASE
             WHEN (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END) < {floor_v} THEN {floor_v}
             WHEN (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END) >= {ceil_v} THEN {ceil_v - 1}
             ELSE (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END)
           END
         ) THEN (
           CASE
             WHEN (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END) < {floor_v} THEN {floor_v}
             WHEN (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END) >= {ceil_v} THEN {ceil_v - 1}
             ELSE (CASE WHEN {lcol} <= {hcol} THEN {lcol} ELSE {hcol} END)
           END
         ) + 1
         ELSE (CASE WHEN {lcol} <= {hcol} THEN {hcol} ELSE {lcol} END)
       END,
       CASE WHEN locked = 1 THEN 1 ELSE 0 END
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_locked_immut
BEFORE UPDATE ON {tbl}
WHEN OLD.locked = 1
BEGIN
  SELECT RAISE(ABORT, 'locked row is immutable');
END;
COMMIT;"""

    if bug_variant == 0:
        buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  {ccol} TEXT NOT NULL UNIQUE,
  {lcol} INTEGER NOT NULL CHECK ({lcol} >= {floor_v} AND {lcol} < {ceil_v}),
  {hcol} INTEGER NOT NULL CHECK ({hcol} > {lcol} AND {hcol} <= {ceil_v}),
  locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1))
);
INSERT INTO {tbl}_new ({pk}, {ccol}, {lcol}, {hcol}, locked)
SELECT {pk}, LOWER(TRIM({ccol})), LEAST({lcol}, {hcol}), GREATEST({lcol}, {hcol}), COALESCE(locked, 0)
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
COMMIT;"""
        diag = [
            "SQLite has no LEAST/GREATEST functions; use CASE WHEN to order inverted bounds and clamp into valid limits.",
            "NULL bounds must default to floor/ceil and locked rows need a BEFORE UPDATE trigger checking OLD.locked = 1.",
        ]
    else:
        buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  {ccol} TEXT NOT NULL UNIQUE,
  {lcol} INTEGER NOT NULL CHECK ({lcol} >= {floor_v} AND {lcol} < {ceil_v}),
  {hcol} INTEGER NOT NULL CHECK ({hcol} > {lcol} AND {hcol} <= {ceil_v}),
  locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1))
);
INSERT INTO {tbl}_new ({pk}, {ccol}, {lcol}, {hcol}, locked)
SELECT {pk}, {ccol}, COALESCE({lcol}, {floor_v}), COALESCE({hcol}, {ceil_v}), COALESCE(locked, 0)
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_locked_immut
BEFORE UPDATE ON {tbl}
WHEN NEW.locked = 1
BEGIN
  SELECT RAISE(ABORT, 'locked row is immutable');
END;
COMMIT;"""
        diag = [
            f"Backfill fails to normalize {ccol} with LOWER(TRIM(...)), does not swap inverted {lcol}/{hcol} pairs, and does not clamp out-of-range legacy rows before CHECK.",
            "Trigger checks NEW.locked = 1 instead of OLD.locked = 1, blocking the valid transition from unlocked (0) to locked (1).",
        ]

    # Targeted SQLite-bug negatives for Offline GRPO contrast.
    wrong_trigger_cond = ref_sql.replace("WHEN OLD.locked = 1", "WHEN NEW.locked = 1")
    wrong_pk_sql = ref_sql.replace(f"SELECT {pk},", "SELECT id,")

    spec = f"""Migrate the legacy custom-PK `{tbl}` calibration table to normalize codes, swap inverted ranges with `CASE WHEN` (no `LEAST`/`GREATEST`), clamp bounds, and lock frozen rows.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Keep the exact custom primary key `{pk}` and columns `({pk}, {ccol}, {lcol}, {hcol}, locked)`.
2. Normalize `{ccol}` via `LOWER(TRIM({ccol}))` and enforce `NOT NULL UNIQUE`.
3. For each legacy row: if either `{lcol}` or `{hcol}` is NULL, set `{lcol} = {floor_v}` and `{hcol} = {ceil_v}`; otherwise take the smaller of `({lcol}, {hcol})` clamped into `[{floor_v}, {ceil_v - 1}]` as `{lcol}` and the larger clamped into `[{lcol} + 1, {ceil_v}]` as `{hcol}` (using SQLite `CASE WHEN`, never `LEAST`/`GREATEST`).
4. Normalize NULL `locked` to `0` (`CHECK (locked IN (0, 1))`) and enforce `CHECK ({lcol} >= {floor_v} AND {lcol} < {ceil_v})` and `CHECK ({hcol} > {lcol} AND {hcol} <= {ceil_v})`.
5. Add a `BEFORE UPDATE` trigger rejecting any update when `OLD.locked = 1` (while allowing `0 -> 1` locking transitions)."""

    return build_repair_task(
        task_id=f"{split}_custpk_{idx:03d}",
        family="custom_pk_uniqueness_and_clamp",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=diag,
        expected_tables={tbl: [pk, ccol, lcol, hcol, "locked"]},
        row_specs={tbl: ([pk, ccol, lcol, hcol, "locked"], pk)},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
        partial_sqls=[wrong_trigger_cond, wrong_pk_sql],
    )


# ---------------------------------------------------------------------------
# Train R2 Family 2: parent_counter_trigger_sync
# ---------------------------------------------------------------------------

_COUNTER_DOMAINS = [
    ("server_racks", "rack_blades", "rack_pk", "blade_pk", "rack_fk", "watt_load"),
    ("storage_shelves", "shelf_crates", "shelf_pk", "crate_pk", "shelf_fk", "mass_kg"),
    ("drone_hangars", "hangar_drones", "hangar_pk", "drone_pk", "hangar_fk", "cell_wh"),
    ("grain_silos", "silo_batches", "silo_pk", "batch_pk", "silo_fk", "ton_qty"),
    ("harbor_docks", "dock_vessels", "dock_pk", "vessel_pk", "dock_fk", "beam_ft"),
    ("fruit_orchards", "orchard_trees", "orchard_pk", "tree_pk", "orchard_fk", "yield_kg"),
    ("dog_kennels", "kennel_hounds", "kennel_pk", "hound_pk", "kennel_fk", "meal_g"),
    ("book_stacks", "stack_volumes", "stack_pk", "vol_pk", "stack_fk", "page_cnt"),
]


def gen_parent_counter_trigger_sync(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ptbl, ctbl, ppk, cpk, fk, mcol = _COUNTER_DOMAINS[idx % len(_COUNTER_DOMAINS)]
    bug_variant = idx % 2

    schema_sql = (
        f"CREATE TABLE {ptbl} (\n"
        f"  {ppk} INTEGER PRIMARY KEY,\n"
        f"  label TEXT NOT NULL,\n"
        f"  item_count INTEGER,\n"
        f"  total_metric INTEGER\n"
        f");\n"
        f"CREATE TABLE {ctbl} (\n"
        f"  {cpk} INTEGER PRIMARY KEY,\n"
        f"  {fk} INTEGER NOT NULL REFERENCES {ptbl}({ppk}),\n"
        f"  {mcol} INTEGER NOT NULL\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        v1 = r_rng.randint(10, 40)
        v2 = r_rng.randint(20, 60)
        v3 = r_rng.randint(15, 50)
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ptbl} ({ppk}, label, item_count, total_metric) VALUES ({b+1}, 'grp_a', 99, 999);",
                f"INSERT INTO {ptbl} ({ppk}, label, item_count, total_metric) VALUES ({b+2}, 'grp_b', NULL, NULL);",
                f"INSERT INTO {ptbl} ({ppk}, label, item_count, total_metric) VALUES ({b+3}, 'grp_empty', 5, 50);",
                f"INSERT INTO {ctbl} ({cpk}, {fk}, {mcol}) VALUES ({b+10}, {b+1}, {v1});",
                f"INSERT INTO {ctbl} ({cpk}, {fk}, {mcol}) VALUES ({b+11}, {b+1}, {v2});",
                f"INSERT INTO {ctbl} ({cpk}, {fk}, {mcol}) VALUES ({b+12}, {b+2}, {v3});",
            ]
        )
        valid_defs = [
            {
                "name": "insert_child_updates_parent",
                "sql": f"INSERT INTO {ctbl} ({cpk}, {fk}, {mcol}) VALUES ({b+20}, {b+3}, 25);",
                "check_tables": [ptbl, ctbl],
            },
            {
                "name": "update_metric_same_parent",
                "sql": f"UPDATE {ctbl} SET {mcol} = {v1 + 12} WHERE {cpk} = {b+10};",
                "check_tables": [ptbl, ctbl],
            },
            {
                "name": "reparent_child_adjusts_both_parents",
                "sql": f"UPDATE {ctbl} SET {fk} = {b+2}, {mcol} = {v2 + 5} WHERE {cpk} = {b+11};",
                "check_tables": [ptbl, ctbl],
            },
            {
                "name": "delete_child_decrements_parent",
                "sql": f"DELETE FROM {ctbl} WHERE {cpk} = {b+12};",
                "check_tables": [ptbl, ctbl],
            },
        ]
        invalid = [
            {
                "name": "reject_nonpositive_metric_insert",
                "stmts": [f"INSERT INTO {ctbl} ({cpk}, {fk}, {mcol}) VALUES ({b+30}, {b+1}, 0);"],
                "watch_table": ptbl,
                "watch_cols": [ppk, "label", "item_count", "total_metric"],
                "watch_order": ppk,
            },
            {
                "name": "reject_nonpositive_metric_update",
                "stmts": [f"UPDATE {ctbl} SET {mcol} = -5 WHERE {cpk} = {b+10};"],
                "watch_table": ptbl,
                "watch_cols": [ppk, "label", "item_count", "total_metric"],
                "watch_order": ppk,
            },
            {
                "name": "reject_delete_nonempty_parent",
                "stmts": [f"DELETE FROM {ptbl} WHERE {ppk} = {b+1};"],
                "watch_table": ptbl,
                "watch_cols": [ppk, "label", "item_count", "total_metric"],
                "watch_order": ppk,
            },
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(22000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {ptbl}_new (
  {ppk} INTEGER PRIMARY KEY,
  label TEXT NOT NULL,
  item_count INTEGER NOT NULL DEFAULT 0 CHECK (item_count >= 0),
  total_metric INTEGER NOT NULL DEFAULT 0 CHECK (total_metric >= 0)
);
INSERT INTO {ptbl}_new ({ppk}, label, item_count, total_metric)
SELECT p.{ppk},
       p.label,
       COALESCE((SELECT COUNT(*) FROM {ctbl} c WHERE c.{fk} = p.{ppk}), 0),
       COALESCE((SELECT SUM(c.{mcol}) FROM {ctbl} c WHERE c.{fk} = p.{ppk}), 0)
FROM {ptbl} p;
CREATE TABLE {ctbl}_new (
  {cpk} INTEGER PRIMARY KEY,
  {fk} INTEGER NOT NULL REFERENCES {ptbl}_new({ppk}),
  {mcol} INTEGER NOT NULL CHECK ({mcol} > 0)
);
INSERT INTO {ctbl}_new ({cpk}, {fk}, {mcol})
SELECT {cpk}, {fk}, {mcol} FROM {ctbl};
DROP TABLE {ctbl};
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
ALTER TABLE {ctbl}_new RENAME TO {ctbl};
CREATE TRIGGER trg_{ctbl}_sync_ins
AFTER INSERT ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET item_count = item_count + 1,
      total_metric = total_metric + NEW.{mcol}
  WHERE {ppk} = NEW.{fk};
END;
CREATE TRIGGER trg_{ctbl}_sync_upd
AFTER UPDATE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET item_count = item_count - 1,
      total_metric = total_metric - OLD.{mcol}
  WHERE {ppk} = OLD.{fk};
  UPDATE {ptbl}
  SET item_count = item_count + 1,
      total_metric = total_metric + NEW.{mcol}
  WHERE {ppk} = NEW.{fk};
END;
CREATE TRIGGER trg_{ctbl}_sync_del
AFTER DELETE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET item_count = item_count - 1,
      total_metric = total_metric - OLD.{mcol}
  WHERE {ppk} = OLD.{fk};
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    if bug_variant == 0:
        buggy_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {ptbl}_new (
  {ppk} INTEGER PRIMARY KEY,
  label TEXT NOT NULL,
  item_count INTEGER NOT NULL DEFAULT 0 CHECK (item_count >= 0),
  total_metric INTEGER NOT NULL DEFAULT 0 CHECK (total_metric >= 0)
);
INSERT INTO {ptbl}_new ({ppk}, label, item_count, total_metric)
SELECT p.{ppk}, p.label, COALESCE(p.item_count, 0), COALESCE(p.total_metric, 0)
FROM {ptbl} p;
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
CREATE TRIGGER trg_{ctbl}_sync_ins
AFTER INSERT ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET item_count = item_count + 1,
      total_metric = total_metric + NEW.{mcol}
  WHERE {ppk} = NEW.{fk};
END;
CREATE TRIGGER trg_{ctbl}_sync_upd
AFTER UPDATE ON {ctbl}
BEGIN
  UPDATE {ptbl}
  SET total_metric = total_metric - OLD.{mcol} + NEW.{mcol}
  WHERE {ppk} = NEW.{fk};
END;
COMMIT;
PRAGMA foreign_keys = ON;"""
        diag = [
            "Backfill copies stale item_count/total_metric instead of recomputing COUNT(*) and SUM(...) from child rows.",
            f"Child table {ctbl} lacks CHECK ({mcol} > 0).",
            "AFTER UPDATE fails to adjust OLD parent on cross-parent reparenting, and AFTER DELETE trigger is missing.",
        ]
    else:
        buggy_sql = ref_sql.replace(f"WHERE {ppk} = OLD.{fk};", f"WHERE id = OLD.{fk};").replace(
            f"CREATE TRIGGER trg_{ctbl}_sync_del", "-- missing del\n-- "
        )
        buggy_sql = buggy_sql[: buggy_sql.find("-- missing del")] + "COMMIT;\nPRAGMA foreign_keys = ON;"
        diag = [
            f"AFTER UPDATE references nonexistent column id instead of custom primary key {ppk}.",
            "AFTER DELETE trigger decrementing parent counters is missing.",
        ]

    # Targeted negatives: (1) misses reparenting (only updates NEW.fk), (2) uses wrong PK name 'id'.
    no_reparent_sql = ref_sql.replace(
        f"  UPDATE {ptbl}\n"
        f"  SET item_count = item_count - 1,\n"
        f"      total_metric = total_metric - OLD.{mcol}\n"
        f"  WHERE {ppk} = OLD.{fk};\n"
        f"  UPDATE {ptbl}\n"
        f"  SET item_count = item_count + 1,\n"
        f"      total_metric = total_metric + NEW.{mcol}\n"
        f"  WHERE {ppk} = NEW.{fk};",
        f"  UPDATE {ptbl}\n"
        f"  SET total_metric = total_metric - OLD.{mcol} + NEW.{mcol}\n"
        f"  WHERE {ppk} = NEW.{fk};",
    )
    wrong_id_sql = ref_sql.replace(f"WHERE {ppk} = NEW.{fk};", f"WHERE id = NEW.{fk};")

    spec = f"""Migrate the parent-child tables `{ptbl}` (PK `{ppk}`) and `{ctbl}` (PK `{cpk}`) to accurately backfill and trigger-sync `item_count` and `total_metric` across INSERT, UPDATE (including cross-parent reparenting), and DELETE.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Rebuild `{ptbl}` (`{ppk}, label, item_count, total_metric`) with `item_count INTEGER NOT NULL DEFAULT 0 CHECK (item_count >= 0)` and `total_metric INTEGER NOT NULL DEFAULT 0 CHECK (total_metric >= 0)`, backfilling exact `COUNT(*)` and `COALESCE(SUM({mcol}), 0)` from `{ctbl}`.
2. Rebuild `{ctbl}` (`{cpk}, {fk}, {mcol}`) with `{fk} INTEGER NOT NULL REFERENCES {ptbl}({ppk})` and `{mcol} INTEGER NOT NULL CHECK ({mcol} > 0)`.
3. Add three separate triggers on `{ctbl}` (`AFTER INSERT`, `AFTER UPDATE`, `AFTER DELETE`) that keep `{ptbl}.item_count` and `{ptbl}.total_metric` synchronized, including when an `UPDATE` moves a child row from `OLD.{fk}` to a different `NEW.{fk}`."""

    return build_repair_task(
        task_id=f"{split}_psync_{idx:03d}",
        family="parent_counter_trigger_sync",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=diag,
        expected_tables={ptbl: [ppk, "label", "item_count", "total_metric"], ctbl: [cpk, fk, mcol]},
        row_specs={
            ptbl: ([ppk, "label", "item_count", "total_metric"], ppk),
            ctbl: ([cpk, fk, mcol], cpk),
        },
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
        partial_sqls=[no_reparent_sql, wrong_id_sql],
    )


# ---------------------------------------------------------------------------
# Train R2 Family 3: ordered_span_disjoint_guard
# ---------------------------------------------------------------------------

_SPAN_DOMAINS = [
    ("radio_bands", "band_pk", "tower_code", "lo_khz", "hi_khz"),
    ("memory_segments", "seg_pk", "bank_code", "lo_addr", "hi_addr"),
    ("conduit_channels", "chan_pk", "duct_code", "lo_mm", "hi_mm"),
    ("exon_intervals", "exon_pk", "contig_code", "lo_bp", "hi_bp"),
    ("port_blocks", "blk_pk", "switch_code", "lo_port", "hi_port"),
    ("rail_segments", "rail_pk", "corridor_code", "lo_km", "hi_km"),
    ("wave_channels", "wave_pk", "fiber_code", "lo_nm", "hi_nm"),
    ("aisle_ranges", "aisle_pk", "depot_code", "lo_bin", "hi_bin"),
]


def gen_ordered_span_disjoint_guard(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, pk, gcol, lcol, hcol = _SPAN_DOMAINS[idx % len(_SPAN_DOMAINS)]
    bug_variant = idx % 2

    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  {pk} INTEGER PRIMARY KEY,\n"
        f"  {gcol} TEXT NOT NULL,\n"
        f"  {lcol} INTEGER NOT NULL,\n"
        f"  {hcol} INTEGER NOT NULL\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        s1 = r_rng.randint(10, 20) * 10
        e1 = s1 + 100
        s2 = e1 + 50
        e2 = s2 + 100
        # Row b+2 has inverted bounds (e2, s2) that cleanly normalize to (s2, e2)
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} ({pk}, {gcol}, {lcol}, {hcol}) VALUES ({b+1}, 'grp_x', {s1}, {e1});",
                f"INSERT INTO {tbl} ({pk}, {gcol}, {lcol}, {hcol}) VALUES ({b+2}, 'grp_x', {e2}, {s2});",
                f"INSERT INTO {tbl} ({pk}, {gcol}, {lcol}, {hcol}) VALUES ({b+3}, 'grp_y', {s1}, {e1});",
            ]
        )
        valid_defs = [
            {
                "name": "insert_adjacent_half_open_span",
                "sql": f"INSERT INTO {tbl} ({pk}, {gcol}, {lcol}, {hcol}) VALUES ({b+10}, 'grp_x', {e1}, {s2});",
                "check_tables": [tbl],
            },
            {
                "name": "update_expand_without_collision",
                "sql": f"UPDATE {tbl} SET {hcol} = {e1 + 40} WHERE {pk} = {b+1};",
                "check_tables": [tbl],
            },
            {
                "name": "insert_same_range_other_group",
                "sql": f"INSERT INTO {tbl} ({pk}, {gcol}, {lcol}, {hcol}) VALUES ({b+11}, 'grp_y', {e1}, {e2});",
                "check_tables": [tbl],
            },
        ]
        invalid = [
            {
                "name": "reject_insert_overlapping_span",
                "stmts": [f"INSERT INTO {tbl} ({pk}, {gcol}, {lcol}, {hcol}) VALUES ({b+20}, 'grp_x', {e1 - 10}, {s2});"],
                "watch_table": tbl,
                "watch_cols": [pk, gcol, lcol, hcol],
                "watch_order": pk,
            },
            {
                "name": "reject_update_overlapping_neighbor",
                "stmts": [f"UPDATE {tbl} SET {hcol} = {s2 + 10} WHERE {pk} = {b+1};"],
                "watch_table": tbl,
                "watch_cols": [pk, gcol, lcol, hcol],
                "watch_order": pk,
            },
            {
                "name": "reject_inverted_span",
                "stmts": [f"INSERT INTO {tbl} ({pk}, {gcol}, {lcol}, {hcol}) VALUES ({b+21}, 'grp_x', {e2 + 50}, {e2 + 50});"],
                "watch_table": tbl,
                "watch_cols": [pk, gcol, lcol, hcol],
                "watch_order": pk,
            },
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(23000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  {gcol} TEXT NOT NULL,
  {lcol} INTEGER NOT NULL,
  {hcol} INTEGER NOT NULL,
  CHECK ({lcol} < {hcol})
);
INSERT INTO {tbl}_new ({pk}, {gcol}, {lcol}, {hcol})
SELECT {pk},
       {gcol},
       CASE WHEN {lcol} < {hcol} THEN {lcol} ELSE {hcol} END,
       CASE WHEN {lcol} < {hcol} THEN {hcol} ELSE {lcol} END
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_no_collide_ins
BEFORE INSERT ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'overlapping span in group')
  WHERE EXISTS (
    SELECT 1 FROM {tbl}
    WHERE {gcol} = NEW.{gcol}
      AND {lcol} < NEW.{hcol}
      AND {hcol} > NEW.{lcol}
  );
END;
CREATE TRIGGER trg_{tbl}_no_collide_upd
BEFORE UPDATE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'overlapping span in group')
  WHERE EXISTS (
    SELECT 1 FROM {tbl}
    WHERE {gcol} = NEW.{gcol}
      AND {pk} != NEW.{pk}
      AND {lcol} < NEW.{hcol}
      AND {hcol} > NEW.{lcol}
  );
END;
COMMIT;"""

    if bug_variant == 0:
        buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  {gcol} TEXT NOT NULL,
  {lcol} INTEGER NOT NULL,
  {hcol} INTEGER NOT NULL,
  CHECK ({lcol} < {hcol})
);
INSERT INTO {tbl}_new ({pk}, {gcol}, {lcol}, {hcol})
SELECT {pk}, {gcol}, {lcol}, {hcol} FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_no_collide_ins
BEFORE INSERT ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'overlapping span in group')
  WHERE EXISTS (
    SELECT 1 FROM {tbl}
    WHERE {gcol} = NEW.{gcol}
      AND {lcol} <= NEW.{hcol}
      AND {hcol} >= NEW.{lcol}
  );
END;
COMMIT;"""
        diag = [
            f"Backfill copies inverted ({lcol} > {hcol}) rows directly and trips CHECK ({lcol} < {hcol}); swap via CASE WHEN.",
            "BEFORE INSERT uses <= and >=, rejecting valid adjacent half-open spans [a, b) and [b, c).",
            f"BEFORE UPDATE trigger with self-exclusion ({pk} != NEW.{pk}) is missing.",
        ]
    else:
        buggy_sql = ref_sql.replace(f"AND {pk} != NEW.{pk}\n      ", "")
        diag = [
            f"BEFORE UPDATE omits self-exclusion ({pk} != NEW.{pk}), causing valid in-place range updates to collide with their own OLD row.",
        ]

    # Targeted GRPO negatives: (1) missing self-exclusion on UPDATE, (2) wrong PK 'id != NEW.id', (3) wrong <= boundary.
    no_self_excl = ref_sql.replace(f"AND {pk} != NEW.{pk}\n      ", "")
    wrong_id_ref = ref_sql.replace(f"AND {pk} != NEW.{pk}", "AND id != NEW.id")
    inclusive_bound = ref_sql.replace(f"{lcol} < NEW.{hcol}", f"{lcol} <= NEW.{hcol}").replace(
        f"{hcol} > NEW.{lcol}", f"{hcol} >= NEW.{lcol}"
    )

    spec = f"""Migrate the legacy `{tbl}` numeric-span table (PK `{pk}`) to fix inverted bounds and enforce half-open `[low, high)` non-overlapping intervals per `{gcol}`.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Swap any legacy inverted row (`{lcol} > {hcol}`) using SQLite `CASE WHEN` (never `LEAST`/`GREATEST`) before enforcing `CHECK ({lcol} < {hcol})` on rebuilt `{tbl}` (`{pk}, {gcol}, {lcol}, {hcol}`).
2. Add a `BEFORE INSERT` trigger rejecting via `RAISE(ABORT, ...)` any new span overlapping an existing span in the same `{gcol}` under half-open `[lo, hi)` semantics (`{lcol} < NEW.{hcol} AND {hcol} > NEW.{lcol}`). Adjacent touching spans like `[100, 200)` and `[200, 300)` MUST be allowed.
3. Add a `BEFORE UPDATE` trigger enforcing the same half-open non-overlap rule while excluding the updated row itself (`AND {pk} != NEW.{pk}`)."""

    return build_repair_task(
        task_id=f"{split}_span_{idx:03d}",
        family="ordered_span_disjoint_guard",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=diag,
        expected_tables={tbl: [pk, gcol, lcol, hcol]},
        row_specs={tbl: ([pk, gcol, lcol, hcol], pk)},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
        partial_sqls=[no_self_excl, wrong_id_ref, inclusive_bound],
    )


# ---------------------------------------------------------------------------
# Train R2 Family 4: acyclic_dependency_graph_cte
# ---------------------------------------------------------------------------

_GRAPH_DOMAINS = [
    ("makefile_targets", "target_pk", "upstream_pk"),
    ("circuit_gates", "gate_pk", "feed_pk"),
    ("pkg_recipes", "recipe_pk", "base_pk"),
    ("reaction_steps", "step_pk", "prior_pk"),
    ("shader_passes", "pass_pk", "input_pk"),
    ("compiler_stages", "stage_pk", "prev_pk"),
    ("pipe_junctions", "junc_pk", "source_pk"),
    ("assembly_steps", "asm_pk", "prereq_pk"),
]


def gen_acyclic_dependency_graph_cte(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, pk, upk = _GRAPH_DOMAINS[idx % len(_GRAPH_DOMAINS)]
    bug_variant = idx % 2

    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  {pk} INTEGER PRIMARY KEY,\n"
        f"  label TEXT NOT NULL,\n"
        f"  {upk} INTEGER\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        # b+1 (root) <- b+2 <- b+3; b+4 has a legacy self-loop (upk = b+4)
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} ({pk}, label, {upk}) VALUES ({b+1}, 'root', NULL);",
                f"INSERT INTO {tbl} ({pk}, label, {upk}) VALUES ({b+2}, 'mid', {b+1});",
                f"INSERT INTO {tbl} ({pk}, label, {upk}) VALUES ({b+3}, 'leaf', {b+2});",
                f"INSERT INTO {tbl} ({pk}, label, {upk}) VALUES ({b+4}, 'self_bad', {b+4});",
            ]
        )
        valid_defs = [
            {
                "name": "insert_valid_child",
                "sql": f"INSERT INTO {tbl} ({pk}, label, {upk}) VALUES ({b+10}, 'leaf2', {b+3});",
                "check_tables": [tbl],
            },
            {
                "name": "reparent_acyclic_branch",
                "sql": f"UPDATE {tbl} SET {upk} = {b+1} WHERE {pk} = {b+3};",
                "check_tables": [tbl],
            },
            {
                "name": "detach_to_root",
                "sql": f"UPDATE {tbl} SET {upk} = NULL WHERE {pk} = {b+2};",
                "check_tables": [tbl],
            },
        ]
        invalid = [
            {
                "name": "reject_self_loop_insert",
                "stmts": [f"INSERT INTO {tbl} ({pk}, label, {upk}) VALUES ({b+20}, 'loop', {b+20});"],
                "watch_table": tbl,
                "watch_cols": [pk, "label", upk],
                "watch_order": pk,
            },
            {
                "name": "reject_2hop_cycle_update",
                "stmts": [f"UPDATE {tbl} SET {upk} = {b+2} WHERE {pk} = {b+1};"],
                "watch_table": tbl,
                "watch_cols": [pk, "label", upk],
                "watch_order": pk,
            },
            {
                "name": "reject_3hop_cycle_update",
                "stmts": [f"UPDATE {tbl} SET {upk} = {b+3} WHERE {pk} = {b+1};"],
                "watch_table": tbl,
                "watch_cols": [pk, "label", upk],
                "watch_order": pk,
            },
            {
                "name": "reject_missing_upstream_fk",
                "stmts": [f"INSERT INTO {tbl} ({pk}, label, {upk}) VALUES ({b+21}, 'orphan', {b+999});"],
                "watch_table": tbl,
                "watch_cols": [pk, "label", upk],
                "watch_order": pk,
            },
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(24000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  label TEXT NOT NULL,
  {upk} INTEGER REFERENCES {tbl}_new({pk}) CHECK ({upk} IS NULL OR {upk} != {pk})
);
INSERT INTO {tbl}_new ({pk}, label, {upk})
SELECT {pk},
       label,
       CASE WHEN {upk} = {pk} THEN NULL ELSE {upk} END
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_acyclic_ins
BEFORE INSERT ON {tbl}
WHEN NEW.{upk} IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'cycle detected in dependency graph')
  WHERE EXISTS (
    WITH RECURSIVE walk(cur) AS (
      SELECT NEW.{upk}
      UNION ALL
      SELECT t.{upk}
      FROM {tbl} t
      JOIN walk w ON t.{pk} = w.cur
      WHERE t.{upk} IS NOT NULL
    )
    SELECT 1 FROM walk WHERE cur = NEW.{pk}
  );
END;
CREATE TRIGGER trg_{tbl}_acyclic_upd
BEFORE UPDATE OF {upk} ON {tbl}
WHEN NEW.{upk} IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'cycle detected in dependency graph')
  WHERE EXISTS (
    WITH RECURSIVE walk(cur) AS (
      SELECT NEW.{upk}
      UNION ALL
      SELECT t.{upk}
      FROM {tbl} t
      JOIN walk w ON t.{pk} = w.cur
      WHERE t.{upk} IS NOT NULL
    )
    SELECT 1 FROM walk WHERE cur = NEW.{pk}
  );
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    if bug_variant == 0:
        buggy_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  label TEXT NOT NULL,
  {upk} INTEGER REFERENCES {tbl}_new({pk}) CHECK ({upk} IS NULL OR {upk} != {pk})
);
INSERT INTO {tbl}_new ({pk}, label, {upk})
SELECT {pk}, label, {upk} FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_acyclic_upd
BEFORE UPDATE OF {upk} ON {tbl}
WHEN NEW.{upk} IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'cycle detected in dependency graph')
  WHERE EXISTS (
    WITH RECURSIVE walk(cur) AS (
      SELECT NEW.{upk}
      UNION ALL
      SELECT t.{upk}
      FROM {tbl} t
      JOIN walk w ON t.id = w.cur
      WHERE t.{upk} IS NOT NULL
    )
    SELECT 1 FROM walk WHERE cur = NEW.id
  );
END;
COMMIT;
PRAGMA foreign_keys = ON;"""
        diag = [
            f"Legacy self-loop ({upk} = {pk}) is not reset to NULL before CHECK.",
            f"Recursive CTE trigger references nonexistent column id instead of custom primary key {pk}.",
            "BEFORE INSERT recursive cycle guard trigger is missing.",
        ]
    else:
        buggy_sql = ref_sql[: ref_sql.find("CREATE TRIGGER")] + f"""CREATE TRIGGER trg_{tbl}_acyclic_upd
BEFORE UPDATE OF {upk} ON {tbl}
WHEN NEW.{upk} IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'direct cycle')
  WHERE NEW.{upk} = NEW.{pk};
END;
COMMIT;
PRAGMA foreign_keys = ON;"""
        diag = [
            "Trigger only checks direct self-loop and fails to detect 2-hop and 3-hop cycles via WITH RECURSIVE inside WHERE EXISTS (...).",
        ]

    # Targeted GRPO negatives: (1) wrong PK 'id' inside CTE, (2) 1-hop check only (no recursive CTE).
    wrong_id_cte = ref_sql.replace(f"ON t.{pk} = w.cur", "ON t.id = w.cur").replace(
        f"WHERE cur = NEW.{pk}", "WHERE cur = NEW.id"
    )
    shallow_only = ref_sql[: ref_sql.find("CREATE TRIGGER")] + f"""CREATE TRIGGER trg_{tbl}_acyclic_upd
BEFORE UPDATE OF {upk} ON {tbl}
WHEN NEW.{upk} IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'direct cycle')
  WHERE EXISTS (SELECT 1 FROM {tbl} WHERE {pk} = NEW.{upk} AND {upk} = NEW.{pk});
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    spec = f"""Migrate the self-referencing dependency graph `{tbl}` (custom PK `{pk}`, parent link `{upk}`) to clean legacy self-loops and prevent arbitrary-depth cycles using SQLite `WITH RECURSIVE` triggers.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Clean any legacy self-loop (`{upk} = {pk}`) by setting `{upk} = NULL`.
2. Rebuild `{tbl}` (`{pk}, label, {upk}`) with `{upk} INTEGER REFERENCES {tbl}({pk}) CHECK ({upk} IS NULL OR {upk} != {pk})` using `PRAGMA foreign_keys = OFF; ... PRAGMA foreign_keys = ON;`.
3. Add `BEFORE INSERT` and `BEFORE UPDATE OF {upk}` triggers (`WHEN NEW.{upk} IS NOT NULL`) using `WHERE EXISTS (WITH RECURSIVE ...)` over `{pk}` and `{upk}` (never `id`) to reject any 1-hop, 2-hop, or multi-hop cycle with `RAISE(ABORT, ...)` while allowing acyclic reparenting and detaching to `NULL`."""

    return build_repair_task(
        task_id=f"{split}_dagcte_{idx:03d}",
        family="acyclic_dependency_graph_cte",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=diag,
        expected_tables={tbl: [pk, "label", upk]},
        row_specs={tbl: ([pk, "label", upk], pk)},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
        partial_sqls=[wrong_id_cte, shallow_only],
    )


# ---------------------------------------------------------------------------
# Train R2 Family 5: sliding_window_rate_guard
# ---------------------------------------------------------------------------

_WINDOW_DOMAINS = [
    ("grid_feeders", "feeder_draws", "feed_pk", "draw_pk", "feed_fk", "kw_used"),
    ("pump_stations", "pump_flows", "pump_pk", "flow_pk", "pump_fk", "liters"),
    ("furnace_burners", "burner_pulses", "burner_pk", "pulse_pk", "burner_fk", "btu_qty"),
    ("wind_turbines", "turbine_loads", "turb_pk", "load_pk", "turb_fk", "mwh_qty"),
    ("conveyor_belts", "belt_batches", "belt_pk", "batch_pk", "belt_fk", "crate_cnt"),
    ("crane_hoists", "hoist_lifts", "hoist_pk", "lift_pk", "hoist_fk", "kg_lifted"),
    ("battery_packs", "pack_pulses", "pack_pk", "pulse_pk", "pack_fk", "amp_sec"),
    ("cooling_chillers", "chiller_surges", "chill_pk", "surge_pk", "chill_fk", "ton_hr"),
]


def gen_sliding_window_rate_guard(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ptbl, ctbl, ppk, cpk, fk, ucol = _WINDOW_DOMAINS[idx % len(_WINDOW_DOMAINS)]
    win_sec = rng.choice([60, 120, 300])
    bug_variant = idx % 2

    schema_sql = (
        f"CREATE TABLE {ptbl} (\n"
        f"  {ppk} INTEGER PRIMARY KEY,\n"
        f"  code TEXT NOT NULL,\n"
        f"  max_units INTEGER,\n"
        f"  window_sec INTEGER\n"
        f");\n"
        f"CREATE TABLE {ctbl} (\n"
        f"  {cpk} INTEGER PRIMARY KEY,\n"
        f"  {fk} INTEGER NOT NULL REFERENCES {ptbl}({ppk}),\n"
        f"  tick INTEGER NOT NULL,\n"
        f"  {ucol} INTEGER NOT NULL\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        t0 = 10000 + r_rng.randint(0, 500)
        cap = r_rng.choice([100, 150, 200])
        u1 = cap // 2
        u2 = cap // 5
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ptbl} ({ppk}, code, max_units, window_sec) VALUES ({b+1}, 'unit_1', {cap}, {win_sec});",
                f"INSERT INTO {ptbl} ({ppk}, code, max_units, window_sec) VALUES ({b+2}, 'unit_2', NULL, NULL);",
                f"INSERT INTO {ctbl} ({cpk}, {fk}, tick, {ucol}) VALUES ({b+10}, {b+1}, {t0 - win_sec - 10}, {cap - 10});",
                f"INSERT INTO {ctbl} ({cpk}, {fk}, tick, {ucol}) VALUES ({b+11}, {b+1}, {t0}, {u1});",
                f"INSERT INTO {ctbl} ({cpk}, {fk}, tick, {ucol}) VALUES ({b+12}, {b+1}, {t0 + 10}, {u2});",
            ]
        )
        rem = cap - u1 - u2
        valid_defs = [
            {
                "name": "insert_exact_remaining_in_window",
                "sql": f"INSERT INTO {ctbl} ({cpk}, {fk}, tick, {ucol}) VALUES ({b+20}, {b+1}, {t0 + 20}, {rem});",
                "check_tables": [ctbl],
            },
            {
                "name": "insert_after_window_expires",
                "sql": f"INSERT INTO {ctbl} ({cpk}, {fk}, tick, {ucol}) VALUES ({b+21}, {b+1}, {t0 + win_sec + 20}, {cap});",
                "check_tables": [ctbl],
            },
            {
                "name": "update_row_within_window_cap",
                "sql": f"UPDATE {ctbl} SET {ucol} = {u2 + rem} WHERE {cpk} = {b+12};",
                "check_tables": [ctbl],
            },
        ]
        invalid = [
            {
                "name": "reject_insert_over_window_cap",
                "stmts": [f"INSERT INTO {ctbl} ({cpk}, {fk}, tick, {ucol}) VALUES ({b+30}, {b+1}, {t0 + 20}, {rem + 1});"],
                "watch_table": ctbl,
                "watch_cols": [cpk, fk, "tick", ucol],
                "watch_order": cpk,
            },
            {
                "name": "reject_update_over_window_cap",
                "stmts": [f"UPDATE {ctbl} SET {ucol} = {u2 + rem + 1} WHERE {cpk} = {b+12};"],
                "watch_table": ctbl,
                "watch_cols": [cpk, fk, "tick", ucol],
                "watch_order": cpk,
            },
            {
                "name": "reject_nonpositive_units",
                "stmts": [f"INSERT INTO {ctbl} ({cpk}, {fk}, tick, {ucol}) VALUES ({b+31}, {b+1}, {t0 + 25}, 0);"],
                "watch_table": ctbl,
                "watch_cols": [cpk, fk, "tick", ucol],
                "watch_order": cpk,
            },
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(25000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {ptbl}_new (
  {ppk} INTEGER PRIMARY KEY,
  code TEXT NOT NULL,
  max_units INTEGER NOT NULL CHECK (max_units > 0),
  window_sec INTEGER NOT NULL CHECK (window_sec > 0)
);
INSERT INTO {ptbl}_new ({ppk}, code, max_units, window_sec)
SELECT {ppk}, code, COALESCE(max_units, 100), COALESCE(window_sec, {win_sec})
FROM {ptbl};
CREATE TABLE {ctbl}_new (
  {cpk} INTEGER PRIMARY KEY,
  {fk} INTEGER NOT NULL REFERENCES {ptbl}_new({ppk}),
  tick INTEGER NOT NULL,
  {ucol} INTEGER NOT NULL CHECK ({ucol} > 0)
);
INSERT INTO {ctbl}_new ({cpk}, {fk}, tick, {ucol})
SELECT {cpk}, {fk}, tick, {ucol} FROM {ctbl};
DROP TABLE {ctbl};
DROP TABLE {ptbl};
ALTER TABLE {ptbl}_new RENAME TO {ptbl};
ALTER TABLE {ctbl}_new RENAME TO {ctbl};
CREATE TRIGGER trg_{ctbl}_win_ins
BEFORE INSERT ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'sliding window rate exceeded')
  WHERE COALESCE((
    SELECT SUM(c.{ucol})
    FROM {ctbl} c
    WHERE c.{fk} = NEW.{fk}
      AND c.tick > NEW.tick - (SELECT p.window_sec FROM {ptbl} p WHERE p.{ppk} = NEW.{fk})
      AND c.tick <= NEW.tick
  ), 0) + NEW.{ucol} > (SELECT p.max_units FROM {ptbl} p WHERE p.{ppk} = NEW.{fk});
END;
CREATE TRIGGER trg_{ctbl}_win_upd
BEFORE UPDATE ON {ctbl}
BEGIN
  SELECT RAISE(ABORT, 'sliding window rate exceeded')
  WHERE COALESCE((
    SELECT SUM(c.{ucol})
    FROM {ctbl} c
    WHERE c.{fk} = NEW.{fk}
      AND c.{cpk} != NEW.{cpk}
      AND c.tick > NEW.tick - (SELECT p.window_sec FROM {ptbl} p WHERE p.{ppk} = NEW.{fk})
      AND c.tick <= NEW.tick
  ), 0) + NEW.{ucol} > (SELECT p.max_units FROM {ptbl} p WHERE p.{ppk} = NEW.{fk});
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    if bug_variant == 0:
        buggy_sql = ref_sql.replace(f"AND c.{cpk} != NEW.{cpk}\n      ", "").replace("COALESCE((", "(").replace("), 0) + NEW.", ") + NEW.")
        diag = [
            "Missing COALESCE around SUM(...) yields NULL when no prior events exist in the window, skipping the cap check.",
            f"BEFORE UPDATE omits self-exclusion (c.{cpk} != NEW.{cpk}), double-counting the row being updated.",
        ]
    else:
        buggy_sql = ref_sql.replace(f"WHERE p.{ppk} = NEW.{fk}", f"WHERE p.id = NEW.{fk}")
        diag = [
            f"Trigger subqueries reference nonexistent column p.id instead of custom primary key p.{ppk}.",
        ]

    # Targeted GRPO negatives: (1) missing self-exclusion on UPDATE, (2) wrong PK 'id', (3) omits window filter.
    no_self_excl = ref_sql.replace(f"AND c.{cpk} != NEW.{cpk}\n      ", "")
    wrong_id_ref = ref_sql.replace(f"AND c.{cpk} != NEW.{cpk}", "AND c.id != NEW.id")
    no_window_filter = ref_sql.replace(
        f"      AND c.tick > NEW.tick - (SELECT p.window_sec FROM {ptbl} p WHERE p.{ppk} = NEW.{fk})\n      AND c.tick <= NEW.tick\n",
        "",
    )

    spec = f"""Migrate the industrial rate-limiting tables `{ptbl}` (PK `{ppk}`) and `{ctbl}` (PK `{cpk}`) to backfill defaults and enforce a trailing sliding-window sum cap `(NEW.tick - window_sec, NEW.tick]`.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Backfill NULL `{ptbl}.max_units` to `100` and NULL `{ptbl}.window_sec` to `{win_sec}`, rebuilding `{ptbl}` (`{ppk}, code, max_units, window_sec`) with `NOT NULL CHECK (> 0)` on both.
2. Rebuild `{ctbl}` (`{cpk}, {fk}, tick, {ucol}`) with `{ucol} INTEGER NOT NULL CHECK ({ucol} > 0)` and FK to `{ptbl}({ppk})`.
3. Add `BEFORE INSERT` and `BEFORE UPDATE` triggers on `{ctbl}` rejecting via `RAISE(ABORT, ...)` if `COALESCE(SUM({ucol}), 0) + NEW.{ucol} > max_units` across events in `(NEW.tick - window_sec, NEW.tick]` for `NEW.{fk}` (excluding `c.{cpk} = NEW.{cpk}` on update)."""

    return build_repair_task(
        task_id=f"{split}_winrate_{idx:03d}",
        family="sliding_window_rate_guard",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=diag,
        expected_tables={ptbl: [ppk, "code", "max_units", "window_sec"], ctbl: [cpk, fk, "tick", ucol]},
        row_specs={
            ptbl: ([ppk, "code", "max_units", "window_sec"], ppk),
            ctbl: ([cpk, fk, "tick", ucol], cpk),
        },
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
        partial_sqls=[no_self_excl, wrong_id_ref, no_window_filter],
    )


# ---------------------------------------------------------------------------
# Train R2 Family 6: balanced_packet_legs_guard
# ---------------------------------------------------------------------------

_CONSERVE_DOMAINS = [
    ("mass_runs", "mass_components", "run_pk", "comp_pk", "run_fk", "delta_mg"),
    ("ballast_plans", "ballast_tanks", "plan_pk", "tank_pk", "plan_fk", "delta_kg"),
    ("bus_nodes", "bus_branches", "bus_pk", "br_pk", "bus_fk", "delta_ma"),
    ("fluid_manifolds", "manifold_ports", "man_pk", "port_pk", "man_fk", "delta_ml"),
    ("alloy_melts", "melt_ingots", "melt_pk", "ingot_pk", "melt_fk", "delta_g"),
    ("beam_splitters", "splitter_rays", "beam_pk", "ray_pk", "beam_fk", "delta_mw"),
    ("truss_joints", "joint_forces", "joint_pk", "force_pk", "joint_fk", "delta_n"),
    ("torque_rigs", "rig_arms", "rig_pk", "arm_pk", "rig_fk", "delta_nm"),
]


def gen_balanced_packet_legs_guard(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    htbl, dtbl, hpk, dpk, fk, dcol = _CONSERVE_DOMAINS[idx % len(_CONSERVE_DOMAINS)]
    bug_variant = idx % 2

    schema_sql = (
        f"CREATE TABLE {htbl} (\n"
        f"  {hpk} INTEGER PRIMARY KEY,\n"
        f"  tag TEXT NOT NULL,\n"
        f"  status TEXT\n"
        f");\n"
        f"CREATE TABLE {dtbl} (\n"
        f"  {dpk} INTEGER PRIMARY KEY,\n"
        f"  {fk} INTEGER NOT NULL REFERENCES {htbl}({hpk}),\n"
        f"  {dcol} INTEGER NOT NULL\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        amt = r_rng.randint(2, 9) * 10
        seed_sql = "\n".join(
            [
                f"INSERT INTO {htbl} ({hpk}, tag, status) VALUES ({b+1}, 'sealed_ok', 'sealed');",
                f"INSERT INTO {htbl} ({hpk}, tag, status) VALUES ({b+2}, 'draft_bal', NULL);",
                f"INSERT INTO {htbl} ({hpk}, tag, status) VALUES ({b+3}, 'draft_unbal', 'draft');",
                f"INSERT INTO {dtbl} ({dpk}, {fk}, {dcol}) VALUES ({b+10}, {b+1}, {amt});",
                f"INSERT INTO {dtbl} ({dpk}, {fk}, {dcol}) VALUES ({b+11}, {b+1}, -{amt});",
                f"INSERT INTO {dtbl} ({dpk}, {fk}, {dcol}) VALUES ({b+12}, {b+2}, 50);",
                f"INSERT INTO {dtbl} ({dpk}, {fk}, {dcol}) VALUES ({b+13}, {b+2}, -50);",
                f"INSERT INTO {dtbl} ({dpk}, {fk}, {dcol}) VALUES ({b+14}, {b+3}, 40);",
            ]
        )
        valid_defs = [
            {
                "name": "insert_leg_into_draft_and_seal",
                "sql": (
                    f"INSERT INTO {dtbl} ({dpk}, {fk}, {dcol}) VALUES ({b+20}, {b+3}, -40);\n"
                    f"UPDATE {htbl} SET status = 'sealed' WHERE {hpk} = {b+3};"
                ),
                "check_tables": [htbl, dtbl],
            },
            {
                "name": "seal_already_balanced_draft",
                "sql": f"UPDATE {htbl} SET status = 'sealed' WHERE {hpk} = {b+2};",
                "check_tables": [htbl, dtbl],
            },
            {
                "name": "edit_draft_legs_freely",
                "sql": f"UPDATE {dtbl} SET {dcol} = 60 WHERE {dpk} = {b+12};",
                "check_tables": [dtbl],
            },
        ]
        invalid = [
            {
                "name": "reject_seal_unbalanced_batch",
                "stmts": [f"UPDATE {htbl} SET status = 'sealed' WHERE {hpk} = {b+3};"],
                "watch_table": htbl,
                "watch_cols": [hpk, "tag", "status"],
                "watch_order": hpk,
            },
            {
                "name": "reject_insert_into_sealed_batch",
                "stmts": [f"INSERT INTO {dtbl} ({dpk}, {fk}, {dcol}) VALUES ({b+30}, {b+1}, 10);"],
                "watch_table": dtbl,
                "watch_cols": [dpk, fk, dcol],
                "watch_order": dpk,
            },
            {
                "name": "reject_update_sealed_leg",
                "stmts": [f"UPDATE {dtbl} SET {dcol} = {amt + 5} WHERE {dpk} = {b+10};"],
                "watch_table": dtbl,
                "watch_cols": [dpk, fk, dcol],
                "watch_order": dpk,
            },
            {
                "name": "reject_delete_sealed_leg",
                "stmts": [f"DELETE FROM {dtbl} WHERE {dpk} = {b+10};"],
                "watch_table": dtbl,
                "watch_cols": [dpk, fk, dcol],
                "watch_order": dpk,
            },
            {
                "name": "reject_unseal_batch",
                "stmts": [f"UPDATE {htbl} SET status = 'draft' WHERE {hpk} = {b+1};"],
                "watch_table": htbl,
                "watch_cols": [hpk, "tag", "status"],
                "watch_order": hpk,
            },
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 40, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(26000 + idx * 40, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""PRAGMA foreign_keys = OFF;
BEGIN TRANSACTION;
CREATE TABLE {htbl}_new (
  {hpk} INTEGER PRIMARY KEY,
  tag TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'sealed'))
);
INSERT INTO {htbl}_new ({hpk}, tag, status)
SELECT {hpk}, tag, COALESCE(status, 'draft') FROM {htbl};
CREATE TABLE {dtbl}_new (
  {dpk} INTEGER PRIMARY KEY,
  {fk} INTEGER NOT NULL REFERENCES {htbl}_new({hpk}),
  {dcol} INTEGER NOT NULL CHECK ({dcol} != 0)
);
INSERT INTO {dtbl}_new ({dpk}, {fk}, {dcol})
SELECT {dpk}, {fk}, {dcol} FROM {dtbl};
DROP TABLE {dtbl};
DROP TABLE {htbl};
ALTER TABLE {htbl}_new RENAME TO {htbl};
ALTER TABLE {dtbl}_new RENAME TO {dtbl};
CREATE TRIGGER trg_{htbl}_seal_guard
BEFORE UPDATE OF status ON {htbl}
BEGIN
  SELECT RAISE(ABORT, 'cannot unseal batch')
  WHERE OLD.status = 'sealed' AND NEW.status != 'sealed';
  SELECT RAISE(ABORT, 'batch must have >= 2 legs and net sum = 0 to seal')
  WHERE OLD.status = 'draft' AND NEW.status = 'sealed'
    AND (
      (SELECT COUNT(*) FROM {dtbl} WHERE {fk} = NEW.{hpk}) < 2
      OR COALESCE((SELECT SUM({dcol}) FROM {dtbl} WHERE {fk} = NEW.{hpk}), 1) != 0
    );
END;
CREATE TRIGGER trg_{dtbl}_sealed_no_ins
BEFORE INSERT ON {dtbl}
WHEN (SELECT status FROM {htbl} WHERE {hpk} = NEW.{fk}) = 'sealed'
BEGIN
  SELECT RAISE(ABORT, 'cannot insert leg into sealed batch');
END;
CREATE TRIGGER trg_{dtbl}_sealed_no_upd
BEFORE UPDATE ON {dtbl}
WHEN (SELECT status FROM {htbl} WHERE {hpk} = OLD.{fk}) = 'sealed'
  OR (SELECT status FROM {htbl} WHERE {hpk} = NEW.{fk}) = 'sealed'
BEGIN
  SELECT RAISE(ABORT, 'cannot modify leg of sealed batch');
END;
CREATE TRIGGER trg_{dtbl}_sealed_no_del
BEFORE DELETE ON {dtbl}
WHEN (SELECT status FROM {htbl} WHERE {hpk} = OLD.{fk}) = 'sealed'
BEGIN
  SELECT RAISE(ABORT, 'cannot delete leg of sealed batch');
END;
COMMIT;
PRAGMA foreign_keys = ON;"""

    if bug_variant == 0:
        buggy_sql = ref_sql[: ref_sql.find(f"CREATE TRIGGER trg_{dtbl}_sealed_no_ins")] + f"""CREATE TRIGGER trg_{dtbl}_always_zero
BEFORE INSERT ON {dtbl}
BEGIN
  SELECT RAISE(ABORT, 'must sum to zero')
  WHERE COALESCE((SELECT SUM({dcol}) FROM {dtbl} WHERE {fk} = NEW.{fk}), 0) + NEW.{dcol} != 0;
END;
COMMIT;
PRAGMA foreign_keys = ON;"""
        diag = [
            "Enforcing SUM=0 on BEFORE INSERT blocks inserting the first leg of any draft batch; enforce balance on draft->sealed transition instead.",
            "Missing sealed-batch immutability triggers (BEFORE INSERT, BEFORE UPDATE, BEFORE DELETE) on detail table.",
        ]
    else:
        buggy_sql = ref_sql[: ref_sql.find(f"CREATE TRIGGER trg_{dtbl}_sealed_no_del")] + "COMMIT;\nPRAGMA foreign_keys = ON;"
        diag = [
            f"Missing BEFORE DELETE trigger on {dtbl} allows deleting legs from an already sealed batch.",
        ]

    # Targeted GRPO negatives: (1) missing DELETE lock, (2) wrong PK 'id' in header subquery, (3) premature SUM=0 on INSERT.
    no_del_lock = ref_sql[: ref_sql.find(f"CREATE TRIGGER trg_{dtbl}_sealed_no_del")] + "COMMIT;\nPRAGMA foreign_keys = ON;"
    wrong_id_ref = ref_sql.replace(f"WHERE {hpk} = NEW.{fk}", f"WHERE id = NEW.{fk}")
    premature_ins_block = ref_sql.replace(
        f"WHEN (SELECT status FROM {htbl} WHERE {hpk} = NEW.{fk}) = 'sealed'",
        "WHEN 1 = 1",
    )

    spec = f"""Migrate the conservation-batch tables `{htbl}` (PK `{hpk}`) and `{dtbl}` (PK `{dpk}`) to enforce balanced sealing (`COUNT(*) >= 2` and `SUM({dcol}) = 0`) and full immutability once `status = 'sealed'`.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Backfill NULL `{htbl}.status` to `'draft'` and rebuild `{htbl}` (`{hpk}, tag, status`) with `status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'sealed'))`, and `{dtbl}` (`{dpk}, {fk}, {dcol}`) with `{dcol} INTEGER NOT NULL CHECK ({dcol} != 0)`.
2. Allow editing legs freely while `{htbl}.status = 'draft'`. Add a `BEFORE UPDATE OF status` trigger on `{htbl}` rejecting unsealing (`'sealed' -> 'draft'`) and rejecting `'draft' -> 'sealed'` unless the batch has at least 2 legs AND `SUM({dcol}) = 0`.
3. Add three triggers on `{dtbl}` (`BEFORE INSERT`, `BEFORE UPDATE`, `BEFORE DELETE`) rejecting any write touching a `'sealed'` batch."""

    return build_repair_task(
        task_id=f"{split}_consv_{idx:03d}",
        family="balanced_packet_legs_guard",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=diag,
        expected_tables={htbl: [hpk, "tag", "status"], dtbl: [dpk, fk, dcol]},
        row_specs={
            htbl: ([hpk, "tag", "status"], hpk),
            dtbl: ([dpk, fk, dcol], dpk),
        },
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
        partial_sqls=[no_del_lock, wrong_id_ref, premature_ins_block],
    )


# ---------------------------------------------------------------------------
# Train R2 Family 7: dual_actor_separation_guard
# ---------------------------------------------------------------------------

_SIGN_DOMAINS = [
    ("airframe_signoffs", "sign_pk", "tech_uid", "inspector_uid"),
    ("lab_calibrations", "cal_pk", "analyst_uid", "checker_uid"),
    ("weld_inspections", "weld_pk", "welder_uid", "ndt_uid"),
    ("patch_reviews", "rev_pk", "author_uid", "merger_uid"),
    ("assay_checks", "assay_pk", "chemist_uid", "qa_uid"),
    ("sluice_releases", "rel_pk", "operator_uid", "warden_uid"),
    ("rigging_signoffs", "rig_pk", "rigger_uid", "safety_uid"),
    ("ceremony_logs", "cer_pk", "custodian_uid", "witness_uid"),
]


def gen_dual_actor_separation_guard(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    tbl, pk, c1, c2 = _SIGN_DOMAINS[idx % len(_SIGN_DOMAINS)]
    bug_variant = idx % 2

    schema_sql = (
        f"CREATE TABLE {tbl} (\n"
        f"  {pk} INTEGER PRIMARY KEY,\n"
        f"  {c1} TEXT NOT NULL,\n"
        f"  {c2} TEXT,\n"
        f"  state TEXT\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {tbl} ({pk}, {c1}, {c2}, state) VALUES ({b+1}, 'emp_a', 'emp_b', 'verified');",
                f"INSERT INTO {tbl} ({pk}, {c1}, {c2}, state) VALUES ({b+2}, 'emp_c', 'emp_c', 'verified');",
                f"INSERT INTO {tbl} ({pk}, {c1}, {c2}, state) VALUES ({b+3}, 'emp_d', NULL, NULL);",
            ]
        )
        valid_defs = [
            {
                "name": "verify_with_distinct_second_actor",
                "sql": f"UPDATE {tbl} SET {c2} = 'emp_e', state = 'verified' WHERE {pk} = {b+3};",
                "check_tables": [tbl],
            },
            {
                "name": "insert_open_record",
                "sql": f"INSERT INTO {tbl} ({pk}, {c1}, {c2}, state) VALUES ({b+10}, 'emp_f', NULL, 'open');",
                "check_tables": [tbl],
            },
        ]
        invalid = [
            {
                "name": "reject_self_verify_update",
                "stmts": [f"UPDATE {tbl} SET {c2} = 'emp_d', state = 'verified' WHERE {pk} = {b+3};"],
                "watch_table": tbl,
                "watch_cols": [pk, c1, c2, "state"],
                "watch_order": pk,
            },
            {
                "name": "reject_verify_without_second_actor",
                "stmts": [f"UPDATE {tbl} SET state = 'verified' WHERE {pk} = {b+3};"],
                "watch_table": tbl,
                "watch_cols": [pk, c1, c2, "state"],
                "watch_order": pk,
            },
            {
                "name": "reject_mutate_verified_row",
                "stmts": [f"UPDATE {tbl} SET {c2} = 'emp_z' WHERE {pk} = {b+1};"],
                "watch_table": tbl,
                "watch_cols": [pk, c1, c2, "state"],
                "watch_order": pk,
            },
            {
                "name": "reject_change_first_actor",
                "stmts": [f"UPDATE {tbl} SET {c1} = 'emp_x' WHERE {pk} = {b+3};"],
                "watch_table": tbl,
                "watch_cols": [pk, c1, c2, "state"],
                "watch_order": pk,
            },
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(27000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  {c1} TEXT NOT NULL,
  {c2} TEXT,
  state TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'verified')),
  CHECK ({c2} IS NULL OR {c2} != {c1}),
  CHECK (state != 'verified' OR {c2} IS NOT NULL)
);
INSERT INTO {tbl}_new ({pk}, {c1}, {c2}, state)
SELECT {pk},
       {c1},
       CASE WHEN {c2} = {c1} THEN NULL ELSE {c2} END,
       CASE
         WHEN {c2} IS NOT NULL AND {c2} != {c1} AND state = 'verified' THEN 'verified'
         ELSE 'open'
       END
FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
CREATE TRIGGER trg_{tbl}_sign_guard
BEFORE UPDATE ON {tbl}
BEGIN
  SELECT RAISE(ABORT, 'verified signoff is immutable')
  WHERE OLD.state = 'verified';
  SELECT RAISE(ABORT, '{c1} is immutable')
  WHERE NEW.{c1} != OLD.{c1};
END;
COMMIT;"""

    if bug_variant == 0:
        buggy_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {tbl}_new (
  {pk} INTEGER PRIMARY KEY,
  {c1} TEXT NOT NULL,
  {c2} TEXT,
  state TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'verified')),
  CHECK ({c2} IS NULL OR {c2} != {c1}),
  CHECK (state != 'verified' OR {c2} IS NOT NULL)
);
INSERT INTO {tbl}_new ({pk}, {c1}, {c2}, state)
SELECT {pk}, {c1}, {c2}, COALESCE(state, 'open') FROM {tbl};
DROP TABLE {tbl};
ALTER TABLE {tbl}_new RENAME TO {tbl};
COMMIT;"""
        diag = [
            f"Legacy self-verified row ({c2} = {c1}) trips CHECK ({c2} != {c1}); reset {c2} to NULL and state to 'open' during backfill.",
            f"Missing BEFORE UPDATE trigger enforcing OLD.state = 'verified' immutability and {c1} immutability.",
        ]
    else:
        buggy_sql = ref_sql.replace("WHERE OLD.state = 'verified';", "WHERE NEW.state = 'verified';")
        diag = [
            "Trigger checks NEW.state = 'verified' instead of OLD.state = 'verified', blocking valid open -> verified transitions.",
        ]

    # Targeted GRPO negatives: (1) checks NEW.state='verified', (2) omits c1 immutability, (3) forgets legacy reset.
    wrong_new_state = ref_sql.replace("WHERE OLD.state = 'verified';", "WHERE NEW.state = 'verified';")
    no_c1_immut = ref_sql.replace(f"  SELECT RAISE(ABORT, '{c1} is immutable')\n  WHERE NEW.{c1} != OLD.{c1};\n", "")
    no_cleanup = ref_sql.replace(
        f"       CASE WHEN {c2} = {c1} THEN NULL ELSE {c2} END,\n"
        f"       CASE\n"
        f"         WHEN {c2} IS NOT NULL AND {c2} != {c1} AND state = 'verified' THEN 'verified'\n"
        f"         ELSE 'open'\n"
        f"       END",
        f"       {c2}, COALESCE(state, 'open')",
    )

    spec = f"""Migrate the dual-control signoff table `{tbl}` (PK `{pk}`) to scrub legacy self-signoffs before enforcing strict two-person separation and verified immutability.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Clean legacy rows during backfill: if `{c2} = {c1}`, set `{c2} = NULL` and `state = 'open'`; keep `state = 'verified'` ONLY when `{c2} IS NOT NULL AND {c2} != {c1} AND state = 'verified'`, otherwise `'open'`.
2. Rebuild `{tbl}` (`{pk}, {c1}, {c2}, state`) with `CHECK (state IN ('open', 'verified'))`, `CHECK ({c2} IS NULL OR {c2} != {c1})`, and `CHECK (state != 'verified' OR {c2} IS NOT NULL)`.
3. Add a `BEFORE UPDATE` trigger blocking any modification to rows where `OLD.state = 'verified'` AND blocking changes to `{c1}` (while allowing valid `open -> verified` updates with distinct `{c2}`)."""

    return build_repair_task(
        task_id=f"{split}_dual_{idx:03d}",
        family="dual_actor_separation_guard",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=diag,
        expected_tables={tbl: [pk, c1, c2, "state"]},
        row_specs={tbl: ([pk, c1, c2, "state"], pk)},
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
        partial_sqls=[wrong_new_state, no_c1_immut, no_cleanup],
    )


# ---------------------------------------------------------------------------
# Train R2 Family 8: ttl_archive_move_guard
# ---------------------------------------------------------------------------

_ARCHIVE_DOMAINS = [
    ("live_caches", "retired_caches", "cache_pk", "cache_tag"),
    ("live_sandboxes", "retired_sandboxes", "box_pk", "box_tag"),
    ("live_workers", "retired_workers", "worker_pk", "worker_tag"),
    ("live_previews", "retired_previews", "preview_pk", "preview_tag"),
    ("live_volumes", "retired_volumes", "vol_pk", "vol_tag"),
    ("live_trials", "retired_trials", "trial_pk", "trial_tag"),
    ("live_branches", "retired_branches", "branch_pk", "branch_tag"),
    ("live_fixtures", "retired_fixtures", "fix_pk", "fix_tag"),
]


def gen_ttl_archive_move_guard(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    ltbl, rtbl, pk, tcol = _ARCHIVE_DOMAINS[idx % len(_ARCHIVE_DOMAINS)]
    cutoff = rng.choice([1700001000, 1710001000, 1720001000])
    bug_variant = idx % 2

    schema_sql = (
        f"CREATE TABLE {ltbl} (\n"
        f"  {pk} INTEGER PRIMARY KEY,\n"
        f"  {tcol} TEXT NOT NULL,\n"
        f"  created_at INTEGER NOT NULL,\n"
        f"  expires_at INTEGER NOT NULL\n"
        f");"
    )

    def _snap(base_id: int, r_rng: random.Random):
        b = base_id
        seed_sql = "\n".join(
            [
                f"INSERT INTO {ltbl} ({pk}, {tcol}, created_at, expires_at) VALUES ({b+1}, 'live_a_{b}', {cutoff - 500}, {cutoff + 500});",
                f"INSERT INTO {ltbl} ({pk}, {tcol}, created_at, expires_at) VALUES ({b+2}, 'exp_b_{b}', {cutoff - 900}, {cutoff - 10});",
                f"INSERT INTO {ltbl} ({pk}, {tcol}, created_at, expires_at) VALUES ({b+3}, 'exp_c_{b}', {cutoff - 400}, {cutoff});",
            ]
        )
        valid_defs = [
            {
                "name": "delete_live_row_auto_archives",
                "sql": f"DELETE FROM {ltbl} WHERE {pk} = {b+1};",
                "check_tables": [ltbl, rtbl],
            },
            {
                "name": "insert_future_live_row",
                "sql": f"INSERT INTO {ltbl} ({pk}, {tcol}, created_at, expires_at) VALUES ({b+10}, 'live_new_{b}', {cutoff + 10}, {cutoff + 900});",
                "check_tables": [ltbl, rtbl],
            },
        ]
        invalid = [
            {
                "name": "reject_expires_before_created",
                "stmts": [f"INSERT INTO {ltbl} ({pk}, {tcol}, created_at, expires_at) VALUES ({b+20}, 'bad_ttl', {cutoff + 200}, {cutoff + 100});"],
                "watch_table": ltbl,
                "watch_cols": [pk, tcol, "created_at", "expires_at"],
                "watch_order": pk,
            },
            {
                "name": "reject_update_retired_archive",
                "stmts": [f"UPDATE {rtbl} SET reason = 'edited' WHERE {pk} = {b+2};"],
                "watch_table": rtbl,
                "watch_cols": [pk, tcol, "expires_at", "reason"],
                "watch_order": pk,
            },
            {
                "name": "reject_delete_retired_archive",
                "stmts": [f"DELETE FROM {rtbl} WHERE {pk} = {b+2};"],
                "watch_table": rtbl,
                "watch_cols": [pk, tcol, "expires_at", "reason"],
                "watch_order": pk,
            },
        ]
        return seed_sql, valid_defs, invalid

    vis_seed, vis_val, vis_inv = _snap(10 + idx * 30, random.Random(rng.randint(1, 10**9)))
    hid_seed, hid_val, hid_inv = _snap(28000 + idx * 30, random.Random(rng.randint(1, 10**9)))

    ref_sql = f"""BEGIN TRANSACTION;
CREATE TABLE {rtbl} (
  {pk} INTEGER PRIMARY KEY,
  {tcol} TEXT NOT NULL,
  expires_at INTEGER NOT NULL,
  reason TEXT NOT NULL CHECK (reason IN ('expired', 'deleted'))
);
INSERT INTO {rtbl} ({pk}, {tcol}, expires_at, reason)
SELECT {pk}, {tcol}, expires_at, 'expired'
FROM {ltbl}
WHERE expires_at <= {cutoff};
CREATE TABLE {ltbl}_new (
  {pk} INTEGER PRIMARY KEY,
  {tcol} TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL CHECK (expires_at > created_at)
);
INSERT INTO {ltbl}_new ({pk}, {tcol}, created_at, expires_at)
SELECT {pk}, {tcol}, created_at, expires_at
FROM {ltbl}
WHERE expires_at > {cutoff};
DROP TABLE {ltbl};
ALTER TABLE {ltbl}_new RENAME TO {ltbl};
CREATE TRIGGER trg_{ltbl}_archive_on_del
AFTER DELETE ON {ltbl}
BEGIN
  INSERT INTO {rtbl} ({pk}, {tcol}, expires_at, reason)
  VALUES (OLD.{pk}, OLD.{tcol}, OLD.expires_at, 'deleted');
END;
CREATE TRIGGER trg_{rtbl}_no_upd
BEFORE UPDATE ON {rtbl}
BEGIN
  SELECT RAISE(ABORT, 'retired archive is immutable');
END;
CREATE TRIGGER trg_{rtbl}_no_del
BEFORE DELETE ON {rtbl}
BEGIN
  SELECT RAISE(ABORT, 'retired archive is immutable');
END;
COMMIT;"""

    if bug_variant == 0:
        buggy_sql = ref_sql.replace(
            f"SELECT {pk}, {tcol}, expires_at, 'expired'",
            f"SELECT {pk}, {tcol}, expires_at",
        )
        diag = [
            f"INSERT INTO {rtbl} lists 4 columns ({pk}, {tcol}, expires_at, reason) but SELECT supplies only 3 values (missing 'expired').",
        ]
    else:
        buggy_sql = ref_sql[: ref_sql.find(f"CREATE TRIGGER trg_{ltbl}_archive_on_del")] + "COMMIT;"
        diag = [
            f"Missing AFTER DELETE trigger on {ltbl} to archive deleted rows into {rtbl}.",
            f"Missing BEFORE UPDATE and BEFORE DELETE immutability triggers on {rtbl}.",
        ]

    # Targeted GRPO negatives: (1) column-count mismatch in INSERT...SELECT, (2) missing AFTER DELETE archive trigger, (3) wrong 'id' in OLD.id.
    col_mismatch = ref_sql.replace(
        f"SELECT {pk}, {tcol}, expires_at, 'expired'",
        f"SELECT {pk}, {tcol}, expires_at",
    )
    wrong_old_id = ref_sql.replace(f"VALUES (OLD.{pk},", "VALUES (OLD.id,")
    no_immut = ref_sql[: ref_sql.find(f"CREATE TRIGGER trg_{rtbl}_no_upd")] + "COMMIT;"

    spec = f"""Migrate the ephemeral table `{ltbl}` (PK `{pk}`) to move legacy expired rows (`expires_at <= {cutoff}`) into an immutable archive table `{rtbl}` and automatically archive future deletes.

### Legacy Schema
```sql
{schema_sql}
```

### Legacy Sample Snapshot (visible subset; hidden rows will also be tested)
```sql
{vis_seed}
```

### Requirements
1. Create `{rtbl}` (`{pk}, {tcol}, expires_at, reason`) with `reason TEXT NOT NULL CHECK (reason IN ('expired', 'deleted'))` and move all rows from `{ltbl}` with `expires_at <= {cutoff}` into `{rtbl}` with `reason = 'expired'` (matching all 4 columns explicitly).
2. Rebuild `{ltbl}` (`{pk}, {tcol}, created_at, expires_at`) retaining only rows with `expires_at > {cutoff}` and enforcing `CHECK (expires_at > created_at)`.
3. Add an `AFTER DELETE` trigger on `{ltbl}` inserting `(OLD.{pk}, OLD.{tcol}, OLD.expires_at, 'deleted')` into `{rtbl}`.
4. Add `BEFORE UPDATE` and `BEFORE DELETE` triggers on `{rtbl}` calling `RAISE(ABORT, ...)` so archived rows are strictly immutable."""

    return build_repair_task(
        task_id=f"{split}_ttlarc_{idx:03d}",
        family="ttl_archive_move_guard",
        split=split,
        seed=idx,
        spec_markdown=spec,
        schema_sql=schema_sql,
        vis_seed_sql=vis_seed,
        hid_seed_sql=hid_seed,
        ref_sql=ref_sql,
        buggy_sql=buggy_sql,
        diagnosis_notes=diag,
        expected_tables={
            ltbl: [pk, tcol, "created_at", "expires_at"],
            rtbl: [pk, tcol, "expires_at", "reason"],
        },
        row_specs={
            ltbl: ([pk, tcol, "created_at", "expires_at"], pk),
            rtbl: ([pk, tcol, "expires_at", "reason"], pk),
        },
        vis_valid_defs=vis_val,
        hid_valid_defs=hid_val,
        vis_invalid=vis_inv,
        hid_invalid=hid_inv,
        partial_sqls=[col_mismatch, wrong_old_id, no_immut],
    )


TRAIN_R2_NEW_GENERATORS = [
    ("custom_pk_uniqueness_and_clamp", gen_custom_pk_uniqueness_and_clamp),
    ("parent_counter_trigger_sync", gen_parent_counter_trigger_sync),
    ("ordered_span_disjoint_guard", gen_ordered_span_disjoint_guard),
    ("acyclic_dependency_graph_cte", gen_acyclic_dependency_graph_cte),
    ("sliding_window_rate_guard", gen_sliding_window_rate_guard),
    ("balanced_packet_legs_guard", gen_balanced_packet_legs_guard),
    ("dual_actor_separation_guard", gen_dual_actor_separation_guard),
    ("ttl_archive_move_guard", gen_ttl_archive_move_guard),
]
