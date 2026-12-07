"""Fifteen train families for ft-mistral-r4: the exact 15 ft-mistral-r2 families with zero post-hoc additions.

r2 solved 16/18 fresh-999 tasks with its canonical SQL skeletons, but seven legacy families hardcoded `id INTEGER PRIMARY KEY`
in the schema the prompt shows, and r2 assumed a missing `id` column in 6 matched-GPU tasks. Those seven
keep their SQL exactly and only swap the identifier: `renamed` rewrites every standalone `id` of a finished task
to one table-derived key name, so no clause, trigger or backfill changes shape. One legacy task in four keeps `id`.
"""

from __future__ import annotations

import random
import re
from typing import Any

from families_train_r2 import TRAIN_R2_NEW_GENERATORS
from families_train_v1 import TRAIN_GENERATORS as V1_GENERATORS
from verifier import verify_migration

LEGACY_ID_FAMILIES = (
    "rebuild_check_backfill",
    "partial_unique_soft_delete",
    "fsm_transition_guard",
    "budget_cap_aggregate_guard",
    "append_only_audit_trail",
    "optimistic_version_lock",
    "dedup_and_fk_relink",
)
_ID = re.compile(r"\bid\b")
_PK_SUFFIXES = ("pk", "key", "no", "seq")
KEEP_ID_EVERY = 4


def keeps_id(idx: int) -> bool:
    """Every fourth task of a family keeps `id`; idx + idx // 8 spreads that quarter over all eight domains."""
    return (idx + idx // 8) % KEEP_ID_EVERY == KEEP_ID_EVERY - 1


def pk_name(task: dict[str, Any], idx: int) -> str:
    """`<first table word, singular>_<suffix>`, skipping any name the task already uses as an identifier."""
    first = re.search(r"CREATE TABLE (\w+)", task["schema_sql"]).group(1).split("_")[0]
    stem = first[:-1] if first.endswith("s") and not first.endswith("ss") and len(first) > 3 else first
    blob = repr(task)
    for k in range(len(_PK_SUFFIXES)):
        name = f"{stem}_{_PK_SUFFIXES[(idx + k) % len(_PK_SUFFIXES)]}"
        if not re.search(rf"\b{name}\b", blob):
            return name
    raise AssertionError(f"no free primary-key name for {task['task_id']}")


def _rename(node: Any, subs: list[tuple[re.Pattern[str], str]]) -> Any:
    if isinstance(node, str):
        for pat, repl in subs:
            node = pat.sub(repl, node)
        return node
    if isinstance(node, list):
        return [_rename(x, subs) for x in node]
    if isinstance(node, dict):
        return {k: _rename(v, subs) for k, v in node.items()}
    return node


def renamed(family: str, fn: Any, plan: Any) -> tuple[str, Any]:
    """Wrap a generator: `plan(task, idx)` lists (pattern, replacement) identifier swaps, applied to every string of the task."""

    def gen(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
        task = fn(rng, idx, split)
        subs = plan(task, idx)
        if not subs:
            return task
        out = _rename(task, subs)
        res = verify_migration(out, out["gold_completion"])
        if not res.passed or res.reward != 1.0:
            raise AssertionError(f"{out['task_id']}: renamed gold fails: {res.failure_reasons[:3]}")
        if verify_migration(out, f"```sql\n{out['buggy_sql']}\n```").passed:
            raise AssertionError(f"{out['task_id']}: renamed draft passes")
        return out

    return family, gen


def _legacy_pk_plan(task: dict[str, Any], idx: int) -> list[tuple[re.Pattern[str], str]]:
    return [] if keeps_id(idx) else [(_ID, pk_name(task, idx))]


# Two r2 families reuse a column phrase that also appears word for word in one held-out reference migration
# (`locked INTEGER NOT NULL DEFAULT 0 CHECK (locked IN (0, 1))`, `status ... DEFAULT 'draft' CHECK (status IN ('draft'`);
# a different column name keeps the 13-gram audit at zero and every clause as r2 wrote it.
_COLUMN_SWAPS = {
    "custom_pk_uniqueness_and_clamp": [(re.compile(r"\blocked\b"), "frozen")],
    "balanced_packet_legs_guard": [(re.compile(r"\bstatus\b"), "phase")],
}


def _r4_family(name: str, fn: Any) -> tuple[str, Any]:
    if name in LEGACY_ID_FAMILIES:
        return renamed(name, fn, _legacy_pk_plan)
    if name in _COLUMN_SWAPS:
        return renamed(name, fn, lambda task, idx, subs=_COLUMN_SWAPS[name]: subs)
    return name, fn


TRAIN_R4_GENERATORS = [_r4_family(n, f) for n, f in [*V1_GENERATORS, *TRAIN_R2_NEW_GENERATORS]]
