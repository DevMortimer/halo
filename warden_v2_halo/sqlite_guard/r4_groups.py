"""Contrast-group construction shared by the deterministic fallback builder and the on-policy harvest.

A group is one prompt with GROUP_SIZE verified completions: at least one passing (the gold, or the policy's own win)
and at least one failing. Hard negatives are selected using the sqlite3 verifier's continuous score, while the
GRPO training rewards are strict-gated (1.0 if passed else 0.0) so no strict-fail completion ever gets positive advantage.
"""

from __future__ import annotations

import re
from typing import Any, Callable

GROUP_SIZE = 4
_NOTE_RE = re.compile(r"^Diagnosis:\n- (.+)")


def strict_reward(passed: bool) -> float:
    return 1.0 if passed else 0.0


def _average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def count_strict_fail_positive_advantages(rewards: list[float], passed_flags: list[bool]) -> dict[str, int]:
    """Count strict-fail completions receiving positive advantage under z_norm or quantile_norm."""
    n = len(rewards)
    if n == 0:
        return {"z_norm": 0, "quantile_norm": 0}
    mean_r = sum(rewards) / n
    ranks = _average_ranks(rewards)
    mid_rank = 0.5 * (n + 1)
    z_pos = sum(1 for r, ok in zip(rewards, passed_flags) if (not ok) and (r - mean_r) > 1e-12)
    q_pos = sum(1 for rk, ok in zip(ranks, passed_flags) if (not ok) and (rk - mid_rank) > 1e-12)
    return {"z_norm": z_pos, "quantile_norm": q_pos}


def assert_strict_fail_nonpositive_advantage(rewards: list[float], passed_flags: list[bool], where: str = "") -> None:
    leaks = count_strict_fail_positive_advantages(rewards, passed_flags)
    if leaks["z_norm"] > 0 or leaks["quantile_norm"] > 0:
        raise AssertionError(f"{where}: strict-fail completion received positive GRPO advantage: {leaks}")


def completion_text(task: dict[str, Any], sql: str) -> str:
    """A wrong repair in the same shape as the gold answer: its first diagnosis line, then the fenced SQL."""
    m = _NOTE_RE.match(task["gold_completion"])
    note = m.group(1) if m else "Repair the draft migration."
    return f"Diagnosis:\n- {note}\n\n```sql\n{sql}\n```"


def verified_negatives(task: dict[str, Any], verify: Callable[[dict[str, Any], str], Any]) -> list[tuple[str, float, str]]:
    """Distinct failing completions (text, reward, source) built from the task's draft and fault mutants, hardest (highest reward) first."""
    gold = task["gold_completion"].strip()
    sources = [("buggy_draft", task["buggy_sql"]), *[(f"fault_mutant_{i}", s) for i, s in enumerate(task.get("partial_sqls") or [])]]
    seen, out = {gold}, []
    for src, sql in sources:
        text = completion_text(task, sql).strip()
        if text in seen:
            continue
        res = verify(task, text)
        if res.passed or res.reward >= 1.0:
            continue
        seen.add(text)
        out.append((text, float(res.reward), src))
    return sorted(out, key=lambda x: (-x[1], x[2]))


def make_group(task: dict[str, Any], picked: list[tuple[str, float, str]]) -> dict[str, Any]:
    verifier_rewards = [float(r) for _, r, _ in picked]
    passed_flags = [r >= 1.0 - 1e-6 for r in verifier_rewards]
    strict_rewards = [strict_reward(ok) for ok in passed_flags]
    assert_strict_fail_nonpositive_advantage(strict_rewards, passed_flags, where=str(task.get("task_id", "")))
    return {
        "task_id": task["task_id"],
        "family": task["family"],
        "tables": task["tables"],
        "prompt_hash": task["prompt_hash"],
        "prompt": task["prompt"],
        "completions": [[{"role": "assistant", "content": t}] for t, _, _ in picked],
        "rewards": strict_rewards,
        "verifier_rewards": verifier_rewards,
        "passed": passed_flags,
        "sources": [s for _, _, s in picked],
    }


def fallback_group(task: dict[str, Any], verify: Callable[[dict[str, Any], str], Any]) -> dict[str, Any]:
    """Gold plus the three hardest distinct failing completions of the task."""
    gold = task["gold_completion"].strip()
    gres = verify(task, gold)
    if not gres.passed or gres.reward != 1.0:
        raise AssertionError(f"gold failed the verifier on {task['task_id']}: {gres.failure_reasons}")
    negs = verified_negatives(task, verify)
    if len(negs) < GROUP_SIZE - 1:
        raise AssertionError(f"{task['task_id']}: only {len(negs)} distinct failing completions")
    return make_group(task, [(gold, 1.0, "gold"), *negs[: GROUP_SIZE - 1]])


def validate_group(row: dict[str, Any], task: dict[str, Any], verify: Callable[[dict[str, Any], str], Any]) -> None:
    """Re-verify a group: GROUP_SIZE distinct answers, strict-gated GRPO rewards, exact verifier rewards, one pass and one fail."""
    where = f"{row.get('task_id')}"
    texts = [c[0]["content"] for c in row["completions"]]
    assert len(texts) == len(row["rewards"]) == len(row["sources"]) == GROUP_SIZE and len(set(texts)) == GROUP_SIZE, f"{where}: not {GROUP_SIZE} distinct answers"
    assert row["prompt"] == task["prompt"] and row["prompt_hash"] == task["prompt_hash"], f"{where}: prompt mismatch"
    results = [verify(task, t) for t in texts]
    passed_flags = [bool(r.passed) for r in results]
    expected_strict = [strict_reward(ok) for ok in passed_flags]
    assert all(abs(e - w) < 1e-5 for e, w in zip(expected_strict, row["rewards"])), f"{where}: rewards are not strict-gated"
    if "verifier_rewards" in row:
        assert all(abs(float(r.reward) - w) < 1e-5 for r, w in zip(results, row["verifier_rewards"])), f"{where}: verifier_rewards mismatch"
    if "passed" in row:
        assert list(row["passed"]) == passed_flags, f"{where}: passed flags mismatch"
    assert any(passed_flags) and not all(passed_flags), f"{where}: degenerate group"
    assert max(row["rewards"]) > min(row["rewards"]), f"{where}: tied rewards"
    assert_strict_fail_nonpositive_advantage(row["rewards"], passed_flags, where=where)
