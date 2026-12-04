"""Shared schema, prompt formatting, JSON extraction, and exact RCPSP solver for ChronoPlan-Guard."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

CHRONOPLAN_SYSTEM_PROMPT = (
    "You are ChronoPlan-Guard, an exact formal cluster and fab schedule repair engine.\n"
    "Given a broken execution schedule JSON and formal scheduling constraints, output a valid repaired schedule JSON.\n"
    "Exact verification rules:\n"
    "1. Schedule EVERY task id listed in spec.tasks with a non-negative integer start time; end = start + duration.\n"
    "   Do not drop, rename, or add tasks. Preserve every task listed in spec.pinned_starts at its exact integer start.\n"
    "2. Temporal windows: for every task, release <= start and end <= deadline and end <= horizon.\n"
    "   For each blackout interval [b0, b1) on a task, the active interval [start, end) must not overlap [b0, b1) "
    "(i.e., end <= b0 or start >= b1).\n"
    "3. Precedence with lag: for every [u, v, lag] in spec.precedence, start[v] >= end[u] + lag.\n"
    "4. Renewable capacities: at every integer tick t in [0, horizon), total active cpu <= cap_cpu[t] "
    "and total active power_kw <= cap_power[t].\n"
    "5. Mutex & cooldown: for every mutex group {name, tasks, cooldown}, no two tasks in the group overlap, "
    "and between any consecutive pair (a before b), start[b] >= end[a] + cooldown.\n"
    "6. Makespan bound: max(end[i]) <= spec.max_makespan.\n"
    'Output ONLY a single JSON object (optionally in a ```json code block) with exact top-level key "schedule":\n'
    '{"schedule": {"task_id": start_int, ...}}'
)

_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought.*?(?:<channel\|>|$)", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def strip_thought_blocks(text: str) -> str:
    """Remove Gemma-4 thought channels and generic think tags before parsing."""
    cleaned = _GEMMA_THOUGHT_RE.sub("", text)
    cleaned = _THINK_RE.sub("", cleaned)
    return cleaned.strip()


def extract_json_schedule(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model completion text without exec/eval."""
    if not isinstance(text, str):
        return None
    cleaned = strip_thought_blocks(text)
    if not cleaned:
        return None
    fences = _FENCE_RE.findall(cleaned)
    candidates = [fences[-1], cleaned] if fences else [cleaned]
    for cand in candidates:
        s = cand.find("{")
        e = cand.rfind("}")
        if s < 0 or e <= s:
            continue
        try:
            obj = json.loads(cand[s : e + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def format_gold_completion(schedule: dict[str, int]) -> str:
    """Canonical compact JSON completion for SFT and Offline GRPO."""
    ordered = {k: int(schedule[k]) for k in sorted(schedule.keys())}
    return json.dumps({"schedule": ordered}, separators=(", ", ": "))


def compute_prompt_hash(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def compute_spec_fingerprint(spec: dict[str, Any]) -> str:
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def solve_chronoplan_exact(
    spec: dict[str, Any],
    max_nodes: int = 40000,
    find_true_optimum: bool = True,
) -> dict[str, int] | None:
    """Exact deterministic branch-and-bound RCPSP solver with lags, blackouts, pins, and mutex cooldowns."""
    tasks = spec["tasks"]
    tmap = {t["id"]: t for t in tasks}
    horizon = int(spec["horizon"])
    preds: dict[str, list[tuple[str, int]]] = {t["id"]: [] for t in tasks}
    succs: dict[str, list[tuple[str, int]]] = {t["id"]: [] for t in tasks}
    indeg: dict[str, int] = {t["id"]: 0 for t in tasks}
    for u, v, lag in spec["precedence"]:
        preds[v].append((u, int(lag)))
        succs[u].append((v, int(lag)))
        indeg[v] += 1

    order: list[str] = []
    avail = [tid for tid, d in indeg.items() if d == 0]
    while avail:
        avail.sort(
            key=lambda tid: (
                0 if tid in spec.get("pinned_starts", {}) else 1,
                tmap[tid]["deadline"],
                -tmap[tid]["duration"],
                tid,
            )
        )
        cur = avail.pop(0)
        order.append(cur)
        for nxt, _ in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                avail.append(nxt)
    if len(order) != len(tasks):
        return None

    mutex_of: dict[str, list[tuple[str, int]]] = {t["id"]: [] for t in tasks}
    for mg in spec["mutex_groups"]:
        cd = int(mg["cooldown"])
        for a in mg["tasks"]:
            for b in mg["tasks"]:
                if a != b:
                    mutex_of[a].append((b, cd))

    pinned = {k: int(v) for k, v in spec.get("pinned_starts", {}).items()}
    cap_cpu = spec["cap_cpu"]
    cap_pwr = spec["cap_power"]
    cpu_used = [0] * horizon
    pwr_used = [0] * horizon
    assigned: dict[str, int] = {}

    best: dict[str, int] | None = None
    best_ms = int(spec["max_makespan"]) + 1
    nodes = [0]

    def dfs(idx: int, cur_ms: int) -> None:
        nonlocal best, best_ms
        nodes[0] += 1
        if nodes[0] > max_nodes or cur_ms >= best_ms:
            return
        if idx == len(order):
            best = dict(assigned)
            best_ms = cur_ms
            return
        tid = order[idx]
        info = tmap[tid]
        dur = int(info["duration"])
        lb = int(info["release"])
        for u, lag in preds[tid]:
            lb = max(lb, assigned[u] + int(tmap[u]["duration"]) + lag)
        ub = min(int(info["deadline"]) - dur, horizon - dur, best_ms - 1 - dur)
        if tid in pinned:
            p = pinned[tid]
            cands = [p] if lb <= p <= ub else []
        else:
            cands = list(range(lb, ub + 1))

        blackouts = info.get("blackouts", [])
        c_req = int(info["cpu"])
        p_req = int(info["power_kw"])
        mtx = mutex_of[tid]

        for st in cands:
            en = st + dur
            if en >= best_ms:
                break
            bad = False
            for b0, b1 in blackouts:
                if not (en <= b0 or st >= b1):
                    bad = True
                    break
            if bad:
                continue
            for other, cd in mtx:
                if other in assigned:
                    os0 = assigned[other]
                    oe0 = os0 + int(tmap[other]["duration"])
                    if not (en + cd <= os0 or st >= oe0 + cd):
                        bad = True
                        break
            if bad:
                continue
            for tk in range(st, en):
                if cpu_used[tk] + c_req > cap_cpu[tk] or pwr_used[tk] + p_req > cap_pwr[tk]:
                    bad = True
                    break
            if bad:
                continue

            assigned[tid] = st
            for tk in range(st, en):
                cpu_used[tk] += c_req
                pwr_used[tk] += p_req
            dfs(idx + 1, cur_ms if cur_ms >= en else en)
            for tk in range(st, en):
                cpu_used[tk] -= c_req
                pwr_used[tk] -= p_req
            del assigned[tid]
            if not find_true_optimum and best is not None:
                return

    dfs(0, 0)
    return best


def make_task_record(
    task_id: str,
    family: str,
    split: str,
    scenario_title: str,
    spec: dict[str, Any],
    broken_schedule: dict[str, int],
    gold_schedule: dict[str, int],
    optimal_makespan: int,
) -> dict[str, Any]:
    """Assemble a canonical ChronoPlan-Guard task record."""
    ordered_broken = {k: int(broken_schedule[k]) for k in sorted(broken_schedule.keys())}
    ordered_gold = {k: int(gold_schedule[k]) for k in sorted(gold_schedule.keys())}
    user_msg = (
        f"Scenario: {scenario_title} (family: {family})\n"
        f"Broken schedule:\n{json.dumps({'schedule': ordered_broken}, separators=(',', ':'))}\n"
        f"Constraints spec:\n{json.dumps(spec, separators=(',', ':'))}\n"
        "Repair the schedule to satisfy every constraint and return ONLY the JSON object."
    )
    prompt = [
        {"role": "system", "content": CHRONOPLAN_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return {
        "task_id": task_id,
        "family": family,
        "split": split,
        "scenario_title": scenario_title,
        "prompt_hash": compute_prompt_hash(prompt),
        "spec_fingerprint": compute_spec_fingerprint(spec),
        "optimal_makespan": int(optimal_makespan),
        "spec": spec,
        "broken_schedule": ordered_broken,
        "gold_schedule": ordered_gold,
        "gold_completion": format_gold_completion(ordered_gold),
        "prompt": prompt,
    }
