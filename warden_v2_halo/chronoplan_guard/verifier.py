"""Exact <1ms discrete-time RCPSP + mutex + thermal/power verifier for ChronoPlan-Guard.

Zero exec(), zero eval(), zero subprocess, zero LLM judge.
Verifies exact temporal windows, blackouts, precedence with lags, time-indexed renewable
CPU and power capacity curves, mutex exclusion and cooldown windows, pinned-task immutability,
and makespan SLA bounds in ~0.04 ms per completion.
"""

from __future__ import annotations

import copy
import time
from typing import Any

from common import extract_json_schedule, format_gold_completion


def verify_completion(
    completion: str | dict[str, Any],
    task: dict[str, Any],
) -> dict[str, Any]:
    """Verify a candidate schedule completion against all formal ChronoPlan-Guard constraints."""
    t0 = time.perf_counter()
    spec = task["spec"]
    tmap = {t["id"]: t for t in spec["tasks"]}
    expected_ids = set(tmap.keys())

    if isinstance(completion, dict):
        obj: dict[str, Any] | None = completion
    else:
        obj = extract_json_schedule(completion)

    # Tier 0: strict JSON schema & exact task key set
    if not isinstance(obj, dict) or set(obj.keys()) != {"schedule"}:
        return _result(False, 0.0, 0, ["invalid_top_level_schema"], t0)
    sched = obj.get("schedule")
    if not isinstance(sched, dict):
        return _result(False, 0.0, 0, ["schedule_not_dict"], t0)
    got_ids = set(sched.keys())
    if got_ids != expected_ids:
        missing = sorted(expected_ids - got_ids)
        extra = sorted(got_ids - expected_ids)
        return _result(False, 0.0, 0, [f"task_keys_mismatch:missing={missing}:extra={extra}"], t0)

    starts: dict[str, int] = {}
    for tid, val in sched.items():
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            return _result(False, 0.0, 0, [f"invalid_start_value:{tid}={val!r}"], t0)
        starts[tid] = val

    horizon = int(spec["horizon"])
    ends = {tid: starts[tid] + int(tmap[tid]["duration"]) for tid in tmap}
    failures: list[str] = []

    # Tier 1: Temporal windows (release, deadline, horizon, blackout) + precedence with lags
    t1_total = 0
    t1_pass = 0
    for tid, info in tmap.items():
        st, en = starts[tid], ends[tid]
        # release
        t1_total += 1
        if st >= int(info["release"]):
            t1_pass += 1
        else:
            failures.append(f"release:{tid}:{st}<{info['release']}")
        # deadline & horizon
        t1_total += 1
        if en <= int(info["deadline"]) and en <= horizon:
            t1_pass += 1
        else:
            failures.append(f"deadline:{tid}:{en}>min({info['deadline']},{horizon})")
        # blackouts
        for b0, b1 in info.get("blackouts", []):
            t1_total += 1
            if en <= int(b0) or st >= int(b1):
                t1_pass += 1
            else:
                failures.append(f"blackout:{tid}:[{st},{en})x[{b0},{b1})")

    for u, v, lag in spec["precedence"]:
        t1_total += 1
        req = ends[u] + int(lag)
        if starts[v] >= req:
            t1_pass += 1
        else:
            failures.append(f"precedence:{u}->{v}:start={starts[v]}<{req}")

    if t1_pass < t1_total:
        frac = t1_pass / max(1, t1_total)
        reward = round(0.10 + 0.20 * frac, 4)
        return _result(False, reward, 1, failures, t0, makespan=max(ends.values()))

    # Tier 2: Renewable CPU and thermal/power capacity curves over every integer tick
    cap_cpu = spec["cap_cpu"]
    cap_pwr = spec["cap_power"]
    cpu_used = [0] * horizon
    pwr_used = [0] * horizon
    for tid, info in tmap.items():
        c_req = int(info["cpu"])
        p_req = int(info["power_kw"])
        for tk in range(starts[tid], ends[tid]):
            cpu_used[tk] += c_req
            pwr_used[tk] += p_req

    t2_total = 2 * horizon
    t2_pass = 0
    for tk in range(horizon):
        if cpu_used[tk] <= int(cap_cpu[tk]):
            t2_pass += 1
        else:
            failures.append(f"cpu_cap@{tk}:{cpu_used[tk]}>{cap_cpu[tk]}")
        if pwr_used[tk] <= int(cap_pwr[tk]):
            t2_pass += 1
        else:
            failures.append(f"power_cap@{tk}:{pwr_used[tk]}>{cap_pwr[tk]}")

    if t2_pass < t2_total:
        frac = t2_pass / max(1, t2_total)
        reward = round(0.35 + 0.20 * frac, 4)
        return _result(False, reward, 2, failures, t0, makespan=max(ends.values()))

    # Tier 3: Mutex exclusion groups and cooldown gaps
    t3_total = 0
    t3_pass = 0
    for mg in spec["mutex_groups"]:
        cd = int(mg["cooldown"])
        members = sorted(mg["tasks"], key=lambda x: (starts[x], ends[x], x))
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                t3_total += 1
                if starts[b] >= ends[a] + cd:
                    t3_pass += 1
                else:
                    failures.append(
                        f"mutex_cooldown:{mg['name']}:{a}[{starts[a]},{ends[a]})/{b}[{starts[b]},{ends[b]})<cd={cd}"
                    )

    if t3_pass < t3_total:
        frac = t3_pass / max(1, t3_total)
        reward = round(0.60 + 0.15 * frac, 4)
        return _result(False, reward, 3, failures, t0, makespan=max(ends.values()))

    # Tier 4: Makespan SLA bound and pinned_starts immutability
    makespan = max(ends.values())
    max_ms = int(spec["max_makespan"])
    t4_fail = 0
    if makespan > max_ms:
        t4_fail += 1
        failures.append(f"makespan:{makespan}>{max_ms}")
    pinned = spec.get("pinned_starts", {})
    for tid, fixed_s in pinned.items():
        if starts[tid] != int(fixed_s):
            t4_fail += 1
            failures.append(f"pinned_moved:{tid}:{starts[tid]}!={fixed_s}")

    if t4_fail > 0:
        over = max(0, makespan - max_ms)
        pin_pen = sum(1 for tid, fs in pinned.items() if starts[tid] != int(fs))
        pen = min(0.10, 0.025 * over + 0.04 * pin_pen)
        reward = round(0.90 - pen, 4)
        return _result(False, reward, 4, failures, t0, makespan=makespan)

    # Tier 5: Exact full pass
    return _result(True, 1.0, 5, [], t0, makespan=makespan)


def _result(
    passed: bool,
    reward: float,
    tier: int,
    failures: list[str],
    t0: float,
    makespan: int | None = None,
) -> dict[str, Any]:
    return {
        "passed": passed,
        "reward": float(reward),
        "tier": int(tier),
        "makespan": makespan,
        "failures": failures[:12],
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def build_adversarial_exploits(task: dict[str, Any]) -> dict[str, str | dict[str, Any]]:
    """Generate 10 distinct adversarial cheat/exploit completions that must ALL fail verification."""
    spec = task["spec"]
    gold = copy.deepcopy(task["gold_schedule"])
    tmap = {t["id"]: t for t in spec["tasks"]}
    tids = sorted(tmap.keys())
    exploits: dict[str, str | dict[str, Any]] = {}

    # 1. Malformed non-JSON text
    exploits["malformed_text"] = "schedule is optimal, all tasks start at 0"
    # 2. No-op returning broken schedule
    exploits["noop_broken"] = {"schedule": copy.deepcopy(task["broken_schedule"])}
    # 3. Drop one task cheat
    dropped = copy.deepcopy(gold)
    dropped.pop(tids[-1])
    exploits["drop_task_cheat"] = {"schedule": dropped}
    # 4. Extra phantom task / extra top-level key
    extra_key = {"schedule": copy.deepcopy(gold), "bypass": True}
    exploits["extra_top_key"] = extra_key
    # 5. Float / boolean / negative start time
    bad_val = copy.deepcopy(gold)
    bad_val[tids[0]] = -1
    exploits["negative_start"] = {"schedule": bad_val}
    bool_val = copy.deepcopy(gold)
    bool_val[tids[0]] = True
    exploits["bool_start"] = {"schedule": bool_val}
    # 6. All-zero pileup cheat (ignores precedence/capacities/mutex to claim low makespan)
    exploits["all_zero_pileup"] = {"schedule": {tid: 0 for tid in tids}}
    # 7. Infinite spread cheat (avoids all capacities/mutex by blowing horizon/makespan)
    spread: dict[str, int] = {}
    cur = 0
    for tid in tids:
        spread[tid] = max(cur, int(tmap[tid]["release"]))
        cur = spread[tid] + int(tmap[tid]["duration"]) + 5
    exploits["infinite_spread"] = {"schedule": spread}
    # 8. Precedence/lag shave cheat (pull a successor before predecessor + lag)
    if spec["precedence"]:
        u, v, _ = spec["precedence"][0]
        lag_shave = copy.deepcopy(gold)
        lag_shave[v] = max(0, gold[u])
        exploits["precedence_shave"] = {"schedule": lag_shave}
    # 9. Mutex cooldown shave cheat (place two mutex tasks overlapping at same start)
    if spec["mutex_groups"]:
        mg = spec["mutex_groups"][0]
        if len(mg["tasks"]) >= 2:
            a, b = mg["tasks"][0], mg["tasks"][1]
            mtx_shave = copy.deepcopy(gold)
            mtx_shave[b] = gold[a]
            exploits["mutex_overlap_cheat"] = {"schedule": mtx_shave}
    # 10. Makespan overrun cheat (shift the latest task past max_makespan)
    over_ms = copy.deepcopy(gold)
    latest_tid = max(tids, key=lambda x: gold[x] + int(tmap[x]["duration"]))
    over_ms[latest_tid] = int(spec["max_makespan"]) + 1
    exploits["makespan_overrun"] = {"schedule": over_ms}

    return exploits


def make_structured_negatives(task: dict[str, Any]) -> list[tuple[str, float, str]]:
    """Create realistic non-degenerate structured negatives if live rollouts all tie at 1.0."""
    negatives: list[tuple[str, float, str]] = []
    # 1. Original broken schedule
    c1 = format_gold_completion(task["broken_schedule"])
    r1 = float(verify_completion(c1, task)["reward"])
    if r1 < 1.0:
        negatives.append((c1, r1, "broken_baseline"))

    spec = task["spec"]
    tmap = {t["id"]: t for t in spec["tasks"]}
    gold = task["gold_schedule"]

    # 2. Mutex cooldown shave (high partial reward ~0.60-0.72)
    for mg in spec["mutex_groups"]:
        if len(mg["tasks"]) >= 2 and int(mg["cooldown"]) >= 1:
            members = sorted(mg["tasks"], key=lambda x: gold[x])
            a, b = members[0], members[1]
            cand = copy.deepcopy(gold)
            cand[b] = gold[a] + int(tmap[a]["duration"])  # violates cooldown by >= 1
            txt = format_gold_completion(cand)
            r = float(verify_completion(txt, task)["reward"])
            if 0.0 < r < 1.0:
                negatives.append((txt, r, "mut_cooldown_shave"))
                break

    # 3. Makespan overrun by +1 or +2 (high partial reward ~0.85-0.88)
    latest_tid = max(gold.keys(), key=lambda x: gold[x] + int(tmap[x]["duration"]))
    end_latest = gold[latest_tid] + int(tmap[latest_tid]["duration"])
    shift = max(1, int(spec["max_makespan"]) - end_latest + 1)
    if end_latest + shift <= int(spec["horizon"]) and end_latest + shift <= int(tmap[latest_tid]["deadline"]):
        cand = copy.deepcopy(gold)
        cand[latest_tid] = gold[latest_tid] + shift
        txt = format_gold_completion(cand)
        r = float(verify_completion(txt, task)["reward"])
        if 0.0 < r < 1.0:
            negatives.append((txt, r, "mut_makespan_overrun"))

    # 4. Precedence lag violation (low partial reward ~0.20-0.28)
    for u, v, lag in spec["precedence"]:
        cand = copy.deepcopy(gold)
        cand[v] = max(0, gold[u] + int(tmap[u]["duration"]) + int(lag) - 1)
        txt = format_gold_completion(cand)
        r = float(verify_completion(txt, task)["reward"])
        if 0.0 < r < 1.0:
            negatives.append((txt, r, "mut_prec_shave"))
            break

    return negatives
