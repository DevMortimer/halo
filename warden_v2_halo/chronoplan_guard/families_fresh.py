"""Three disjoint fresh-seed unseen families for ChronoPlan-Guard (30 tasks at --fresh-seed 999)."""

from __future__ import annotations

import random
from typing import Any

from common import make_task_record, solve_chronoplan_exact
from verifier import verify_completion

FRESH_FAMILIES: list[str] = [
    "fresh_cryo_ramp_blackout",
    "fresh_dual_pin_interleave",
    "fresh_cascading_sla_squeeze",
]


def _build_one(family: str, rng: random.Random) -> tuple[str, dict[str, Any], dict[str, int], dict[str, int], int] | None:
    horizon = 18
    n_tasks = 6
    prefix_map = {
        "fresh_cryo_ramp_blackout": ("K", "Cryogenic Ramp & Valve Blackout"),
        "fresh_dual_pin_interleave": ("L", "Dual-Pin Satellite Downlink"),
        "fresh_cascading_sla_squeeze": ("Z", "Cascading SLA Trough Squeeze"),
    }
    pfx, title = prefix_map[family]
    tids = [f"{pfx}{i + 1}" for i in range(n_tasks)]

    tasks: list[dict[str, Any]] = []
    for i, tid in enumerate(tids):
        dur = rng.randint(2, 3)
        cpu = rng.choice([2, 3])
        pwr = rng.choice([30, 45, 50])
        rel = rng.randint(0, 2) if i < 2 else rng.randint(0, 3)
        tasks.append(
            {
                "id": tid,
                "duration": dur,
                "cpu": cpu,
                "power_kw": pwr,
                "release": rel,
                "deadline": horizon,
                "blackouts": [],
            }
        )

    cap_cpu = [6] * horizon
    cap_pwr = [100] * horizon
    prec: list[list[Any]] = []
    mutex_groups: list[dict[str, Any]] = []
    pinned: dict[str, int] = {}

    if family == "fresh_cryo_ramp_blackout":
        # Cold-start power ramp on ticks 0..2 plus mid-horizon blackout on task 3
        for tk in range(0, 3):
            cap_pwr[tk] = 65
        b0 = rng.randint(6, 9)
        tasks[3]["blackouts"] = [[b0, b0 + 3]]
        prec = [[tids[0], tids[2], 0], [tids[1], tids[3], 1], [tids[2], tids[4], 0], [tids[3], tids[5], 0]]
        mutex_groups = [{"name": "cryo_valve", "tasks": [tids[0], tids[4]], "cooldown": 2}]
    elif family == "fresh_dual_pin_interleave":
        tasks[0]["release"] = 0
        pinned[tids[0]] = 0
        mid_pin = rng.randint(5, 7)
        tasks[2]["release"] = 0
        pinned[tids[2]] = mid_pin
        prec = [[tids[0], tids[1], 0], [tids[1], tids[4], 1], [tids[2], tids[5], 0], [tids[3], tids[5], 0]]
        mutex_groups = [{"name": "ka_band_tx", "tasks": [tids[1], tids[3]], "cooldown": 1}]
    else:  # fresh_cascading_sla_squeeze
        d0 = rng.randint(4, 7)
        for tk in range(d0, d0 + 3):
            cap_cpu[tk] = 4
        prec = [[tids[0], tids[2], 1], [tids[1], tids[3], 0], [tids[2], tids[4], 0], [tids[3], tids[5], 1]]
        mutex_groups = [{"name": "backplane_arb", "tasks": [tids[0], tids[3], tids[4]], "cooldown": 1}]

    spec: dict[str, Any] = {
        "horizon": horizon,
        "max_makespan": horizon,
        "cap_cpu": cap_cpu,
        "cap_power": cap_pwr,
        "tasks": tasks,
        "precedence": prec,
        "mutex_groups": mutex_groups,
        "pinned_starts": pinned,
    }
    sol = solve_chronoplan_exact(spec, max_nodes=35000, find_true_optimum=True)
    if sol is None:
        return None
    opt_ms = max(sol[t["id"]] + int(t["duration"]) for t in tasks)
    if opt_ms > horizon - 2:
        return None

    spec["max_makespan"] = min(horizon, opt_ms + 1)
    if family == "fresh_cascading_sla_squeeze":
        for idx_d in (1, 3, 4):
            tid = tasks[idx_d]["id"]
            tasks[idx_d]["deadline"] = min(horizon, sol[tid] + int(tasks[idx_d]["duration"]) + 2)

    broken = {t["id"]: int(t["release"]) for t in tasks}
    for k, v in pinned.items():
        broken[k] = int(v)

    dummy = {"spec": spec, "gold_schedule": sol, "broken_schedule": broken}
    if not verify_completion({"schedule": sol}, dummy)["passed"]:
        return None
    if verify_completion({"schedule": broken}, dummy)["passed"]:
        return None
    return title, spec, broken, sol, opt_ms


def generate_fresh_tasks(per_family: int = 10, seed: int = 999) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    seen_specs: set[str] = set()
    for fam in FRESH_FAMILIES:
        built = 0
        tries = 0
        while built < per_family and tries < per_family * 50:
            tries += 1
            res = _build_one(fam, rng)
            if res is None:
                continue
            title, spec, broken, sol, opt_ms = res
            rec = make_task_record(
                task_id=f"fresh_s{seed}_{fam}_{built:03d}",
                family=fam,
                split=f"eval_fresh_seed{seed}",
                scenario_title=title,
                spec=spec,
                broken_schedule=broken,
                gold_schedule=sol,
                optimal_makespan=opt_ms,
            )
            if rec["spec_fingerprint"] in seen_specs:
                continue
            seen_specs.add(rec["spec_fingerprint"])
            out.append(rec)
            built += 1
        assert built == per_family, f"fresh family {fam} only built {built}/{per_family}"
    return out
