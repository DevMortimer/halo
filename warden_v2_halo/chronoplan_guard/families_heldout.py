"""Five disjoint held-out families for ChronoPlan-Guard (150 tasks total, 30 per family)."""

from __future__ import annotations

import random
from typing import Any

from common import make_task_record, solve_chronoplan_exact
from verifier import verify_completion

HELDOUT_FAMILIES: list[str] = [
    "heldout_thermal_throttle_dip",
    "heldout_mutex_cooldown_cascade",
    "heldout_diamond_lag_bottleneck",
    "heldout_pinned_maintenance_window",
    "heldout_tight_makespan_repack",
]


def _build_one(family: str, rng: random.Random) -> tuple[str, dict[str, Any], dict[str, int], dict[str, int], int] | None:
    horizon = 17
    n_tasks = 5 if family == "heldout_thermal_throttle_dip" else 6
    prefix_map = {
        "heldout_thermal_throttle_dip": ("H", "HPC Rack Thermal Throttle Dip"),
        "heldout_mutex_cooldown_cascade": ("W", "Wafer Etcher Cooldown Cascade"),
        "heldout_diamond_lag_bottleneck": ("D", "Diamond Transfer-Lag Bottleneck"),
        "heldout_pinned_maintenance_window": ("S", "Substation Pinned Maintenance Window"),
        "heldout_tight_makespan_repack": ("G", "GPU Gang-Schedule Tight Repack"),
    }
    pfx, title = prefix_map[family]
    tids = [f"{pfx}{i + 1}" for i in range(n_tasks)]

    tasks: list[dict[str, Any]] = []
    for i, tid in enumerate(tids):
        dur = rng.randint(2, 3)
        cpu = rng.choice([2, 3])
        pwr = rng.choice([30, 50])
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

    if family == "heldout_thermal_throttle_dip":
        d0 = rng.randint(4, 7)
        for tk in range(d0, d0 + 3):
            cap_pwr[tk] = 70
        prec = [[tids[0], tids[2], 0], [tids[1], tids[3], 1], [tids[2], tids[4], 0]]
        mutex_groups = [{"name": "thermal_bus", "tasks": [tids[1], tids[4]], "cooldown": 1}]
    elif family == "heldout_mutex_cooldown_cascade":
        prec = [[tids[0], tids[3], 0], [tids[1], tids[4], 0], [tids[2], tids[5], 0]]
        mutex_groups = [{"name": "etcher_ring", "tasks": [tids[0], tids[1], tids[2]], "cooldown": 1}]
    elif family == "heldout_diamond_lag_bottleneck":
        prec = [
            [tids[0], tids[1], 0],
            [tids[0], tids[2], 1],
            [tids[1], tids[4], 0],
            [tids[2], tids[4], 0],
            [tids[3], tids[5], 0],
        ]
        mutex_groups = [{"name": "nvme_fabric", "tasks": [tids[1], tids[3]], "cooldown": 1}]
    elif family == "heldout_pinned_maintenance_window":
        b0 = rng.randint(4, 7)
        tasks[2]["blackouts"] = [[b0, b0 + 3]]
        tasks[0]["release"] = 0
        pinned[tids[0]] = 0
        for tk in range(b0, b0 + 3):
            cap_pwr[tk] = 80
        prec = [[tids[0], tids[2], 0], [tids[1], tids[3], 0], [tids[2], tids[4], 0], [tids[3], tids[5], 0]]
        mutex_groups = [{"name": "gantry_crane", "tasks": [tids[1], tids[4]], "cooldown": 1}]
    else:  # heldout_tight_makespan_repack
        prec = [[tids[0], tids[2], 0], [tids[1], tids[3], 1], [tids[2], tids[4], 0], [tids[3], tids[5], 0]]
        mutex_groups = [{"name": "gpu_fabric", "tasks": [tids[0], tids[3], tids[5]], "cooldown": 1}]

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

    slack = 1 if family == "heldout_tight_makespan_repack" else 2
    spec["max_makespan"] = min(horizon, opt_ms + slack)
    broken = {t["id"]: int(t["release"]) for t in tasks}
    for k, v in pinned.items():
        broken[k] = int(v)

    dummy = {"spec": spec, "gold_schedule": sol, "broken_schedule": broken}
    if not verify_completion({"schedule": sol}, dummy)["passed"]:
        return None
    if verify_completion({"schedule": broken}, dummy)["passed"]:
        return None
    return title, spec, broken, sol, opt_ms


def generate_heldout_tasks(per_family: int = 30, seed: int = 202612) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    seen_specs: set[str] = set()
    for fam in HELDOUT_FAMILIES:
        built = 0
        tries = 0
        while built < per_family and tries < per_family * 50:
            tries += 1
            res = _build_one(fam, rng)
            if res is None:
                continue
            title, spec, broken, sol, opt_ms = res
            rec = make_task_record(
                task_id=f"heldout_{fam}_{built:03d}",
                family=fam,
                split="eval_heldout",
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
        assert built == per_family, f"heldout family {fam} only built {built}/{per_family}"
    return out
