"""Seven disjoint training families for ChronoPlan-Guard (SFT=600, GRPO=250)."""

from __future__ import annotations

import random
from typing import Any

from common import make_task_record, solve_chronoplan_exact
from verifier import verify_completion

TRAIN_FAMILIES: list[str] = [
    "train_cpu_bottleneck_chain",
    "train_dual_power_peaks",
    "train_fanout_fanin_lag",
    "train_staggered_release_sla",
    "train_blackout_bypass_dag",
    "train_pinned_anchor_repack",
    "train_two_mutex_pipeline",
]


def _make_broken(spec: dict[str, Any], rng: random.Random) -> dict[str, int]:
    """Build a realistic naive broken schedule (earliest release ignoring caps/mutex/lags/blackouts)."""
    broken = {t["id"]: int(t["release"]) for t in spec["tasks"]}
    # Naive half-baked precedence shift that still violates lags, blackouts, capacities, or mutex
    tmap = {t["id"]: t for t in spec["tasks"]}
    if rng.random() < 0.5:
        for u, v, _ in spec["precedence"]:
            broken[v] = max(broken[v], broken[u] + max(1, int(tmap[u]["duration"]) - 1))
    for k, v in spec.get("pinned_starts", {}).items():
        broken[k] = int(v)
    return broken


def _build_one(family: str, rng: random.Random) -> tuple[str, dict[str, Any], dict[str, int], dict[str, int], int] | None:
    horizon = 18
    n_tasks = 5 if family in ("train_cpu_bottleneck_chain", "train_dual_power_peaks") else 6
    prefix_map = {
        "train_cpu_bottleneck_chain": ("C", "Cluster CPU Valley Chain"),
        "train_dual_power_peaks": ("P", "Dual-Stage Rack Power Shaper"),
        "train_fanout_fanin_lag": ("F", "Fork-Join Dataflow Transfer Lag"),
        "train_staggered_release_sla": ("Q", "Staggered Queue SLA Repack"),
        "train_blackout_bypass_dag": ("B", "Maintenance Blackout Bypass"),
        "train_pinned_anchor_repack": ("A", "Pinned Anchor Cluster Pack"),
        "train_two_mutex_pipeline": ("M", "Dual-Tool Fab Mutex Pipeline"),
    }
    pfx, title = prefix_map[family]
    tids = [f"{pfx}{i + 1}" for i in range(n_tasks)]

    tasks: list[dict[str, Any]] = []
    for i, tid in enumerate(tids):
        dur = rng.randint(2, 3)
        cpu = rng.choice([2, 3])
        pwr = rng.choice([30, 45, 50])
        rel = rng.randint(0, 2) if i < 2 else rng.randint(0, 4)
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
    cap_pwr = [105] * horizon
    prec: list[list[Any]] = []
    mutex_groups: list[dict[str, Any]] = []
    pinned: dict[str, int] = {}

    if family == "train_cpu_bottleneck_chain":
        d0 = rng.randint(4, 8)
        for tk in range(d0, d0 + 3):
            cap_cpu[tk] = 3
        prec = [[tids[0], tids[2], 0], [tids[1], tids[3], 1], [tids[2], tids[4], 0]]
        mutex_groups = [{"name": "cpu_bus_lock", "tasks": [tids[1], tids[4]], "cooldown": 1}]
    elif family == "train_dual_power_peaks":
        d0 = rng.randint(3, 5)
        d1 = d0 + rng.randint(5, 6)
        for tk in range(d0, d0 + 2):
            cap_pwr[tk] = 60
        for tk in range(d1, min(horizon, d1 + 2)):
            cap_pwr[tk] = 60
        prec = [[tids[0], tids[2], 0], [tids[2], tids[4], 1], [tids[1], tids[3], 0]]
        mutex_groups = [{"name": "pdu_rail", "tasks": [tids[0], tids[3], tids[4]], "cooldown": 1}]
    elif family == "train_fanout_fanin_lag":
        prec = [
            [tids[0], tids[1], 0],
            [tids[0], tids[2], 1],
            [tids[0], tids[3], 0],
            [tids[1], tids[4], 1],
            [tids[2], tids[5], 0],
            [tids[3], tids[5], 0],
        ]
        mutex_groups = [{"name": "dma_channel", "tasks": [tids[1], tids[3]], "cooldown": 1}]
        cap_cpu = [7] * horizon
    elif family == "train_staggered_release_sla":
        for i, t in enumerate(tasks):
            t["release"] = rng.randint(i // 2, i // 2 + 2)
        d0 = rng.randint(5, 9)
        for tk in range(d0, d0 + 3):
            cap_cpu[tk] = 4
        prec = [[tids[0], tids[3], 0], [tids[1], tids[4], 0], [tids[2], tids[5], 1]]
        mutex_groups = [{"name": "ingress_port", "tasks": [tids[0], tids[2], tids[4]], "cooldown": 1}]
    elif family == "train_blackout_bypass_dag":
        b0 = rng.randint(4, 8)
        tasks[2]["blackouts"] = [[b0, b0 + 3]]
        tasks[4]["blackouts"] = [[b0 + 1, b0 + 3]]
        prec = [[tids[0], tids[2], 0], [tids[1], tids[3], 1], [tids[2], tids[4], 0], [tids[3], tids[5], 0]]
        mutex_groups = [{"name": "bay_door", "tasks": [tids[1], tids[5]], "cooldown": 1}]
    elif family == "train_pinned_anchor_repack":
        tasks[0]["release"] = 0
        pinned[tids[0]] = 0
        d0 = rng.randint(5, 9)
        for tk in range(d0, d0 + 3):
            cap_pwr[tk] = 65
        prec = [[tids[0], tids[2], 1], [tids[1], tids[3], 0], [tids[2], tids[4], 0], [tids[3], tids[5], 0]]
        mutex_groups = [{"name": "anchor_rig", "tasks": [tids[1], tids[4], tids[5]], "cooldown": 1}]
    else:  # train_two_mutex_pipeline
        prec = [[tids[0], tids[3], 0], [tids[1], tids[4], 1], [tids[2], tids[5], 0]]
        mutex_groups = [
            {"name": "chamber_alpha", "tasks": [tids[0], tids[1]], "cooldown": 1},
            {"name": "chamber_beta", "tasks": [tids[3], tids[5]], "cooldown": 1},
        ]
        cap_cpu = [7] * horizon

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

    slack = 1 if rng.random() < 0.7 else 2
    spec["max_makespan"] = min(horizon, opt_ms + slack)
    if family == "train_staggered_release_sla":
        for idx_d in (2, 4):
            tid = tasks[idx_d]["id"]
            tasks[idx_d]["deadline"] = min(horizon, sol[tid] + int(tasks[idx_d]["duration"]) + 2)

    broken = _make_broken(spec, rng)
    dummy = {"spec": spec, "gold_schedule": sol, "broken_schedule": broken}
    if not verify_completion({"schedule": sol}, dummy)["passed"]:
        return None
    if verify_completion({"schedule": broken}, dummy)["passed"]:
        return None
    return title, spec, broken, sol, opt_ms


def generate_train_tasks(
    total: int = 600,
    seed: int = 1001,
    split: str = "train_sft",
    idx_offset: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    seen_specs: set[str] = set()
    n_fams = len(TRAIN_FAMILIES)
    idx = 0
    attempts = 0
    max_attempts = total * 40
    while len(out) < total and attempts < max_attempts:
        attempts += 1
        fam = TRAIN_FAMILIES[idx % n_fams]
        built = _build_one(fam, rng)
        if built is None:
            continue
        title, spec, broken, sol, opt_ms = built
        rec = make_task_record(
            task_id=f"{split}_{idx_offset + len(out):04d}_{fam}",
            family=fam,
            split=split,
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
        idx += 1
    assert len(out) == total, f"generated {len(out)} < {total} for {split}"
    return out
