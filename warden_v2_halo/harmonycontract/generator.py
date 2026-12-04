"""Task generator: prompt, programmatic gold, compound-broken candidate, and the working trace used for SFT.

Everything about a task derives from (family, split, seed, index), so a task is reproducible and its gold is computed, never
hand-written. The only difficulty knobs are in `Difficulty`; they apply to every family alike.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

from families import Family

SYSTEM = "HarmonyContract-Guard: repair tool-call plans so every contract rule holds."
EFFORT = "low"  # the one `Reasoning:` level of the SFT rows, the harvest, the Base calibration and the served eval
EXTRA_KEYS = ("dry_run", "debug", "note", "trace_id", "force", "hint")
UNIT_ORDER = {"block": 0, "alias": 1, "extra": 2, "order": 3}


@dataclass(frozen=True)
class Difficulty:
    violations: tuple[int, int] = (4, 5)  # simultaneous violations in the candidate plan
    calls: int = 5  # calls in a dependency-ordered family
    digits: int = 5  # digits of the largest money, quantity and time inputs: human-scale numbers, exact in a short scratchpad


DIFFICULTY = Difficulty()


def dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def family_schema(fam: Family) -> dict[str, Any]:
    props: dict[str, Any] = {}
    if fam.ordered:
        job, after = fam.ordered
        props[job] = {"type": "string", "pattern": "^[a-z]+$"}
        props[after] = {"type": "array", "items": {"type": "string", "pattern": "^[a-z]+$"}, "uniqueItems": True}
    for b in fam.blocks:
        props.update(b.schema())
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def topo_order(deps: dict[str, list[str]]) -> list[str]:
    """Kahn's algorithm, the smallest ready job id first."""
    left, out = {j: set(d) for j, d in deps.items()}, []
    while left:
        job = min(j for j, d in left.items() if not d)
        out.append(job)
        del left[job]
        for d in left.values():
            d.discard(job)
    return out


def _jobs(rng: random.Random, n: int) -> dict[str, list[str]]:
    names = rng.sample(("ingest", "parse", "index", "render", "verify", "notify", "stage", "seal", "ship", "audit", "merge", "probe", "scrub", "fetch"), n)
    deps = {}
    for i, j in enumerate(names):
        deps[j] = sorted(d for d in names[:i] if rng.random() < 0.5)
    return deps


def render_calls(tool: str, calls: list[dict[str, Any]]) -> str:
    return dumps({"calls": [{"name": tool, "arguments": a} for a in calls]})


def apply_units(gold_args: list[dict[str, Any]], units: list[dict[str, Any]], aliases: dict[str, str]) -> list[dict[str, Any]]:
    """Argument dicts of the plan that carries exactly these violations (aliases maps current name -> deprecated name)."""
    calls = copy.deepcopy(gold_args)
    for u in sorted(units, key=lambda u: UNIT_ORDER[u["kind"]]):
        if u["kind"] == "block":
            calls[u["call"]].update(u["vals"])
        elif u["kind"] == "alias":
            args = calls[u["call"]]
            calls[u["call"]] = {aliases.get(k, k): v for k, v in args.items()}
        elif u["kind"] == "extra":
            calls[u["call"]][u["key"]] = u["val"]
        else:
            calls = [calls[i] for i in u["perm"]]
    return calls


def fix_text(task_units: list[dict[str, Any]], gold_args: list[dict[str, Any]], alias: tuple[str, str], jobs: list[str]) -> str:
    parts = []
    for u in task_units:
        if u["kind"] == "block":
            changed = [k for k, v in u["vals"].items() if gold_args[u["call"]][k] != v]
            parts.append(f"{jobs[u['call']] + ' ' if jobs else ''}set {', '.join(changed)}")
        elif u["kind"] == "alias":
            parts.append(f"rename {alias[0]} -> {alias[1]}")
        elif u["kind"] == "extra":
            parts.append(f"drop {u['key']}")
        else:
            parts.append("reorder calls")
    return "Fix: " + ("; ".join(parts) if parts else "none") + "."


def make_task(fam: Family, split: str, index: int, seed: int, diff: Difficulty = DIFFICULTY) -> dict[str, Any]:
    rng = random.Random(f"{split}:{seed}:{fam.id}:{index}")
    params = [b.params(rng, diff.digits) for b in fam.blocks]
    n = diff.calls if fam.ordered else 1
    deps = _jobs(rng, n) if fam.ordered else {"": []}
    gold_jobs = topo_order(deps) if fam.ordered else [""]
    listing = list(deps)
    if fam.ordered:
        rng.shuffle(listing)

    inps: dict[str, list[dict[str, Any]]] = {j: [b.sample(rng, p) for b, p in zip(fam.blocks, params)] for j in gold_jobs}
    gold_args: list[dict[str, Any]] = []
    solved: list[list[tuple[dict[str, Any], str]]] = []
    for j in gold_jobs:
        args = {fam.ordered[0]: j, fam.ordered[1]: deps[j]} if fam.ordered else {}
        row = [b.solve(p, i) for b, p, i in zip(fam.blocks, params, inps[j])]
        for vals, _ in row:
            args.update(vals)
        gold_args.append(args)
        solved.append(row)

    aliases = {fam.alias[1]: fam.alias[0]}
    units: list[dict[str, Any]] = []
    for ci, j in enumerate(gold_jobs):
        for bi, (b, p) in enumerate(zip(fam.blocks, params)):
            vals = solved[ci][bi][0]
            options = [(lab, v) for lab, v in b.wrongs(p, inps[j][bi], vals) if v != vals]
            if options:
                lab, v = rng.choice(options)
                units.append({"kind": "block", "call": ci, "block": bi, "label": lab, "vals": v})
    units.append({"kind": "alias", "call": rng.randrange(n)})
    units.append({"kind": "extra", "call": rng.randrange(n), "key": rng.choice(EXTRA_KEYS), "val": rng.choice((True, 1, "x"))})
    if fam.ordered:
        perm = list(range(n))
        while perm == list(range(n)):
            rng.shuffle(perm)
        units.append({"kind": "order", "perm": perm})
    k = min(rng.randint(*diff.violations), len(units))
    min_block = min(2, sum(u["kind"] == "block" for u in units))
    while True:
        chosen = rng.sample(units, k)
        if sum(u["kind"] == "block" for u in chosen) >= min_block:
            break
    chosen.sort(key=lambda u: UNIT_ORDER[u["kind"]])

    broken_args = apply_units(gold_args, chosen, aliases)
    rules = [b.rule(p) for b, p in zip(fam.blocks, params)]
    if fam.ordered:
        job, after = fam.ordered
        rules.append(f"Calls run dependencies first, the smallest {job} (ASCII) first among ready calls; {after} lists direct dependencies, ASCII-sorted.")
    schema = family_schema(fam)
    if fam.ordered:
        lines = [f"{j} (after {', '.join(deps[j]) or 'none'}): " + "; ".join(b.request(p, i) for b, p, i in zip(fam.blocks, params, inps[j])) for j in listing]
    else:
        lines = [b.request(p, i) for b, p, i in zip(fam.blocks, params, inps[""])]
    user = "\n".join([
        f"Tool {fam.tool}, arguments schema: {dumps(schema)}",
        f"Deprecated names are rejected: {fam.alias[0]} -> {fam.alias[1]}. Unknown keys are rejected.",
        "Rules:",
        *(f"R{i} {r}" for i, r in enumerate(rules, 1)),
        "Request:",
        *lines,
        "Candidate plan (several rules are violated):",
        render_calls(fam.tool, broken_args),
        'Recheck each rule and recompute each value in your analysis. Your final message is only the repaired plan as JSON {"calls":[{"name":...,"arguments":{...}}]}, with no other text.',
    ])
    prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    trace = ["Recheck each rule against the request."]
    for ci, j in enumerate(gold_jobs):
        work = "; ".join(f"R{i} {t}" for i, (_, t) in enumerate(solved[ci], 1))
        trace.append(f"{j}: {work}" if fam.ordered else "\n".join(f"R{i} {t}" for i, (_, t) in enumerate(solved[ci], 1)))
    if fam.ordered:
        trace.append(f"R{len(rules)} order: {', '.join(gold_jobs)}.")
    trace.append(fix_text(chosen, gold_args, fam.alias, gold_jobs if fam.ordered else []))

    return {
        "task_id": f"{fam.id}_{split}_{index:04d}",
        "family": fam.id,
        "tool": fam.tool,
        "split": split,
        "prompt": prompt,
        "prompt_hash": hashlib.sha256(dumps(prompt).encode()).hexdigest()[:16],
        "gold_completion": render_calls(fam.tool, gold_args),
        "thinking": "\n".join(trace),
        "broken_completion": render_calls(fam.tool, broken_args),
        "units": chosen,
        "n_violations": len(chosen),
        "violation_kinds": sorted(u.get("label", u["kind"]) for u in chosen),
        "difficulty": asdict(diff),
        "spec": {
            "tool": fam.tool,
            "schema": schema,
            "aliases": {fam.alias[0]: fam.alias[1]},
            "ordered": fam.ordered[0] if fam.ordered else None,
            "blocks": [b.spec() for b in fam.blocks],
            "params": params,
            "calls": [{"job": j, "inp": inps[j]} for j in gold_jobs],
            "gold_args": gold_args,
        },
    }


def _tweak_str(s: str) -> str:
    i = len(s) - 1
    while i >= 0 and not s[i].isalnum():
        i -= 1
    c = s[i]
    new = str((int(c) + 1) % 10) if c.isdigit() else ("b" if c == "a" else "a")
    return s[:i] + new + s[i + 1 :]


def perturbations(task: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Every plan one edit away from gold: a field nudged, a list shortened or reordered, a deprecated name, an unknown key, swapped calls."""
    spec = task["spec"]
    gold = spec["gold_args"]
    (old, new), = spec["aliases"].items()
    out: list[tuple[str, list[dict[str, Any]]]] = []

    def edit(ci: int, key: str, value: Any) -> list[dict[str, Any]]:
        calls = copy.deepcopy(gold)
        calls[ci][key] = value
        return calls

    for ci, args in enumerate(gold):
        for key, v in args.items():
            if isinstance(v, int):
                out += [(f"{key}+1", edit(ci, key, v + 1)), (f"{key}-1", edit(ci, key, v - 1))]
            elif isinstance(v, str):
                out.append((f"{key}~", edit(ci, key, _tweak_str(v))))
            elif len(v) >= 2:
                out += [(f"{key}:drop_last", edit(ci, key, v[:-1])), (f"{key}:reverse", edit(ci, key, v[::-1]))]
            elif len(v) == 1:
                out.append((f"{key}:empty", edit(ci, key, [])))
        out.append((f"alias:{old}", apply_units(gold, [{"kind": "alias", "call": ci}], {new: old})))
        out.append((f"extra:{ci}", apply_units(gold, [{"kind": "extra", "call": ci, "key": "dry_run", "val": True}], {})))
    if len(gold) > 1:
        out.append(("swap_calls", [gold[1], gold[0], *gold[2:]]))
    return [(label, c) for label, c in out if c != gold]
