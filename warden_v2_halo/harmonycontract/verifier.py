"""Three-stage deterministic verifier: schema, policy boundary, exact canonical equality with the programmatic gold.

No exec, no model judge. `verify_completion(text, task)` reads only the assistant's final content.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from rules import block_from_spec


def extract_json(text: str) -> Any:
    """The reply must be one JSON value, optionally inside a single json code fence."""
    s = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?```", s, re.S)
    return json.loads(m.group(1) if m else s)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_value(name: str, v: Any, sch: dict[str, Any]) -> list[str]:
    t = sch["type"]
    if t == "integer":
        if not _is_int(v):
            return [f"schema:type:{name}"]
        return [f"schema:range:{name}"] if v < sch.get("minimum", v) else []
    if t == "string":
        if not isinstance(v, str):
            return [f"schema:type:{name}"]
        if "enum" in sch and v not in sch["enum"]:
            return [f"schema:enum:{name}"]
        return [f"schema:pattern:{name}"] if "pattern" in sch and not re.search(sch["pattern"], v) else []
    if not isinstance(v, list):
        return [f"schema:type:{name}"]
    errs = [e for item in v for e in _check_value(name, item, sch["items"])]
    if len(v) < sch.get("minItems", 0):
        errs.append(f"schema:range:{name}")
    if sch.get("uniqueItems") and len(set(map(json.dumps, v))) != len(v):
        errs.append(f"schema:unique:{name}")
    return list(dict.fromkeys(errs))


def stage1(obj: Any, spec: dict[str, Any]) -> list[str]:
    if not isinstance(obj, dict) or set(obj) != {"calls"} or not isinstance(obj["calls"], list) or not obj["calls"]:
        return ["schema:envelope"]
    sch = spec["schema"]
    errs: list[str] = []
    for call in obj["calls"]:
        if not isinstance(call, dict) or set(call) != {"name", "arguments"} or not isinstance(call["arguments"], dict):
            errs.append("schema:call_shape")
            continue
        if call["name"] != spec["tool"]:
            errs.append("schema:tool_name")
        args = call["arguments"]
        for k in args:
            if k not in sch["properties"]:
                errs.append(f"schema:{'deprecated' if k in spec['aliases'] else 'unknown'}_key:{k}")
        for k in sch["required"]:
            if k not in args:
                errs.append(f"schema:missing:{k}")
            else:
                errs += _check_value(k, args[k], sch["properties"][k])
    return list(dict.fromkeys(errs))


def stage2(obj: dict[str, Any], spec: dict[str, Any]) -> list[str]:
    """Boundary invariants on every call whose inputs are known: tenant, path root, scope escalation, caps, conservation."""
    by_job = {c["job"]: c for c in spec["calls"]}
    errs: list[str] = []
    for i, call in enumerate(obj["calls"]):
        args = call["arguments"]
        known = by_job.get(args.get(spec["ordered"])) if spec["ordered"] else spec["calls"][0]
        if known is None:
            errs.append("policy:unknown_job")
            continue
        for bspec, p, inp in zip(spec["blocks"], spec["params"], known["inp"]):
            b = block_from_spec(bspec)
            errs += b.policy(p, inp, {n: args[n] for n in b.names})
    return list(dict.fromkeys(errs))


def stage3(obj: dict[str, Any], spec: dict[str, Any]) -> tuple[list[str], float]:
    got = [c["arguments"] for c in obj["calls"]]
    gold = spec["gold_args"]
    if len(got) != len(gold):
        return ["value:call_count"], 0.0
    errs, hit, total = [], 0, 0
    for g, a in zip(gold, got):
        for k, v in g.items():
            total += 1
            if json.dumps(a[k]) == json.dumps(v):
                hit += 1
            else:
                errs.append(f"value:{k}")
    if not errs and [json.dumps(a, sort_keys=True) for a in got] != [json.dumps(g, sort_keys=True) for g in gold]:
        errs.append("value:order")
    return list(dict.fromkeys(errs)), hit / total


def verify_completion(text: str, task: dict[str, Any]) -> dict[str, Any]:
    """tier 1 schema, 2 policy, 3 equality; reward 0.0 below tier 2, then partial credit for matching fields, 1.0 only on a pass."""
    t0 = time.perf_counter()
    spec = task["spec"]

    def out(tier: int, reward: float, failures: list[str]) -> dict[str, Any]:
        return {"passed": tier == 3 and not failures, "tier": tier, "reward": round(reward, 4), "failures": failures, "elapsed_ms": (time.perf_counter() - t0) * 1000}

    try:
        obj = extract_json(text)
    except (json.JSONDecodeError, ValueError):
        return out(1, 0.0, ["schema:json"])
    errs = stage1(obj, spec)
    if errs:
        return out(1, 0.0, errs)
    policy = stage2(obj, spec)
    value_errs, frac = stage3(obj, spec)
    if not policy and not value_errs:
        return out(3, 1.0, [])
    return out(2 if policy else 3, max(0.05, 0.25 + 0.6 * frac - 0.05 * min(len(policy), 3)), [*policy, *value_errs])
