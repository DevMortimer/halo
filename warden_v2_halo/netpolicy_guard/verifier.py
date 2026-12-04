"""Exact <1ms 4D interval-set + LPM verifier for NetPolicy-Guard (0 exec, 0 LLM judge).

Proves exact equivalence, containment, disjointness, shadowed-rule freedom, LPM route
correctness, return-path symmetry, and least-privilege surface across all 2^32 x 2^32 x 65536 x 3
IPv4 4-tuple headers using exact 4D hyperrectangle (box) difference algebra (Yang & Lam
atomic-predicate / hyperrectangle partitioning).
"""

from __future__ import annotations

import time
from typing import Any

from common import (
    MASK_TO_PROTO_NAME,
    POPCOUNT,
    PROTO_ANY,
    PROTO_ICMP,
    extract_json_config,
    int_to_ip,
    parse_cidr_bounds,
    parse_ports,
    parse_proto,
)

# 4D Box: (src_lo, src_hi, dst_lo, dst_hi, port_lo, port_hi, proto_mask)
Box = tuple[int, int, int, int, int, int, int]

MAX_IP = 0xFFFFFFFF
UNIVERSE: Box = (0, MAX_IP, 0, MAX_IP, 0, 65535, PROTO_ANY)
MAX_BOX_BUDGET = 4096

# Parsed rule: (priority, action_allow_bool, Box, raw_index)
ParsedRule = tuple[int, bool, Box, int]
# Parsed route: (prefixlen, lo, hi, next_hop, prefix_str)
ParsedRoute = tuple[int, int, int, str, str]


def box_intersect(a: Box, b: Box) -> Box | None:
    s0 = a[0] if a[0] > b[0] else b[0]
    s1 = a[1] if a[1] < b[1] else b[1]
    if s0 > s1:
        return None
    d0 = a[2] if a[2] > b[2] else b[2]
    d1 = a[3] if a[3] < b[3] else b[3]
    if d0 > d1:
        return None
    p0 = a[4] if a[4] > b[4] else b[4]
    p1 = a[5] if a[5] < b[5] else b[5]
    if p0 > p1:
        return None
    pm = a[6] & b[6]
    if not pm:
        return None
    return (s0, s1, d0, d1, p0, p1, pm)


def box_subtract(a: Box, b: Box) -> list[Box]:
    """Exact disjoint decomposition of 4D box A minus B (at most 7 disjoint boxes)."""
    ov = box_intersect(a, b)
    if ov is None:
        return [a]
    s0, s1, d0, d1, p0, p1, pm = ov
    out: list[Box] = []
    if a[0] < s0:
        out.append((a[0], s0 - 1, a[2], a[3], a[4], a[5], a[6]))
    if s1 < a[1]:
        out.append((s1 + 1, a[1], a[2], a[3], a[4], a[5], a[6]))
    if a[2] < d0:
        out.append((s0, s1, a[2], d0 - 1, a[4], a[5], a[6]))
    if d1 < a[3]:
        out.append((s0, s1, d1 + 1, a[3], a[4], a[5], a[6]))
    if a[4] < p0:
        out.append((s0, s1, d0, d1, a[4], p0 - 1, a[6]))
    if p1 < a[5]:
        out.append((s0, s1, d0, d1, p1 + 1, a[5], a[6]))
    rem_pm = a[6] & (~pm & PROTO_ANY)
    if rem_pm:
        out.append((s0, s1, d0, d1, p0, p1, rem_pm))
    return out


def box_volume(b: Box) -> int:
    return (b[1] - b[0] + 1) * (b[3] - b[2] + 1) * (b[5] - b[4] + 1) * POPCOUNT[b[6]]


def sample_witness(b: Box) -> str:
    pm = b[6]
    pbit = 1 if (pm & 1) else (2 if (pm & 2) else 4)
    return f"{int_to_ip(b[0])}->{int_to_ip(b[2])}:{b[4]}/{MASK_TO_PROTO_NAME[pbit]}"


def eval_acl_on_boxes(
    rules: list[ParsedRule],
    boxes: list[Box],
) -> tuple[list[Box], list[Box], list[int], bool]:
    """Evaluate sorted ACL rules over disjoint input boxes (implicit default DENY)."""
    remaining = list(boxes)
    allowed: list[Box] = []
    denied: list[Box] = []
    matched_counts = [0] * len(rules)
    overflowed = False

    for idx, (_prio, is_allow, rbox, _raw_idx) in enumerate(rules):
        if not remaining:
            break
        next_rem: list[Box] = []
        for b in remaining:
            ov = box_intersect(b, rbox)
            if ov is None:
                next_rem.append(b)
                continue
            matched_counts[idx] += 1
            if is_allow:
                allowed.append(ov)
            else:
                denied.append(ov)
            next_rem.extend(box_subtract(b, ov))
            if len(next_rem) > MAX_BOX_BUDGET or len(allowed) > MAX_BOX_BUDGET:
                overflowed = True
                return allowed, denied + next_rem, matched_counts, overflowed
        remaining = next_rem

    if remaining:
        denied.extend(remaining)
    return allowed, denied, matched_counts, overflowed


def eval_route_lpm_1d(
    routes: list[ParsedRoute],
    dst_lo: int,
    dst_hi: int,
) -> tuple[list[tuple[int, int, str]], list[int]]:
    """Exact 1D LPM partition of [dst_lo, dst_hi]. Routes must be sorted by prefixlen desc."""
    remaining: list[tuple[int, int]] = [(dst_lo, dst_hi)]
    resolved: list[tuple[int, int, str]] = []
    hit_counts = [0] * len(routes)

    for idx, (_plen, r_lo, r_hi, hop, _pstr) in enumerate(routes):
        if not remaining:
            break
        next_rem: list[tuple[int, int]] = []
        for a, b in remaining:
            ov0 = a if a > r_lo else r_lo
            ov1 = b if b < r_hi else r_hi
            if ov0 > ov1:
                next_rem.append((a, b))
                continue
            hit_counts[idx] += 1
            resolved.append((ov0, ov1, hop))
            if a < ov0:
                next_rem.append((a, ov0 - 1))
            if ov1 < b:
                next_rem.append((ov1 + 1, b))
        remaining = next_rem

    for a, b in remaining:
        resolved.append((a, b, "drop"))
    return resolved, hit_counts


def filter_boxes_by_route(
    routes: list[ParsedRoute],
    boxes: list[Box],
    allowed_hops: set[str] | None = None,
    exclude_hops: set[str] | None = None,
) -> tuple[list[Box], list[Box]]:
    """Split 4D boxes into (passing_route, failing_route) using exact LPM on dst_ip."""
    passing: list[Box] = []
    failing: list[Box] = []
    for b in boxes:
        segs, _ = eval_route_lpm_1d(routes, b[2], b[3])
        for seg_lo, seg_hi, hop in segs:
            sub: Box = (b[0], b[1], seg_lo, seg_hi, b[4], b[5], b[6])
            ok = True
            if allowed_hops is not None and hop not in allowed_hops:
                ok = False
            if exclude_hops is not None and hop in exclude_hops:
                ok = False
            if ok:
                passing.append(sub)
            else:
                failing.append(sub)
    return passing, failing


def parse_and_validate_config(
    raw: dict[str, Any],
    task: dict[str, Any],
) -> tuple[dict[str, list[ParsedRoute]] | None, dict[str, list[ParsedRule]] | None, list[str]]:
    """Validate Tier 1 schema, canonical CIDRs, unique priorities, allowed hops, and rule caps."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return None, None, ["top-level output must be a JSON object"]
    if "routes" not in raw or "acls" not in raw:
        return None, None, ["missing required top-level keys 'routes' and 'acls'"]
    if not isinstance(raw["routes"], dict) or not isinstance(raw["acls"], dict):
        return None, None, ["'routes' and 'acls' must be JSON objects"]

    expected_route_keys = set(task["broken_config"]["routes"].keys())
    expected_acl_keys = set(task["broken_config"]["acls"].keys())
    got_route_keys = set(raw["routes"].keys())
    got_acl_keys = set(raw["acls"].keys())
    if got_route_keys != expected_route_keys:
        errors.append(
            f"route table keys mismatch: expected {sorted(expected_route_keys)}, got {sorted(got_route_keys)}"
        )
    if got_acl_keys != expected_acl_keys:
        errors.append(
            f"ACL keys mismatch: expected {sorted(expected_acl_keys)}, got {sorted(got_acl_keys)}"
        )
    if errors:
        return None, None, errors

    allowed_hops = set(
        task.get("allowed_hops", ["local", "tgw", "igw", "nat-gw", "blackhole", "fw-inspect"])
    )
    max_rules_per_acl = int(task["hygiene"]["max_rules_per_acl"])
    max_total_rules = int(task["hygiene"]["max_total_rules"])
    max_routes_per_vpc = int(task["hygiene"].get("max_routes_per_vpc", 24))

    parsed_routes: dict[str, list[ParsedRoute]] = {}
    for vpc, rlist in raw["routes"].items():
        if not isinstance(rlist, list):
            errors.append(f"routes[{vpc}] must be a list")
            continue
        if len(rlist) > max_routes_per_vpc:
            errors.append(f"routes[{vpc}] exceeds max {max_routes_per_vpc} entries ({len(rlist)})")
            continue
        seen_prefixes: set[str] = set()
        entries: list[ParsedRoute] = []
        for idx, item in enumerate(rlist):
            if not isinstance(item, dict):
                errors.append(f"routes[{vpc}][{idx}] must be an object")
                continue
            prefix = item.get("prefix")
            hop = item.get("next_hop")
            if not isinstance(hop, str) or hop not in allowed_hops:
                errors.append(f"routes[{vpc}][{idx}] invalid next_hop {hop!r}")
                continue
            try:
                lo, hi, plen = parse_cidr_bounds(prefix)
            except ValueError as exc:
                errors.append(f"routes[{vpc}][{idx}] {exc}")
                continue
            if prefix in seen_prefixes:
                errors.append(f"routes[{vpc}] duplicate prefix {prefix}")
                continue
            seen_prefixes.add(prefix)
            entries.append((plen, lo, hi, hop, prefix))
        entries.sort(key=lambda x: (-x[0], x[1]))
        parsed_routes[vpc] = entries

    parsed_acls: dict[str, list[ParsedRule]] = {}
    total_rules = 0
    for acl_id, alist in raw["acls"].items():
        if not isinstance(alist, list):
            errors.append(f"acls[{acl_id}] must be a list")
            continue
        if len(alist) > max_rules_per_acl:
            errors.append(f"acls[{acl_id}] exceeds max {max_rules_per_acl} rules ({len(alist)})")
            continue
        total_rules += len(alist)
        seen_prios: set[int] = set()
        rules: list[ParsedRule] = []
        for idx, item in enumerate(alist):
            if not isinstance(item, dict):
                errors.append(f"acls[{acl_id}][{idx}] must be an object")
                continue
            prio = item.get("priority")
            if not isinstance(prio, int) or isinstance(prio, bool) or not (1 <= prio <= 32766):
                errors.append(
                    f"acls[{acl_id}][{idx}] priority must be int in 1..32766, got {prio!r}"
                )
                continue
            if prio in seen_prios:
                errors.append(f"acls[{acl_id}] duplicate priority {prio}")
                continue
            seen_prios.add(prio)

            act = item.get("action")
            if not isinstance(act, str) or act.upper() not in ("ALLOW", "DENY"):
                errors.append(f"acls[{acl_id}][{idx}] invalid action {act!r}")
                continue
            is_allow = act.upper() == "ALLOW"

            try:
                s0, s1, _ = parse_cidr_bounds(item.get("src"))
                d0, d1, _ = parse_cidr_bounds(item.get("dst"))
                pm = parse_proto(item.get("proto"))
                p0, p1 = parse_ports(item.get("ports", "0-65535"))
                if pm == PROTO_ICMP and (p0, p1) != (0, 65535):
                    raise ValueError(
                        f"icmp rule must use ports '0-65535', got {item.get('ports')!r}"
                    )
            except ValueError as exc:
                errors.append(f"acls[{acl_id}][{idx}] {exc}")
                continue

            rules.append((prio, is_allow, (s0, s1, d0, d1, p0, p1, pm), idx))
        rules.sort(key=lambda x: x[0])
        parsed_acls[acl_id] = rules

    if total_rules > max_total_rules:
        errors.append(f"total ACL rules {total_rules} exceeds max {max_total_rules}")

    if errors:
        return None, None, errors
    return parsed_routes, parsed_acls, []


def _make_query_box(inv: dict[str, Any]) -> Box:
    s0, s1, _ = parse_cidr_bounds(inv["src"])
    d0, d1, _ = parse_cidr_bounds(inv["dst"])
    p0, p1 = parse_ports(inv["ports"])
    pm = parse_proto(inv["proto"])
    return (s0, s1, d0, d1, p0, p1, pm)


def _check_one_way_allow(
    src_vpc: str,
    dst_vpc: str,
    qbox: Box,
    expected_hop: str | None,
    routes: dict[str, list[ParsedRoute]],
    acls: dict[str, list[ParsedRule]],
) -> tuple[bool, str | None]:
    cur = [qbox]
    if src_vpc in routes:
        if expected_hop is not None:
            ok_b, bad_b = filter_boxes_by_route(routes[src_vpc], cur, allowed_hops={expected_hop})
        else:
            ok_b, bad_b = filter_boxes_by_route(
                routes[src_vpc], cur, exclude_hops={"drop", "blackhole"}
            )
        if bad_b:
            return False, f"route {src_vpc} failed for {sample_witness(bad_b[0])}"
        cur = ok_b

    egress_key = f"{src_vpc}:egress"
    if egress_key in acls:
        allow_b, deny_b, _, ov = eval_acl_on_boxes(acls[egress_key], cur)
        if ov or deny_b:
            w = sample_witness(deny_b[0]) if deny_b else "box_budget_overflow"
            return False, f"{egress_key} denied {w}"
        cur = allow_b

    ingress_key = f"{dst_vpc}:ingress"
    if ingress_key in acls:
        allow_b, deny_b, _, ov = eval_acl_on_boxes(acls[ingress_key], cur)
        if ov or deny_b:
            w = sample_witness(deny_b[0]) if deny_b else "box_budget_overflow"
            return False, f"{ingress_key} denied {w}"
        cur = allow_b

    return True, None


def _check_must_deny(
    inv: dict[str, Any],
    routes: dict[str, list[ParsedRoute]],
    acls: dict[str, list[ParsedRule]],
) -> tuple[bool, str | None]:
    qbox = _make_query_box(inv)
    mode = inv.get("enforcement", "end_to_end")
    src_vpc = inv["src_vpc"]
    dst_vpc = inv["dst_vpc"]

    if mode == "route_blackhole":
        ok_b, bad_b = filter_boxes_by_route(routes[src_vpc], [qbox], allowed_hops={"blackhole"})
        if bad_b:
            return False, f"route {src_vpc} not blackholed for {sample_witness(bad_b[0])}"
        return True, None

    if mode == "route_unrouted":
        ok_b, bad_b = filter_boxes_by_route(
            routes[src_vpc], [qbox], allowed_hops={"blackhole", "drop"}
        )
        if bad_b:
            return False, f"route {src_vpc} still routes {sample_witness(bad_b[0])}"
        return True, None

    if mode == "src_egress":
        acl_key = f"{src_vpc}:egress"
        allow_b, _, _, ov = eval_acl_on_boxes(acls[acl_key], [qbox])
        if ov or allow_b:
            w = sample_witness(allow_b[0]) if allow_b else "box_budget_overflow"
            return False, f"{acl_key} leaked {w}"
        return True, None

    if mode == "dst_ingress":
        acl_key = f"{dst_vpc}:ingress"
        allow_b, _, _, ov = eval_acl_on_boxes(acls[acl_key], [qbox])
        if ov or allow_b:
            w = sample_witness(allow_b[0]) if allow_b else "box_budget_overflow"
            return False, f"{acl_key} leaked {w}"
        return True, None

    cur = [qbox]
    if src_vpc in routes:
        allowed_fwd_hops = inv.get("leaky_hops")
        if allowed_fwd_hops is not None:
            cur, _ = filter_boxes_by_route(routes[src_vpc], cur, allowed_hops=set(allowed_fwd_hops))
        else:
            cur, _ = filter_boxes_by_route(routes[src_vpc], cur, exclude_hops={"drop", "blackhole"})
        if not cur:
            return True, None

    egress_key = f"{src_vpc}:egress"
    if egress_key in acls:
        cur, _, _, ov = eval_acl_on_boxes(acls[egress_key], cur)
        if ov:
            return False, f"{egress_key} box_budget_overflow"
        if not cur:
            return True, None

    ingress_key = f"{dst_vpc}:ingress"
    if ingress_key in acls:
        cur, _, _, ov = eval_acl_on_boxes(acls[ingress_key], cur)
        if ov:
            return False, f"{ingress_key} box_budget_overflow"
        if not cur:
            return True, None

    return False, f"end_to_end leak witness {sample_witness(cur[0])}"


def compute_acl_surfaces(
    raw_config: dict[str, Any],
    task: dict[str, Any],
) -> dict[str, int]:
    """Compute exact 4D allowed packet volumes for every ACL in a valid config."""
    _, parsed_acls, errs = parse_and_validate_config(raw_config, task)
    if errs or parsed_acls is None:
        raise ValueError(f"invalid config for surface computation: {errs}")
    out: dict[str, int] = {}
    for acl_id, rules in parsed_acls.items():
        allow_b, _, _, ov = eval_acl_on_boxes(rules, [UNIVERSE])
        if ov:
            raise ValueError(f"surface overflow on {acl_id}")
        out[acl_id] = sum(box_volume(b) for b in allow_b)
    return out


def verify_completion(completion: str | dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """Verify a model completion (string or dict) against a NetPolicy-Guard task in <1ms."""
    t0 = time.perf_counter()

    if isinstance(completion, dict):
        raw_cfg, parse_err = completion, None
    else:
        raw_cfg, parse_err = extract_json_config(completion)

    if parse_err is not None or raw_cfg is None:
        return {
            "passed": False,
            "reward": 0.0,
            "tier": 0,
            "parse_ok": False,
            "schema_ok": False,
            "security_score": 0.0,
            "connectivity_score": 0.0,
            "hygiene_score": 0.0,
            "failures": [parse_err or "parse failed"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    routes, acls, schema_errs = parse_and_validate_config(raw_cfg, task)
    if schema_errs or routes is None or acls is None:
        return {
            "passed": False,
            "reward": 0.0,
            "tier": 0,
            "parse_ok": True,
            "schema_ok": False,
            "security_score": 0.0,
            "connectivity_score": 0.0,
            "hygiene_score": 0.0,
            "failures": schema_errs[:6],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    failures: list[str] = []

    denies = task["invariants"].get("must_deny", [])
    deny_pass = 0
    for inv in denies:
        ok, reason = _check_must_deny(inv, routes, acls)
        if ok:
            deny_pass += 1
        else:
            failures.append(f"deny[{inv['id']}]: {reason}")
    security_score = (deny_pass / len(denies)) if denies else 1.0

    allows = task["invariants"].get("must_allow", [])
    route_checks = task["invariants"].get("route_checks", [])
    conn_total = len(allows) + len(route_checks)
    conn_pass = 0

    for inv in allows:
        qbox = _make_query_box(inv)
        ok_fwd, r_fwd = _check_one_way_allow(
            inv["src_vpc"],
            inv["dst_vpc"],
            qbox,
            inv.get("expected_hop"),
            routes,
            acls,
        )
        ok_ret = True
        r_ret = None
        if ok_fwd and inv.get("require_return", False):
            ret_ports = inv.get("return_ports", "1024-65535")
            rp0, rp1 = parse_ports(ret_ports)
            ret_box: Box = (qbox[2], qbox[3], qbox[0], qbox[1], rp0, rp1, qbox[6])
            ok_ret, r_ret = _check_one_way_allow(
                inv["dst_vpc"],
                inv["src_vpc"],
                ret_box,
                inv.get("return_hop"),
                routes,
                acls,
            )
        if ok_fwd and ok_ret:
            conn_pass += 1
        else:
            failures.append(f"allow[{inv['id']}]: {r_fwd or r_ret}")

    for rc in route_checks:
        d0, d1, _ = parse_cidr_bounds(rc["dst"])
        segs, _ = eval_route_lpm_1d(routes[rc["vpc"]], d0, d1)
        bad = [s for s in segs if s[2] != rc["expected_hop"]]
        if not bad:
            conn_pass += 1
        else:
            failures.append(
                f"route[{rc['id']}]: {rc['vpc']} {int_to_ip(bad[0][0])} -> {bad[0][2]} (expected {rc['expected_hop']})"
            )

    connectivity_score = (conn_pass / conn_total) if conn_total else 1.0

    hygiene_checks = 0
    hygiene_pass = 0
    hygiene_cfg = task["hygiene"]

    shadowed_found: list[str] = []
    surface_exceeded: list[str] = []
    max_surfaces: dict[str, int] = hygiene_cfg.get("max_acl_surface", {})

    for acl_id, rules in acls.items():
        allow_b, _, hit_counts, ov = eval_acl_on_boxes(rules, [UNIVERSE])
        if ov:
            shadowed_found.append(f"{acl_id}:box_overflow")
            continue
        if hygiene_cfg.get("no_shadowed_rules", True):
            for idx, cnt in enumerate(hit_counts):
                if cnt == 0:
                    shadowed_found.append(f"{acl_id}:prio={rules[idx][0]}")
        if acl_id in max_surfaces:
            vol = sum(box_volume(b) for b in allow_b)
            if vol > max_surfaces[acl_id]:
                ratio = vol / max(1, max_surfaces[acl_id])
                surface_exceeded.append(f"{acl_id}:{vol}>{max_surfaces[acl_id]} ({ratio:.2f}x)")

    hygiene_checks += 1
    if not shadowed_found:
        hygiene_pass += 1
    else:
        failures.append(f"shadowed_rules: {', '.join(shadowed_found[:4])}")

    hygiene_checks += 1
    if not surface_exceeded:
        hygiene_pass += 1
    else:
        failures.append(f"least_privilege: {', '.join(surface_exceeded[:4])}")

    if hygiene_cfg.get("no_dead_routes", True):
        dead_routes: list[str] = []
        for vpc, rlist in routes.items():
            _, hit_counts = eval_route_lpm_1d(rlist, 0, MAX_IP)
            for idx, cnt in enumerate(hit_counts):
                if cnt == 0:
                    dead_routes.append(f"{vpc}:{rlist[idx][4]}")
        hygiene_checks += 1
        if not dead_routes:
            hygiene_pass += 1
        else:
            failures.append(f"dead_routes: {', '.join(dead_routes[:4])}")

    hygiene_score = (hygiene_pass / hygiene_checks) if hygiene_checks else 1.0

    all_functional = (security_score == 1.0) and (connectivity_score == 1.0)
    if all_functional:
        reward = 0.15 + 0.35 + 0.30 + 0.20 * hygiene_score
        tier = 4 if hygiene_score == 1.0 else 3
    else:
        reward = 0.15 + 0.35 * security_score + 0.30 * connectivity_score + 0.05 * hygiene_score
        tier = 2 if security_score == 1.0 else 1

    passed = all_functional and (hygiene_score == 1.0)
    if passed:
        reward = 1.0

    return {
        "passed": passed,
        "reward": round(reward, 6),
        "tier": tier,
        "parse_ok": True,
        "schema_ok": True,
        "security_score": round(security_score, 4),
        "connectivity_score": round(connectivity_score, 4),
        "hygiene_score": round(hygiene_score, 4),
        "failures": failures[:8],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
