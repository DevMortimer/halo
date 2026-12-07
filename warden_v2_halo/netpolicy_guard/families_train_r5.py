"""5 train-only r5 task families for NetPolicy-Guard, plus the Round-1 subsample translated to clean address space.

Every generator draws its own topology size, naming, port plan and priority numbering from the rng, so no two tasks
share a skeleton. Addresses come only from 240.64.0.0/10 and 198.18.0.0/15 (plus the documentation ranges
198.51.100.0/24 and 9.9.9.9 for "the internet"): no 10/8, 172.16/12, 100.64/10 or 192.168/16, which
eval_heldout.jsonl, eval_fresh_seed999.jsonl and the Round-1 rows use or the secret scanner flags.
VPC and subnet names are disjoint from every frozen eval and val split (checked by r5/test_r5.py).
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PKG_NG = Path(__file__).resolve().parent.parent / "pkg/warden_v2_halo/netpolicy_guard"
if str(PKG_NG) not in sys.path:
    sys.path.insert(0, str(PKG_NG))

from common import prompt_sha256  # noqa: E402
from families_heldout import finalize_task  # noqa: E402

R5_FAMILIES = [
    "tiered_transit_mesh",
    "multi_prefix_carveout",
    "multi_rule_inversion_cascade",
    "proto_agnostic_quarantine",
    "composite_edge_incident",
]
RET_PORTS = ("1024-65535", "32768-65535", "49152-65535")
FULL = "0-65535"

VPC_WORDS = ["lattice", "harbor", "quarry", "meridian", "orchard", "summit", "fjord", "atlas", "cobalt", "ember", "granite", "helix", "isthmus",
             "juniper", "kestrel", "lumen", "mesa", "nimbus", "onyx", "pylon", "quill", "sable", "tundra", "umbra", "vertex", "willow", "xenon",
             "zephyr", "bastion", "cinder", "dune", "ridge", "basalt", "tarn", "cairn", "loom"]
SUB_WORDS = ["gate", "relay", "forge", "depot", "yard", "spire", "anvil", "bridge", "canal", "dock", "grove", "hollow", "kiln", "ledge", "marsh",
             "nook", "pier", "rail", "shoal", "terrace", "vault_a", "wharf", "alcove", "borough", "crest"]
CARVE_NAMES = ["kiosk_ring", "vendor_lab", "contractor_vlan", "iot_bench", "demo_floor", "lab_sandbox", "visitor_net", "staging_untrusted"]
HEALTHY_NAMES = ["team_north", "team_south", "dev_pool", "ops_pool", "qa_pool", "build_farm"]
PRIORITY_SCHEMES = [(10, 20, 30, 40), (40, 80, 120, 160), (50, 100, 200, 300), (120, 240, 360, 480), (1000, 2000, 3000, 4000), (25, 75, 150, 250), (30, 60, 90, 120)]
IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?\b")


class Space:
    """Hands out disjoint /21 blocks of clean test address space."""

    def __init__(self, rng: random.Random) -> None:
        self.rng, self.mode, self.seen = rng, rng.choice(("240", "198")), set()

    def block(self):
        while True:
            key = (240, self.rng.randint(64, 127), self.rng.randrange(0, 256, 8)) if self.mode == "240" else (198, self.rng.choice((18, 19)), self.rng.randrange(0, 256, 8))
            if key not in self.seen:
                self.seen.add(key)
                p, c = f"{key[0]}.{key[1]}", key[2]
                return lambda dc, last, plen: f"{p}.{c + dc}.{last}/{plen}"


def rule(prio: int, action: str, proto: str, src: str, dst: str, ports: str) -> dict[str, Any]:
    return {"priority": prio, "action": action, "proto": proto, "src": src, "dst": dst, "ports": ports}


def allow_inv(iid: str, sv: str, dv: str, src: str, dst: str, ports: str, proto: str, ret: str, *, hop: str = "tgw", baseline: bool = False) -> dict[str, Any]:
    inv = {"id": iid, "src_vpc": sv, "dst_vpc": dv, "src": src, "dst": dst, "ports": ports, "proto": proto, "expected_hop": hop, "return_hop": "tgw", "return_ports": ret, "require_return": True}
    if baseline:
        inv["is_baseline"] = True
    return inv


def deny_inv(iid: str, sv: str, dv: str, src: str, dst: str, enforcement: str, *, proto: str = "any", ports: str = FULL) -> dict[str, Any]:
    return {"id": iid, "src_vpc": sv, "dst_vpc": dv, "src": src, "dst": dst, "ports": ports, "proto": proto, "enforcement": enforcement}


def make_task(family: str, split: str, idx: int, summary: str, topology: dict, broken: dict, gold: dict, hops: list[str], reqs: list[str], inv: dict) -> dict[str, Any]:
    most = max(len(v) for v in gold["acls"].values())
    total = sum(len(v) for v in gold["acls"].values())
    task = {
        "task_id": f"{split}_{family}_{idx:04d}", "family": family, "split": split, "seed": idx, "summary": summary, "topology": topology,
        "broken_config": broken, "allowed_hops": hops, "requirements": reqs, "invariants": inv,
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": max(10, most + 2), "max_total_rules": total + 8},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def spread_below(rng: random.Random, ceiling: int, n: int) -> list[int]:
    """n distinct priorities strictly below ceiling, in a random order (so address order never predicts precedence)."""
    out = [max(1, ceiling * (i + 1) // (n + 1)) for i in range(n)]
    assert len(set(out)) == n and out[-1] < ceiling, (ceiling, n)
    rng.shuffle(out)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# (b) tiered_transit_mesh: 3, 4 or 5 VPCs as a chain, hub-spoke-tier tree or diamond; authorized tgw edges only.
# ----------------------------------------------------------------------------------------------------------------------
def _mesh_edges(rng: random.Random, n: int, shape: str) -> list[tuple[int, int]]:
    if shape == "chain":
        return [(i, i + 1) for i in range(n - 1)]
    if shape == "hub_spoke_tier":
        return [(0 if i <= 2 else rng.randrange(0, i), i) for i in range(1, n)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    if n == 5:
        edges.append((3, 4) if rng.random() < 0.5 else (0, 4))
    return edges


def gen_tiered_transit_mesh(rng: random.Random, idx: int, split: str = "train_r5") -> dict[str, Any]:
    n = rng.choice((3, 3, 4, 4, 4, 5, 5, 5))
    shape = "chain" if n == 3 else rng.choice(("chain", "hub_spoke_tier", "diamond"))
    edges = _mesh_edges(rng, n, shape)
    adjacent = {frozenset(e) for e in edges}
    nonadj = [(a, b) for a in range(n) for b in range(a + 1, n) if frozenset((a, b)) not in adjacent]
    bypass = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in rng.sample(nonadj, 1 if n == 5 else rng.randint(1, min(2, len(nonadj))))]
    sp = Space(rng)
    vpc = ["vpc-" + w for w in rng.sample(VPC_WORDS, n)]
    words = rng.sample(SUB_WORDS, n)
    blk = [sp.block() for _ in range(n)]
    cidr = [b(0, 0, 24) for b in blk]
    front = [b(0, 0, 25) for b in blk]
    back = [b(0, 128, 25) for b in blk]
    ret = rng.choice(RET_PORTS)
    base, step = rng.choice(((100, 10), (10, 10), (20, 20), (50, 50), (200, 100), (30, 15)))

    flows = []  # (client, server, proto, port, src, dst, baseline)
    for u, v in edges:
        c, s = (u, v) if rng.random() < 0.5 else (v, u)
        flows.append((c, s, "tcp", rng.choice((443, 8443, 5432, 6379, 9000, 3306, 9042)), rng.choice((cidr[c], front[c])), rng.choice((cidr[s], back[s])), False))
    if n < 5 and rng.random() < 0.3:
        c, s = rng.choice(edges)
        flows.append((c, s, "udp", rng.choice((8125, 4317, 9100, 514)), front[c], back[s], True))

    # a key exists only where a rule is needed; the client's ingress key (return path) exists only when the VPC also serves or is a bypass target
    wanted = {k for c, s, *_ in flows for k in (f"{vpc[c]}:egress", f"{vpc[s]}:ingress", f"{vpc[s]}:egress")} | {k for a, b in bypass for k in (f"{vpc[a]}:egress", f"{vpc[b]}:ingress")}
    gold_acls: dict[str, list[dict[str, Any]]] = {k: [] for v in vpc for k in (f"{v}:egress", f"{v}:ingress") if k in wanted}

    def add(acls: dict, key: str, action: str, proto: str, src: str, dst: str, ports: str) -> None:
        acls[key].append(rule(max((r["priority"] + step for r in acls[key]), default=base), action, proto, src, dst, ports))

    for c, s, proto, port, src, dst, _ in flows:
        add(gold_acls, f"{vpc[c]}:egress", "ALLOW", proto, src, dst, str(port))
        add(gold_acls, f"{vpc[s]}:ingress", "ALLOW", proto, src, dst, str(port))
        add(gold_acls, f"{vpc[s]}:egress", "ALLOW", proto, dst, src, ret)
        if f"{vpc[c]}:ingress" in gold_acls:
            add(gold_acls, f"{vpc[c]}:ingress", "ALLOW", proto, dst, src, ret)

    bh = rng.random() < 0.5
    gold_routes = {vpc[i]: [{"prefix": cidr[i], "next_hop": "local"}] for i in range(n)}
    for u, v in edges:
        gold_routes[vpc[u]].append({"prefix": cidr[v], "next_hop": "tgw"})
        gold_routes[vpc[v]].append({"prefix": cidr[u], "next_hop": "tgw"})
    broken_routes = copy.deepcopy(gold_routes)
    broken_acls = copy.deepcopy(gold_acls)
    for a, b in bypass:
        for x, y in ((a, b), (b, a)):
            broken_routes[vpc[x]].append({"prefix": cidr[y], "next_hop": "tgw"})
            if bh:
                gold_routes[vpc[x]].append({"prefix": cidr[y], "next_hop": "blackhole"})
        port = rng.choice((22, 3389, 8080, 9200))
        add(broken_acls, f"{vpc[a]}:egress", "ALLOW", "tcp", cidr[a], cidr[b], str(port))
        add(broken_acls, f"{vpc[b]}:ingress", "ALLOW", "tcp", cidr[a], cidr[b], str(port))

    for defect in rng.sample(["drop_return", "narrow_return", "dead_tgw", "shadow"], rng.randint(1, 2)):
        c, s, proto, port, src, dst, _ = rng.choice(flows)
        if defect == "drop_return":
            broken_acls[f"{vpc[s]}:egress"] = [r for r in broken_acls[f"{vpc[s]}:egress"] if not (r["src"] == dst and r["dst"] == src and r["proto"] == proto)]
        elif defect == "narrow_return":
            for r in broken_acls[f"{vpc[s]}:egress"]:
                if r["src"] == dst and r["dst"] == src and r["proto"] == proto:
                    r["ports"] = f"{ret.split('-')[0]}-{int(ret.split('-')[0]) + 4095}"
        elif defect == "dead_tgw":
            for r in broken_routes[vpc[c]]:
                if r["prefix"] == cidr[s]:
                    r["next_hop"] = "blackhole"
        else:
            add(broken_acls, f"{vpc[c]}:egress", "ALLOW", proto, src, dst, str(port))

    used = {x for c, s, _, _, src, dst, _ in flows for x in (src, dst)}
    topology = {"vpcs": {vpc[i]: {"cidr": cidr[i], "subnets": {nm: sub for nm, sub in ((f"{words[i]}_front", front[i]), (f"{words[i]}_back", back[i])) if sub in used} or {f"{words[i]}_all": cidr[i]}} for i in range(n)}}
    gold = {"routes": gold_routes, "acls": gold_acls}
    broken = {"routes": broken_routes, "acls": broken_acls}

    pairs = ", ".join(f"{vpc[a]} <-> {vpc[b]}" for a, b in bypass)
    hops = ", ".join(f"{vpc[u]} <-> {vpc[v]}" for u, v in edges)
    flow_text = "; ".join(f"{proto.upper()}/{port} {src} ({vpc[c]}) -> {dst} ({vpc[s]})" + (" [baseline telemetry]" if bl else "") for c, s, proto, port, src, dst, bl in flows)
    reqs = [
        f"Eliminate the direct bypasses between {pairs}: blackhole or remove the peer prefix in BOTH VPC route tables of each pair, AND delete the direct bypass ALLOW rules from the ACLs.",
        f"Keep every authorized tgw route intact (adjacent pairs only): {hops}.",
        f"Keep these flows working via tgw, each with its stateless return ({ret}) on the server's egress and, where the client has an ingress ACL, on the client's ingress: {flow_text}.",
        "Delete shadowed or redundant rules.",
    ]
    inv = {
        "must_allow": [allow_inv(f"flow_{k}", vpc[c], vpc[s], src, dst, str(port), proto, ret, baseline=bl) for k, (c, s, proto, port, src, dst, bl) in enumerate(flows)],
        "must_deny": [d for a, b in bypass for d in (
            deny_inv(f"deny_{a}_{b}_eg", vpc[a], vpc[b], cidr[a], cidr[b], "src_egress"), deny_inv(f"deny_{a}_{b}_in", vpc[a], vpc[b], cidr[a], cidr[b], "dst_ingress"),
            deny_inv(f"deny_{a}_{b}_rt", vpc[a], vpc[b], cidr[a], cidr[b], "route_unrouted"), deny_inv(f"deny_{b}_{a}_rt", vpc[b], vpc[a], cidr[b], cidr[a], "route_unrouted"))],
        "route_checks": [{"id": f"tgw_{x}_{y}", "vpc": vpc[x], "dst": cidr[y], "expected_hop": "tgw"} for u, v in edges for x, y in ((u, v), (v, u))],
    }
    summary = f"Remove the direct {pairs} bypass{'es' if len(bypass) > 1 else ''} in a {n}-VPC tgw transit design, keep every authorized tgw route, and restore the stateless return paths."
    task = make_task("tiered_transit_mesh", split, idx, summary, topology, broken, gold, ["local", "tgw", "blackhole"], reqs, inv)
    task["shape"] = shape
    return task


# ----------------------------------------------------------------------------------------------------------------------
# (c) multi_prefix_carveout: 2, 3 or 4 carved prefixes, existing priorities from one of several numbering schemes.
# ----------------------------------------------------------------------------------------------------------------------
def gen_multi_prefix_carveout(rng: random.Random, idx: int, split: str = "train_r5") -> dict[str, Any]:
    k = rng.choice((2, 2, 2, 3, 3, 4))
    plen = 21 if k == 4 or rng.random() < 0.3 else 22
    nblk = 2 ** (24 - plen)
    sp = Space(rng)
    corp, svc = sp.block(), sp.block()
    vc, vs = ["vpc-" + w for w in rng.sample(VPC_WORDS, 2)]
    corp_cidr, svc_cidr = corp(0, 0, plen), svc(0, 0, 24)
    order = rng.sample(range(nblk), nblk)
    carve_idx, healthy_idx = order[:k], sorted(order[k:])[:2]
    names = rng.sample(CARVE_NAMES, k)
    carves = []
    for nm, i in zip(names, carve_idx):
        half = rng.choice((None, 0, 1))
        carves.append((nm, corp(i, 0, 24) if half is None else corp(i, 128 * half, 25)))
    hnames = rng.sample(HEALTHY_NAMES, len(healthy_idx))
    healthy = [(nm, corp(i, 0, 24)) for nm, i in zip(hnames, healthy_idx)]
    probe = corp(healthy_idx[0], 0, 26)
    probe_proto = rng.choice(("icmp", "udp"))
    probe_port = FULL if probe_proto == "icmp" else str(rng.choice((123, 514, 53, 8125)))
    port = str(rng.choice((443, 8443, 9443, 7443, 6443, 10443)))
    ret = rng.choice(RET_PORTS)
    s0, s1, s2, s3 = rng.choice(PRIORITY_SCHEMES)
    dprio = spread_below(rng, s0, k)
    dany = rng.random() < 0.5
    dp, dport, dret = ("any", FULL, FULL) if dany else ("tcp", port, ret)

    def fwd_denies() -> list[dict[str, Any]]:
        return [rule(p, "DENY", dp, c, svc_cidr, dport) for p, (_, c) in zip(dprio, carves)]

    def ret_denies() -> list[dict[str, Any]]:
        return [rule(p, "DENY", dp, svc_cidr, c, dret) for p, (_, c) in zip(dprio, carves)]

    main_f = rule(s0, "ALLOW", "tcp", corp_cidr, svc_cidr, port)
    probe_f = rule(s2, "ALLOW", probe_proto, probe, svc_cidr, probe_port)
    main_r = rule(s0, "ALLOW", "tcp", svc_cidr, corp_cidr, ret)
    probe_r = rule(s2, "ALLOW", probe_proto, svc_cidr, probe, probe_port if probe_proto == "icmp" else ret)
    gold = {
        "routes": {vc: [{"prefix": corp_cidr, "next_hop": "local"}, {"prefix": svc_cidr, "next_hop": "tgw"}], vs: [{"prefix": svc_cidr, "next_hop": "local"}, {"prefix": corp_cidr, "next_hop": "tgw"}]},
        "acls": {f"{vc}:egress": [*fwd_denies(), main_f, probe_f], f"{vs}:ingress": [*fwd_denies(), main_f, probe_f], f"{vs}:egress": [*ret_denies(), main_r, probe_r]},
    }
    stray = rule(s1, "DENY", "tcp", carves[0][1], svc_cidr, port)
    dup = rule(s3, "ALLOW", "tcp", healthy[-1][1], svc_cidr, port)
    broken = {
        "routes": {vc: copy.deepcopy(gold["routes"][vc]), vs: [*copy.deepcopy(gold["routes"][vs]), {"prefix": healthy[0][1], "next_hop": "blackhole"}]},
        "acls": {f"{vc}:egress": [main_f, stray, probe_f, dup], f"{vs}:ingress": [main_f, copy.deepcopy(stray), probe_f], f"{vs}:egress": [main_r, probe_r]},
    }
    topology = {"vpcs": {vc: {"cidr": corp_cidr, "subnets": {**{nm: c for nm, c in healthy}, **{nm: c for nm, c in carves}, "status_probes": probe}}, vs: {"cidr": svc_cidr, "subnets": {"service_tier": svc_cidr}}}}
    carve_desc = ", ".join(f"{nm} ({c})" for nm, c in carves)
    healthy_desc = ", ".join(c for _, c in healthy)
    reqs = [
        f"Deny {'all traffic' if dany else f'TCP/{port}'} from {carve_desc} to {vs} ({svc_cidr}) on BOTH {vc}:egress and {vs}:ingress, AND deny the return traffic ({'all traffic' if dany else f'TCP {ret}'}) to those {k} subnets on {vs}:egress.",
        f"Give every new DENY a priority that is unique in its ACL, lower than every existing rule it must beat, and never equal to an existing priority.",
        f"Allow bidirectional TCP/{port} (return {ret}) via tgw between every remaining healthy subnet in {vc} ({healthy_desc}) and {vs} ({svc_cidr}).",
        f"Remove the stale blackhole route for {healthy[0][1]} in {vs} so return packets route via tgw.",
        f"Preserve baseline bidirectional {probe_proto.upper()}{'' if probe_proto == 'icmp' else '/' + probe_port} (return {probe_port if probe_proto == 'icmp' else ret}) between status_probes ({probe}) and {vs} ({svc_cidr}), and eliminate all shadowed/redundant rules.",
    ]
    inv = {
        "must_allow": [allow_inv(f"ok_{j}", vc, vs, c, svc_cidr, port, "tcp", ret) for j, (_, c) in enumerate(healthy)] + [allow_inv("base_probe", vc, vs, probe, svc_cidr, probe_port, probe_proto, probe_port if probe_proto == "icmp" else ret, baseline=True)],
        "must_deny": [d for nm, c in carves for d in (deny_inv(f"deny_{nm}_eg", vc, vs, c, svc_cidr, "src_egress"), deny_inv(f"deny_{nm}_in", vc, vs, c, svc_cidr, "dst_ingress"))],
        "route_checks": [{"id": "svc_ret_ok", "vpc": vs, "dst": healthy[0][1], "expected_hop": "tgw"}],
    }
    summary = f"Carve {k} untrusted prefixes ({', '.join(nm for nm, _ in carves)}) out of {vc} ({corp_cidr}) access to {vs} ({svc_cidr}) with collision-free priorities, remove the stale blackhole, and drop shadowed rules."
    return make_task("multi_prefix_carveout", split, idx, summary, topology, broken, gold, ["local", "tgw", "blackhole"], reqs, inv)


# ----------------------------------------------------------------------------------------------------------------------
# (d) multi_rule_inversion_cascade: 2 to 4 inverted DENYs (any, service proto, icmp, udp), proto bleed, swapped stateless return.
# ----------------------------------------------------------------------------------------------------------------------
def gen_multi_rule_inversion_cascade(rng: random.Random, idx: int, split: str = "train_r5") -> dict[str, Any]:
    sp = Space(rng)
    pv, cv = sp.block(), sp.block()
    vp, vk = rng.sample(VPC_WORDS, 2)
    vp, vk = "vpc-" + vp, "vpc-" + vk
    prod_cidr, core_cidr = pv(0, 0, 23), cv(0, 0, 23)
    tier_x, tier_y, quar = pv(0, 0, 24), pv(1, 0, 25), pv(1, 192, 26)
    low_x, scan_sub, rogue = pv(0, 0, 25), pv(0, 128, 28), pv(0, 144, 28)
    res = cv(0, 0, 28)
    ret = rng.choice(RET_PORTS)
    x = "udp" if rng.random() < 0.25 else "tcp"
    other = "tcp" if x == "udp" else "udp"
    lo, hi = rng.choice(((8000, 8999), (5000, 5999), (7000, 7999), (9000, 9999), (3000, 3999), (6000, 6999)))
    a0 = lo + 10 * rng.randint(20, 60)
    a1 = a0 + rng.choice((1, 3, 9, 19))
    segs = [f"{lo}-{a0 - 1}", f"{a1 + 1}-{hi}"]
    rpc_port, dns_port = str(rng.choice((50051, 50061, 4222, 2379))), str(rng.choice((53, 123, 514)))
    types = [t for t in ("quar", "admin", "icmp", "udp") if not (t == "udp" and x == "udp")]
    deny_types = rng.sample(types, rng.randint(2, min(4, len(types))))
    base_set = {b for t, b in (("icmp", "icmp"), ("udp", "dns")) if t in deny_types}
    extras = [b for b in ("rpc", "dns", "icmp") if b not in base_set]
    base_set |= set(rng.sample(extras, rng.randint(0 if base_set else 1, min(len(extras), 2 - len(base_set)))))
    baselines = [b for b in ("rpc", "dns", "icmp") if b in base_set]
    has_in = rng.random() < 0.5
    pa = rng.choice((100, 120, 200, 250, 300, 500, 60, 90))
    dstep = rng.choice((10, 20, 30, 40))
    pr = rng.choice((100, 200, 40, 500))

    deny_rule = {
        "quar": lambda p: rule(p, "DENY", "any", quar, core_cidr, FULL),
        "admin": lambda p: rule(p, "DENY", x, prod_cidr, core_cidr, f"{a0}-{a1}"),
        "icmp": lambda p: rule(p, "DENY", "icmp", scan_sub, core_cidr, FULL),
        "udp": lambda p: rule(p, "DENY", "udp", rogue, res, FULL),
    }
    base_rule = {
        "rpc": lambda p: rule(p, "ALLOW", "tcp", low_x, core_cidr, rpc_port),
        "dns": lambda p: rule(p, "ALLOW", "udp", tier_x, res, dns_port),
        "icmp": lambda p: rule(p, "ALLOW", "icmp", tier_x, core_cidr, FULL),
    }
    m = len(deny_types)
    tail = pa + dstep * (m + 1)
    base_rules = [base_rule[b](tail + dstep * j) for j, b in enumerate(baselines)]
    gold_f = [deny_rule[t](p) for t, p in zip(deny_types, spread_below(rng, pa, m))] + [rule(pa, "ALLOW", x, prod_cidr, core_cidr, f"{lo}-{hi}")] + copy.deepcopy(base_rules)
    broken_f = [rule(pa, "ALLOW", "any", prod_cidr, core_cidr, f"{lo}-{hi}")] + [deny_rule[t](pa + dstep * (i + 1)) for i, t in enumerate(deny_types)] + copy.deepcopy(base_rules) \
        + [rule(tail + dstep * (len(baselines) + 1), "ALLOW", x, tier_x, core_cidr, str(lo))]
    tiers = [tier_x, tier_y]
    ret_base = {"rpc": ("tcp", low_x, ret), "dns": ("udp", tier_x, ret), "icmp": ("icmp", tier_x, FULL)}

    def return_rule(prio: int, b: str) -> dict[str, Any]:
        proto, dst, ports = ret_base[b]
        return rule(prio, "ALLOW", proto, res if b == "dns" else core_cidr, dst, ports)

    needs_ret = [b for b in baselines if {"rpc": "tcp", "dns": "udp", "icmp": "icmp"}[b] != x]
    gold_r = ([rule(pr // 2, "DENY", x, core_cidr, quar, ret)] if "quar" in deny_types else []) + [rule(pr, "ALLOW", x, core_cidr, prod_cidr, ret)] + [return_rule(pr * 2 + 10 * j, b) for j, b in enumerate(needs_ret)]
    swap = rng.randrange(2)
    broken_r = [rule(pr + 10 * j, "ALLOW", x, *((core_cidr, t) if j != swap else (t, core_cidr)), ret) for j, t in enumerate(tiers)] + [return_rule(pr * 2 + 10 * j, b) for j, b in enumerate(needs_ret)]
    gold = {"routes": {vp: [{"prefix": prod_cidr, "next_hop": "local"}, {"prefix": core_cidr, "next_hop": "tgw"}], vk: [{"prefix": core_cidr, "next_hop": "local"}, {"prefix": prod_cidr, "next_hop": "tgw"}]},
            "acls": {f"{vp}:egress": gold_f, **({f"{vk}:ingress": copy.deepcopy(gold_f)} if has_in else {}), f"{vk}:egress": gold_r}}
    broken = {"routes": copy.deepcopy(gold["routes"]), "acls": {f"{vp}:egress": broken_f, **({f"{vk}:ingress": copy.deepcopy(broken_f)} if has_in else {}), f"{vk}:egress": broken_r}}
    subnets = {"tier_one": tier_x, "tier_two": tier_y, "rpc_callers": low_x}
    if "quar" in deny_types:
        subnets["isolated_pool"] = quar
    if "icmp" in deny_types:
        subnets["scanner_nodes"] = scan_sub
    if "udp" in deny_types:
        subnets["rogue_udp_hosts"] = rogue
    topology = {"vpcs": {vp: {"cidr": prod_cidr, "subnets": subnets}, vk: {"cidr": core_cidr, "subnets": {"core_cluster": core_cidr, "resolver_nodes": res}}}}

    phrases = {"quar": f"isolated_pool ({quar}, any protocol)", "admin": f"{x.upper()} admin ports {a0}-{a1}", "icmp": f"ICMP from scanner_nodes ({scan_sub})", "udp": f"UDP from rogue_udp_hosts ({rogue}) to resolver_nodes ({res})"}
    bph = {"rpc": f"TCP/{rpc_port} from rpc_callers ({low_x}) to {core_cidr}", "dns": f"UDP/{dns_port} from tier_one ({tier_x}) to resolver_nodes ({res})", "icmp": f"ICMP from tier_one ({tier_x}) to {core_cidr}"}
    reqs = [
        f"On {vp}:egress{f" and {vk}:ingress" if has_in else ""}, move the DENY rules for {'; '.join(phrases[t] for t in deny_types)} to HIGHER precedence (smaller priority numbers, all distinct and below {pa}) than the {lo}-{hi} ALLOW rule.",
        f"Change the {lo}-{hi} ALLOW rule from proto \"any\" to proto \"{x}\" only.",
        f"Fix the swapped src/dst return rule in {vk}:egress so {core_cidr} returns {x.upper()}/{ret} to all of {prod_cidr}" + (f" while denying return traffic to {quar}." if "quar" in deny_types else "."),
        f"Preserve the baselines, each bidirectional with its own return: {'; '.join(bph[b] for b in baselines)}.",
        "Remove all shadowed/dead rules across all ACLs.",
    ]
    inv_allow = [allow_inv(f"svc_{ti}_{si}", vp, vk, t, core_cidr, seg, x, ret) for ti, t in enumerate(tiers) for si, seg in enumerate(segs)]
    bsrc = {"rpc": (low_x, core_cidr, rpc_port, "tcp", ret), "dns": (low_x, res, dns_port, "udp", ret), "icmp": (low_x, core_cidr, FULL, "icmp", FULL)}
    inv_allow += [allow_inv(f"base_{b}", vp, vk, *bsrc[b][:3], bsrc[b][3], bsrc[b][4], baseline=True) for b in baselines]
    deny_checks = {
        "quar": (quar, core_cidr, "any", FULL), "admin": (prod_cidr, core_cidr, x, f"{a0}-{a1}"),
        "icmp": (scan_sub, core_cidr, "icmp", FULL), "udp": (rogue, res, "udp", FULL),
    }
    inv_deny = [deny_inv(f"deny_{t}_{e}", vp, vk, deny_checks[t][0], deny_checks[t][1], enf, proto=deny_checks[t][2], ports=deny_checks[t][3])
                for t in deny_types for e, enf in (("eg", "src_egress"), ("in", "dst_ingress")) if has_in or e == "eg"]
    inv_deny.append(deny_inv("deny_proto_bleed", vp, vk, prod_cidr, core_cidr, "src_egress", proto=other, ports=f"{lo}-{hi}"))
    summary = f"Repair {m} priority inversions ({', '.join(deny_types)}), the proto 'any' bleed on {lo}-{hi}, and a swapped stateless return rule between {vp} and {vk}."
    return make_task("multi_rule_inversion_cascade", split, idx, summary, topology, broken, gold, ["local", "tgw", "blackhole"], reqs, {"must_allow": inv_allow, "must_deny": inv_deny, "route_checks": []})


# ----------------------------------------------------------------------------------------------------------------------
# (e) proto_agnostic_quarantine: quarantine DENYs use proto any on every ACL; mixed TCP + UDP services across 2 or 3 VPCs.
# ----------------------------------------------------------------------------------------------------------------------
TCP_SERVICES = (("api", (8443, 9443, 6443)), ("rpc", (50051, 50061)))
UDP_SERVICES = (("ntp", (123,)), ("dns", (53,)), ("syslog", (514,)))
UDP_SUBNETS = {"ntp": "clock_nodes", "dns": "resolver_ring", "syslog": "log_sink_ring"}


def gen_proto_agnostic_quarantine(rng: random.Random, idx: int, split: str = "train_r5") -> dict[str, Any]:
    nv = rng.choice((2, 2, 2, 3))
    sp = Space(rng)
    names = ["vpc-" + w for w in rng.sample(VPC_WORDS, nv)]
    va, svcs_vpc = names[0], names[1:]
    blks = [sp.block() for _ in range(nv)]
    cidr_a = blks[0](0, 0, 24)
    cidr_v = [b(0, 0, 24) for b in blks[1:]]
    qsz = rng.choice((27, 26))
    step, nb = (32, 8) if qsz == 27 else (64, 4)
    qi = rng.randrange(nb)
    quar = blks[0](0, qi * step, qsz)
    healthy = [blks[0](0, i * step, qsz) for i in rng.sample([i for i in range(nb) if i != qi], 3)]
    tcp_pick = rng.sample(TCP_SERVICES, rng.choice((1, 2)))
    udp_pick = rng.sample(UDP_SERVICES, rng.choice((1, 2)))
    while len(tcp_pick) + len(udp_pick) < nv + 1:
        udp_pick = rng.sample(UDP_SERVICES, min(3, len(udp_pick) + 1))
    services = [(nm, "tcp", rng.choice(ports)) for nm, ports in tcp_pick] + [(nm, "udp", ports[0]) for nm, ports in udp_pick]
    rng.shuffle(services)
    host = [i % len(svcs_vpc) for i in range(len(services))]
    subnets: list[dict[str, str]] = [{} for _ in svcs_vpc]
    svc_dst = []
    for (nm, proto, port), h in zip(services, host):
        if proto == "udp":
            nm_sub = UDP_SUBNETS[nm]
            dst = blks[h + 1](0, 16 * len(subnets[h]), 28)
            subnets[h][nm_sub] = dst
        else:
            dst = cidr_v[h]
        svc_dst.append(dst)
    internet = rng.random() < 0.6
    ret = rng.choice(RET_PORTS)
    dprio = rng.choice((10, 20, 40, 50, 60, 90))
    abase, astep = rng.choice(((100, 50), (200, 100), (300, 10), (120, 20)))

    ra = [{"prefix": cidr_a, "next_hop": "local"}] + [{"prefix": c, "next_hop": "tgw"} for c in cidr_v]
    gold_routes = {va: ra + ([{"prefix": "0.0.0.0/0", "next_hop": "nat-gw"}] if internet else [])}
    broken_routes = {va: ra + ([{"prefix": "0.0.0.0/0", "next_hop": "igw"}] if internet else [])}
    for v, c in zip(svcs_vpc, cidr_v):
        base_r = [{"prefix": c, "next_hop": "local"}, {"prefix": cidr_a, "next_hop": "tgw"}]
        broken_routes[v] = base_r
        gold_routes[v] = base_r + [{"prefix": quar, "next_hop": "blackhole"}]

    def allows(h: int | None) -> list[tuple[str, str, str, str, str]]:
        return [(proto, cidr_a, dst, str(port), nm) for (nm, proto, port), dst, hh in zip(services, svc_dst, host) if h is None or hh == h]

    ga: dict[str, list[dict[str, Any]]] = {}
    ba: dict[str, list[dict[str, Any]]] = {}
    egress_denies = [rule(dprio, "DENY", "any", quar, "0.0.0.0/0", FULL)] if internet else [rule(dprio + i, "DENY", "any", quar, c, FULL) for i, c in enumerate(cidr_v)]
    eg_allows = [rule(abase + astep * i, "ALLOW", proto, src, dst, port) for i, (proto, src, dst, port, _) in enumerate(allows(None))]
    if internet:
        eg_allows.append(rule(abase + astep * len(eg_allows), "ALLOW", "tcp", cidr_a, "0.0.0.0/0", "443"))
    ga[f"{va}:egress"] = [*egress_denies, *eg_allows]
    ba[f"{va}:egress"] = copy.deepcopy(eg_allows) if rng.random() < 0.5 else [egress_denies[0] | {"proto": "tcp", "ports": "443", "priority": abase + astep * len(eg_allows)}, *copy.deepcopy(eg_allows)]
    leaks = 0
    for h, (v, c) in enumerate(zip(svcs_vpc, cidr_v)):
        fwd = [rule(abase + astep * i, "ALLOW", proto, src, dst, port) for i, (proto, src, dst, port, _) in enumerate(allows(h))]
        rets = [rule(abase + astep * i, "ALLOW", proto, dst, src, ret) for i, (proto, src, dst) in enumerate(dict.fromkeys((p_, s_, d_) for p_, s_, d_, _, _ in allows(h)))]
        ga[f"{v}:ingress"] = [rule(dprio, "DENY", "any", quar, c, FULL), *fwd]
        ga[f"{v}:egress"] = [rule(dprio, "DENY", "any", c, quar, FULL), *rets]
        flavor = rng.choice(("tcp_only", "tcp_only", "inverted", "missing")) if (h < len(svcs_vpc) - 1 or leaks) else "tcp_only"
        leaks += flavor == "tcp_only"
        tport = next((p for pr_, _, _, p, _ in allows(h) if pr_ == "tcp"), "443")
        if flavor == "tcp_only":
            ba[f"{v}:ingress"] = [rule(dprio, "DENY", "tcp", quar, c, tport), *copy.deepcopy(fwd)]
        elif flavor == "inverted":
            ba[f"{v}:ingress"] = [*copy.deepcopy(fwd), rule(abase + astep * (len(fwd) + 1), "DENY", "any", quar, c, FULL)]
        else:
            ba[f"{v}:ingress"] = copy.deepcopy(fwd)
        ba[f"{v}:egress"] = copy.deepcopy(rets)
    topology = {"vpcs": {va: {"cidr": cidr_a, "subnets": {"pod_fleet": cidr_a, "tainted_pods": quar}}, **{v: {"cidr": c, "subnets": {"svc_all": c, **subnets[h]}} for h, (v, c) in enumerate(zip(svcs_vpc, cidr_v))}}}
    hops = ["local", "tgw", "blackhole"] + (["igw", "nat-gw"] if internet else [])
    svc_text = "; ".join(f"{proto.upper()}/{port} ({nm}) to {dst} in {svcs_vpc[h]}" for (nm, proto, port), dst, h in zip(services, svc_dst, host))
    reqs = [
        f"Quarantine tainted_pods ({quar}) with proto \"any\" DENY rules (ports {FULL}) placed BEFORE every ALLOW on {va}:egress, on each service VPC's ingress ({', '.join(f'{v}:ingress' for v in svcs_vpc)}), and on each service VPC's egress toward {quar}: a TCP-only DENY leaks the UDP services.",
        f"In every service VPC route table ({', '.join(svcs_vpc)}), keep {cidr_a} -> tgw and ADD a more-specific LPM route {quar} -> blackhole.",
    ]
    if internet:
        reqs.append(f"In {va} routes, change 0.0.0.0/0 next_hop from igw to nat-gw.")
    reqs += [
        f"Keep every healthy {quar.split('/')[1]} block in {cidr_a} (excluding {quar}) able to reach: {svc_text}" + (" and internet TCP/443 via nat-gw" if internet else "") + f" (bidirectional via tgw, return {ret}).",
        "Remove any shadowed/redundant rules across all ACLs.",
    ]
    inv_allow = [allow_inv(f"ok_{nm}_{j}", va, svcs_vpc[h], hb, dst, str(port), proto, ret) for (nm, proto, port), dst, h in zip(services, svc_dst, host) for j, hb in enumerate(healthy)]
    if internet:
        inv_allow += [{"id": f"ok_inet_{j}", "src_vpc": va, "dst_vpc": "internet", "src": hb, "dst": "198.51.100.0/24", "ports": "443", "proto": "tcp", "expected_hop": "nat-gw", "require_return": False} for j, hb in enumerate(healthy)]
    inv_deny = ([deny_inv("quar_egress_all", va, "internet", quar, "0.0.0.0/0", "src_egress")] if internet else [deny_inv(f"quar_egress_{i}", va, v, quar, c, "src_egress") for i, (v, c) in enumerate(zip(svcs_vpc, cidr_v))])
    for i, (v, c) in enumerate(zip(svcs_vpc, cidr_v)):
        inv_deny += [deny_inv(f"quar_in_{i}", va, v, quar, c, "dst_ingress"), deny_inv(f"quar_bh_{i}", v, va, c, quar, "route_blackhole")]
    checks = [{"id": f"quar_bh_route_{i}", "vpc": v, "dst": quar, "expected_hop": "blackhole"} for i, v in enumerate(svcs_vpc)]
    if internet:
        checks.append({"id": "a_nat_gw", "vpc": va, "dst": "198.51.100.0/24", "expected_hop": "nat-gw"})
    summary = f"Quarantine compromised pod block {quar} inside {cidr_a} across {nv} VPCs with protocol-agnostic DENYs so mixed TCP and UDP services stay closed to it while the healthy blocks stay online."
    return make_task("proto_agnostic_quarantine", split, idx, summary, topology, {"routes": broken_routes, "acls": ba}, {"routes": gold_routes, "acls": ga}, hops, reqs,
                     {"must_allow": inv_allow, "must_deny": inv_deny, "route_checks": checks})


# ----------------------------------------------------------------------------------------------------------------------
# (f) composite_edge_incident: BGP hijack blackhole + canary cutover + DNS/NTP pinning composed on one hub VPC.
# ----------------------------------------------------------------------------------------------------------------------
def gen_composite_edge_incident(rng: random.Random, idx: int, split: str = "train_r5") -> dict[str, Any]:
    mods = rng.sample(["hijack", "cutover", "pinning"], 3 if rng.random() < 0.1 else 2)
    sp = Space(rng)
    words = rng.sample(VPC_WORDS, 4)
    hub = "vpc-" + words[0]
    hb = sp.block()
    hub_cidr = hb(0, 0, 22)
    ctl, cli, enc = hb(0, 0, 24), hb(1, 0, 24), hb(2, 0, 24)
    probes = hb(1, 0, 28)
    ret = rng.choice(RET_PORTS)
    scale = rng.choice((1, 2, 3, 5))
    routes_g: dict[str, list[dict[str, str]]] = {hub: [{"prefix": hub_cidr, "next_hop": "local"}]}
    routes_b: dict[str, list[dict[str, str]]] = {hub: [{"prefix": hub_cidr, "next_hop": "local"}]}
    acl_g: dict[str, list[dict[str, Any]]] = {}
    acl_b: dict[str, list[dict[str, Any]]] = {}
    vpcs: dict[str, dict[str, Any]] = {hub: {"cidr": hub_cidr, "subnets": {"ctl_plane": ctl, "client_pool": cli, "ops_probes": probes, "enclave_gpu": enc}}}
    reqs: list[str] = []
    inv: dict[str, list] = {"must_allow": [], "must_deny": [], "route_checks": []}
    hops = {"local", "tgw", "blackhole"}
    summary_bits = []

    def put(acls: dict, key: str, *rules: dict[str, Any]) -> None:
        acls.setdefault(key, []).extend(rules)

    for j, mod in enumerate(mods):
        base = (j + 1) * 100 * scale
        d = lambda i: base + 10 * (i + 1)  # noqa: E731 - deny slots
        a = lambda i: base + 50 + 10 * i  # noqa: E731 - allow slots
        peer = "vpc-" + words[j + 1]
        pb = sp.block()
        peer_cidr = pb(0, 0, 24)
        for rt in (routes_g, routes_b):
            rt.setdefault(peer, [{"prefix": peer_cidr, "next_hop": "local"}, {"prefix": hub_cidr, "next_hop": "tgw"}])
            rt[hub].append({"prefix": peer_cidr, "next_hop": "tgw"})
        if mod == "hijack":
            hops.add("rogue-gw")
            hj = rng.randrange(4)
            blocks = [pb(0, 64 * i, 26) for i in range(4)]
            hij, ok = blocks[hj], [b for i, b in enumerate(blocks) if i != hj]
            app = str(rng.choice((50051, 50052, 9000, 7001)))
            vpcs[peer] = {"cidr": peer_cidr, "subnets": {"partner_all": peer_cidr, "rerouted_block": hij}}
            routes_b[hub].append({"prefix": hij, "next_hop": "rogue-gw"})
            routes_g[hub].append({"prefix": hij, "next_hop": "blackhole"})
            put(acl_g, f"{hub}:ingress", rule(d(0), "DENY", "any", hij, ctl, FULL), rule(a(0), "ALLOW", "tcp", peer_cidr, ctl, app), rule(a(1), "ALLOW", "tcp", peer_cidr, ctl, "179"))
            put(acl_b, f"{hub}:ingress", rule(a(0), "ALLOW", "tcp", peer_cidr, ctl, app), rule(a(1), "ALLOW", "tcp", peer_cidr, ctl, "179"), rule(a(2), "ALLOW", "tcp", hij, ctl, "22"), rule(a(3), "ALLOW", "tcp", ok[0], ctl, app))
            put(acl_g, f"{hub}:egress", rule(d(0), "DENY", "any", ctl, hij, FULL), rule(a(0), "ALLOW", "tcp", ctl, peer_cidr, ret))
            put(acl_b, f"{hub}:egress", rule(a(0), "ALLOW", "tcp", ctl, peer_cidr, ret))
            put(acl_g, f"{peer}:egress", rule(d(0), "DENY", "any", hij, ctl, FULL), rule(a(0), "ALLOW", "tcp", peer_cidr, ctl, app), rule(a(1), "ALLOW", "tcp", peer_cidr, ctl, "179"))
            put(acl_b, f"{peer}:egress", rule(a(0), "ALLOW", "tcp", peer_cidr, ctl, app), rule(a(1), "ALLOW", "tcp", peer_cidr, ctl, "179"))
            reqs += [
                f"Replace {hij} -> rogue-gw in {hub} routes with next_hop \"blackhole\" while keeping {peer_cidr} -> tgw.",
                f"Deny ALL traffic (proto any, ports {FULL}) involving {hij} at higher precedence on {hub}:ingress, {hub}:egress and {peer}:egress, and delete the rogue SSH TCP/22 rule.",
                f"Preserve bidirectional app TCP/{app} and BGP TCP/179 (return {ret}) via tgw for every healthy /26 block of {peer_cidr} (all except {hij}).",
            ]
            for i, b in enumerate(ok):
                inv["must_allow"] += [allow_inv(f"app_ok_{i}", peer, hub, b, ctl, app, "tcp", ret), allow_inv(f"bgp_ok_{i}", peer, hub, b, ctl, "179", "tcp", ret, baseline=True)]
            inv["must_deny"] += [deny_inv("deny_rogue_in", peer, hub, hij, ctl, "dst_ingress"), deny_inv("deny_rogue_eg", peer, hub, hij, ctl, "src_egress"),
                                 deny_inv("deny_rogue_bh", hub, peer, hub_cidr, hij, "route_blackhole"), deny_inv("deny_ssh_all", peer, hub, peer_cidr, ctl, "dst_ingress", proto="tcp", ports="22")]
            inv["route_checks"] += [{"id": "hub_rogue_bh", "vpc": hub, "dst": hij, "expected_hop": "blackhole"}, {"id": "hub_ok_tgw", "vpc": hub, "dst": ok[0], "expected_hop": "tgw"}]
            summary_bits.append(f"blackhole the hijacked {hij} behind rogue-gw")
        elif mod == "cutover":
            blue, green = pb(0, 0, 25), pb(0, 128, 25)
            cp, adm = str(rng.choice((8443, 9443, 7443))), str(rng.choice((9091, 9092, 9100)))
            vpcs[peer] = {"cidr": peer_cidr, "subnets": {"legacy_stack": blue, "next_stack": green}}
            routes_b[hub].append({"prefix": green, "next_hop": "blackhole"})
            put(acl_g, f"{hub}:egress", rule(a(0), "ALLOW", "tcp", cli, green, cp), rule(a(1), "ALLOW", "tcp", probes, blue, adm))
            put(acl_b, f"{hub}:egress", rule(a(0), "ALLOW", "tcp", cli, blue, cp), rule(a(1), "ALLOW", "tcp", probes, blue, adm), rule(a(2), "ALLOW", "tcp", probes, blue, cp))
            put(acl_g, f"{peer}:ingress", rule(a(0), "ALLOW", "tcp", cli, green, cp), rule(a(1), "ALLOW", "tcp", probes, blue, adm))
            put(acl_b, f"{peer}:ingress", rule(a(0), "ALLOW", "tcp", cli, blue, cp), rule(a(1), "ALLOW", "tcp", probes, blue, adm))
            put(acl_g, f"{peer}:egress", rule(a(0), "ALLOW", "tcp", green, cli, ret), rule(a(1), "ALLOW", "tcp", blue, probes, ret))
            put(acl_b, f"{peer}:egress", rule(a(0), "ALLOW", "tcp", blue, cli, ret))
            put(acl_g, f"{hub}:ingress", rule(a(0), "ALLOW", "tcp", green, cli, ret), rule(a(1), "ALLOW", "tcp", blue, probes, ret))
            put(acl_b, f"{hub}:ingress", rule(a(0), "ALLOW", "tcp", blue, cli, ret))
            reqs += [
                f"Remove the blackhole route for next_stack ({green}) in {hub} so it routes via tgw.",
                f"Block ALL client TCP/{cp} traffic to legacy_stack ({blue}) on both {hub}:egress and {peer}:ingress.",
                f"Allow bidirectional TCP/{cp} (return {ret}) between client_pool ({cli}) and next_stack ({green}).",
                f"Preserve bidirectional admin health checks TCP/{adm} (return {ret}) strictly between ops_probes ({probes}) and legacy_stack ({blue}), with least-privilege return scope on {peer}:egress.",
            ]
            inv["must_allow"] += [allow_inv("clients_to_green", hub, peer, cli, green, cp, "tcp", ret), allow_inv("admin_health_blue", hub, peer, probes, blue, adm, "tcp", ret, baseline=True)]
            inv["must_deny"] += [deny_inv("deny_clients_blue_eg", hub, peer, cli, blue, "src_egress", proto="tcp", ports=cp), deny_inv("deny_clients_blue_in", hub, peer, cli, blue, "dst_ingress", proto="tcp", ports=cp)]
            inv["route_checks"].append({"id": "route_green_tgw", "vpc": hub, "dst": green, "expected_hop": "tgw"})
            summary_bits.append(f"cut client traffic over from {blue} to {green}")
        else:
            hops.add("nat-gw")
            dns, ntp, store = pb(0, 0, 30), pb(0, 4, 30), pb(0, 64, 26)
            vpcs[peer] = {"cidr": peer_cidr, "subnets": {"name_servers": dns, "time_servers": ntp, "artifact_store": store}}
            routes_b[hub].append({"prefix": "0.0.0.0/0", "next_hop": "nat-gw"})
            routes_g[hub].append({"prefix": "0.0.0.0/0", "next_hop": "blackhole"})
            fw = [("udp", dns, "53"), ("tcp", dns, "53"), ("udp", ntp, "123"), ("tcp", store, "443")]
            put(acl_g, f"{hub}:egress", *[rule(a(i), "ALLOW", p, enc, dst, port) for i, (p, dst, port) in enumerate(fw)])
            put(acl_b, f"{hub}:egress", rule(a(0), "ALLOW", "any", enc, "0.0.0.0/0", FULL), rule(a(1), "ALLOW", "tcp", enc, store, "443"))
            put(acl_g, f"{peer}:ingress", *[rule(a(i), "ALLOW", p, enc, dst, port) for i, (p, dst, port) in enumerate(fw)])
            put(acl_b, f"{peer}:ingress", rule(a(0), "ALLOW", "udp", enc, dns, "53"), rule(a(1), "ALLOW", "udp", enc, ntp, "123"), rule(a(2), "ALLOW", "tcp", enc, store, "443"))
            put(acl_g, f"{peer}:egress", *[rule(a(i), "ALLOW", p, dst, enc, ret) for i, (p, dst, port) in enumerate(fw)])
            put(acl_b, f"{peer}:egress", rule(a(0), "ALLOW", "udp", dns, enc, ret), rule(a(1), "ALLOW", "tcp", store, enc, ret))
            put(acl_g, f"{hub}:ingress", *[rule(a(i), "ALLOW", p, dst, enc, ret) for i, (p, dst, port) in enumerate(fw)])
            put(acl_b, f"{hub}:ingress", rule(a(0), "ALLOW", "udp", dns, enc, ret), rule(a(1), "ALLOW", "tcp", store, enc, ret))
            reqs += [
                f"Replace the default route 0.0.0.0/0 -> nat-gw in {hub} with blackhole (or remove it), and remove the overbroad 0.0.0.0/0 ALLOW rule in {hub}:egress.",
                f"Allow bidirectional DNS (BOTH UDP/53 and TCP/53, return {ret}) between enclave_gpu ({enc}) and name_servers ({dns}) via tgw, NTP (UDP/123) with time_servers ({ntp}), and TCP/443 with artifact_store ({store}).",
                "Block public DNS (9.9.9.9/32), cloud metadata (169.254.169.254/32), and all other destinations.",
            ]
            inv["must_allow"] += [allow_inv("dns_udp", hub, peer, enc, dns, "53", "udp", ret), allow_inv("dns_tcp", hub, peer, enc, dns, "53", "tcp", ret),
                                  allow_inv("ntp_udp", hub, peer, enc, ntp, "123", "udp", ret), allow_inv("obj_https", hub, peer, enc, store, "443", "tcp", ret, baseline=True)]
            inv["must_deny"] += [deny_inv("deny_pub_dns", hub, "internet", enc, "9.9.9.9/32", "src_egress", ports="53"), deny_inv("deny_metadata", hub, "internet", enc, "169.254.169.254/32", "src_egress", proto="tcp", ports="80"),
                                 deny_inv("deny_inet_route", hub, "internet", enc, "198.51.100.0/24", "route_unrouted", proto="tcp", ports="443")]
            inv["route_checks"].append({"id": "infra_tgw", "vpc": hub, "dst": peer_cidr, "expected_hop": "tgw"})
            summary_bits.append("pin the enclave egress to its DNS, NTP and storage subnets")
    reqs.append("Eliminate all shadowed/redundant rules, and keep every priority unique inside its ACL.")
    topology = {"vpcs": vpcs}
    summary = f"Fix one combined incident on {hub}: " + ", ".join(summary_bits) + "."
    return make_task("composite_edge_incident", split, idx, summary, topology, {"routes": routes_b, "acls": acl_b}, {"routes": routes_g, "acls": acl_g}, sorted(hops), reqs, inv)


GENERATORS = {
    "tiered_transit_mesh": gen_tiered_transit_mesh,
    "multi_prefix_carveout": gen_multi_prefix_carveout,
    "multi_rule_inversion_cascade": gen_multi_rule_inversion_cascade,
    "proto_agnostic_quarantine": gen_proto_agnostic_quarantine,
    "composite_edge_incident": gen_composite_edge_incident,
}


def structure_key(prompt: list[dict[str, str]]) -> str:
    """The user prompt with the task id line and every IPv4 token removed: two tasks with the same key differ only in addresses (structural clones)."""
    user = next(m["content"] for m in prompt if m["role"] == "user")
    user = re.sub(r"^Task ID: .*\n", "", user)
    return hashlib.sha256(IP_RE.sub("<ip>", user).encode()).hexdigest()


def generate_r5_tasks(counts: dict[str, int], seed: int, split: str, avoid: set[str], idx_offset: int = 0, token_len=None, token_budget: int = 0) -> list[dict[str, Any]]:
    """counts[family] tasks per family. A task is redrawn when its prompt hash or structure key is in avoid (the kept ones join it) or when it needs
    more than token_budget tokens, so the packing limit never truncates a row."""
    out: list[dict[str, Any]] = []
    for fam in R5_FAMILIES:
        rng = random.Random(f"{seed}:{fam}")
        n = 0
        i = idx_offset
        while n < counts.get(fam, 0):
            task = GENERATORS[fam](rng, i, split)
            i += 1
            key = structure_key(task["prompt"])
            if task["prompt_hash"] in avoid or key in avoid or (token_len is not None and token_len(task) > token_budget):
                continue
            avoid.update((task["prompt_hash"], key))
            out.append(task)
            n += 1
    return out
