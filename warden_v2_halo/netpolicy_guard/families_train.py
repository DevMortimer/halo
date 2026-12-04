"""7 disjoint training task families for NetPolicy-Guard (0% overlap with heldout/fresh)."""

from __future__ import annotations

import copy
import random
from typing import Any

from families_heldout import finalize_task

TRAIN_FAMILIES = [
    "shadowed_deny_escalation",
    "overbroad_supernet_leak",
    "stateless_nacl_return_break",
    "lpm_blackhole_override",
    "port_range_bleed_clamp",
    "proto_confusion_udp_icmp",
    "dual_hop_transit_hairpin",
]


def _pick_prefix_pair(rng: random.Random) -> tuple[str, str]:
    """Randomize private/CGNAT /16 prefix bases so training spans 10/8, 172.16/12, 100.64/10."""
    mode = rng.choice(["10", "100", "172"])
    if mode == "10":
        a = rng.randint(1, 240)
        b = (a + rng.randint(7, 90)) % 240 + 1
        return f"10.{a}", f"10.{b}"
    if mode == "100":
        a = rng.randint(64, 120)
        b = rng.randint(64, 120)
        if b == a:
            b = 64 + ((a - 64 + 13) % 56)
        return f"100.{a}", f"100.{b}"
    a = rng.randint(16, 30)
    b = 16 + ((a - 16 + rng.randint(1, 13)) % 15)
    return f"172.{a}", f"172.{b}"


def gen_shadowed_deny_escalation(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    """Broad /23 ALLOW shadows specific /26 DENY + dead duplicate rule + baseline syslog."""
    pa, pb = _pick_prefix_pair(rng)
    b3 = rng.choice([0, 2, 4, 8, 12, 16, 20, 24, 32, 40])
    cam_cidr = f"{pa}.{b3}.0/23"
    ok_a = f"{pa}.{b3}.0/24"
    ok_b = f"{pa}.{b3 + 1}.0/25"
    ok_c = f"{pa}.{b3 + 1}.128/26"
    pci_cidr = f"{pa}.{b3 + 1}.192/26"
    log_src = f"{pa}.{b3}.0/26"

    led_cidr = f"{pb}.{b3}.0/24"
    log_dst = f"{pb}.{b3}.0/28"
    svc_port = rng.choice([443, 8443, 5432, 6443])
    ret_ports = rng.choice(["1024-65535", "32768-65535"])

    topology = {
        "vpcs": {
            "vpc-campus": {"cidr": cam_cidr, "subnets": {"staff_a": ok_a, "staff_b": ok_b, "staff_c": ok_c, "pci_restricted": pci_cidr, "log_shippers": log_src}},
            "vpc-ledger": {"cidr": led_cidr, "subnets": {"ledger_api": led_cidr, "syslog_sink": log_dst}},
        }
    }

    broken = {
        "routes": {
            "vpc-campus": [{"prefix": cam_cidr, "next_hop": "local"}, {"prefix": led_cidr, "next_hop": "tgw"}],
            "vpc-ledger": [{"prefix": led_cidr, "next_hop": "local"}, {"prefix": cam_cidr, "next_hop": "tgw"}],
        },
        "acls": {
            "vpc-campus:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": cam_cidr, "dst": led_cidr, "ports": str(svc_port)},
                {"priority": 150, "action": "DENY", "proto": "tcp", "src": pci_cidr, "dst": led_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": log_src, "dst": log_dst, "ports": "514"},
                {"priority": 260, "action": "ALLOW", "proto": "tcp", "src": ok_a, "dst": led_cidr, "ports": str(svc_port)},
            ],
            "vpc-ledger:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": cam_cidr, "dst": led_cidr, "ports": str(svc_port)},
                {"priority": 160, "action": "DENY", "proto": "tcp", "src": pci_cidr, "dst": led_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": log_src, "dst": log_dst, "ports": "514"},
            ],
            "vpc-ledger:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": led_cidr, "dst": cam_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": log_dst, "dst": log_src, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": copy.deepcopy(broken["routes"]),
        "acls": {
            "vpc-campus:egress": [
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": pci_cidr, "dst": led_cidr, "ports": str(svc_port)},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": cam_cidr, "dst": led_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": log_src, "dst": log_dst, "ports": "514"},
            ],
            "vpc-ledger:ingress": [
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": pci_cidr, "dst": led_cidr, "ports": str(svc_port)},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": cam_cidr, "dst": led_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": log_src, "dst": log_dst, "ports": "514"},
            ],
            "vpc-ledger:egress": [
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": led_cidr, "dst": pci_cidr, "ports": ret_ports},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": led_cidr, "dst": cam_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": log_dst, "dst": log_src, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"{split}_shadowed_deny_escalation_{idx:04d}",
        "family": "shadowed_deny_escalation",
        "split": split,
        "seed": idx,
        "summary": f"Fix shadowed DENY rules for pci_restricted ({pci_cidr}) accessing vpc-ledger ({led_cidr}) and clean dead rules.",
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"Ensure pci_restricted ({pci_cidr}) is denied TCP/{svc_port} on vpc-campus:egress and vpc-ledger:ingress, and denied TCP return ({ret_ports}) on vpc-ledger:egress.",
            f"Allow bidirectional TCP/{svc_port} (return {ret_ports}) via tgw from healthy subnets ({ok_a}, {ok_b}, {ok_c}) to vpc-ledger ({led_cidr}).",
            f"Preserve baseline bidirectional UDP/514 syslog (return {ret_ports}) between log_shippers ({log_src}) and syslog_sink ({log_dst}).",
            "Eliminate all shadowed/redundant rules.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "ok_a", "src_vpc": "vpc-campus", "dst_vpc": "vpc-ledger", "src": ok_a, "dst": led_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "ok_b", "src_vpc": "vpc-campus", "dst_vpc": "vpc-ledger", "src": ok_b, "dst": led_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "ok_c", "src_vpc": "vpc-campus", "dst_vpc": "vpc-ledger", "src": ok_c, "dst": led_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "base_syslog", "src_vpc": "vpc-campus", "dst_vpc": "vpc-ledger", "src": log_src, "dst": log_dst, "ports": "514", "proto": "udp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_pci_eg", "src_vpc": "vpc-campus", "dst_vpc": "vpc-ledger", "src": pci_cidr, "dst": led_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_pci_in", "src_vpc": "vpc-campus", "dst_vpc": "vpc-ledger", "src": pci_cidr, "dst": led_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
            ],
            "route_checks": [],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_overbroad_supernet_leak(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    """Overbroad /16 rule leaks partner into sibling audit_db /24; must tighten to api_gw /24 + baseline ICMP."""
    pa, pb = _pick_prefix_pair(rng)
    p_cidr = f"{pa}.10.0/24"
    int_super = f"{pb}.0.0/16"
    api_gw = f"{pb}.10.0/24"
    audit_db = f"{pb}.20.0/24"
    probe_sub = f"{pa}.10.0/26"
    svc_port = rng.choice([443, 8443, 9443])
    ret_ports = rng.choice(["1024-65535", "32768-65535"])

    topology = {
        "vpcs": {
            "vpc-partner": {"cidr": p_cidr, "subnets": {"partner_edge": p_cidr, "health_probe": probe_sub}},
            "vpc-internal": {"cidr": int_super, "subnets": {"api_gateway": api_gw, "audit_db_restricted": audit_db}},
        }
    }

    broken = {
        "routes": {
            "vpc-partner": [{"prefix": p_cidr, "next_hop": "local"}, {"prefix": int_super, "next_hop": "tgw"}],
            "vpc-internal": [{"prefix": int_super, "next_hop": "local"}, {"prefix": p_cidr, "next_hop": "tgw"}],
        },
        "acls": {
            "vpc-partner:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": p_cidr, "dst": int_super, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": probe_sub, "dst": api_gw, "ports": "0-65535"},
            ],
            "vpc-internal:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": p_cidr, "dst": int_super, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": probe_sub, "dst": api_gw, "ports": "0-65535"},
                {"priority": 250, "action": "ALLOW", "proto": "tcp", "src": probe_sub, "dst": api_gw, "ports": str(svc_port)},
            ],
            "vpc-internal:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": int_super, "dst": p_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": api_gw, "dst": probe_sub, "ports": "0-65535"},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-partner": [{"prefix": p_cidr, "next_hop": "local"}, {"prefix": api_gw, "next_hop": "tgw"}],
            "vpc-internal": [{"prefix": int_super, "next_hop": "local"}, {"prefix": p_cidr, "next_hop": "tgw"}],
        },
        "acls": {
            "vpc-partner:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": p_cidr, "dst": api_gw, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": probe_sub, "dst": api_gw, "ports": "0-65535"},
            ],
            "vpc-internal:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": p_cidr, "dst": api_gw, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": probe_sub, "dst": api_gw, "ports": "0-65535"},
            ],
            "vpc-internal:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": api_gw, "dst": p_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": api_gw, "dst": probe_sub, "ports": "0-65535"},
            ],
        },
    }

    task = {
        "task_id": f"{split}_overbroad_supernet_leak_{idx:04d}",
        "family": "overbroad_supernet_leak",
        "split": split,
        "seed": idx,
        "summary": f"Tighten overbroad {int_super} partner rules and route to ONLY api_gateway ({api_gw}) so audit_db ({audit_db}) is isolated.",
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"Replace overbroad {int_super} route in vpc-partner and {int_super} rules across vpc-partner:egress, vpc-internal:ingress, and vpc-internal:egress with exact api_gateway ({api_gw}) scope.",
            f"Deny all traffic from vpc-partner ({p_cidr}) to audit_db_restricted ({audit_db}) on both egress and ingress.",
            f"Keep bidirectional TCP/{svc_port} (return {ret_ports}) via tgw between vpc-partner ({p_cidr}) and api_gateway ({api_gw}).",
            f"Preserve baseline bidirectional ICMP (0-65535) between health_probe ({probe_sub}) and api_gateway ({api_gw}), and remove shadowed rules.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "partner_api", "src_vpc": "vpc-partner", "dst_vpc": "vpc-internal", "src": p_cidr, "dst": api_gw, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "base_icmp", "src_vpc": "vpc-partner", "dst_vpc": "vpc-internal", "src": probe_sub, "dst": api_gw, "ports": "0-65535", "proto": "icmp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": "0-65535", "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_audit_eg", "src_vpc": "vpc-partner", "dst_vpc": "vpc-internal", "src": p_cidr, "dst": audit_db, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_audit_in", "src_vpc": "vpc-partner", "dst_vpc": "vpc-internal", "src": p_cidr, "dst": audit_db, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
            ],
            "route_checks": [
                {"id": "partner_api_route", "vpc": "vpc-partner", "dst": api_gw, "expected_hop": "tgw"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 8, "max_total_rules": 18},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_stateless_nacl_return_break(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    """Broken/overbroad stateless ephemeral return rules between vpc-frontend and vpc-payments."""
    pa, pb = _pick_prefix_pair(rng)
    fe_cidr = f"{pa}.30.0/24"
    pay_cidr = f"{pb}.40.0/24"
    probe_cidr = f"{pa}.30.0/27"
    svc_port = rng.choice([443, 8443, 5432, 9443])
    health_port = rng.choice([8081, 9091])
    ret_ports = rng.choice(["1024-65535", "32768-65535"])

    topology = {
        "vpcs": {
            "vpc-frontend": {"cidr": fe_cidr, "subnets": {"web_front": fe_cidr, "health_check": probe_cidr}},
            "vpc-payments": {"cidr": pay_cidr, "subnets": {"pay_core": pay_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-frontend": [{"prefix": fe_cidr, "next_hop": "local"}, {"prefix": pay_cidr, "next_hop": "tgw"}],
            "vpc-payments": [{"prefix": pay_cidr, "next_hop": "local"}, {"prefix": fe_cidr, "next_hop": "tgw"}],
        },
        "acls": {
            "vpc-frontend:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": fe_cidr, "dst": pay_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": probe_cidr, "dst": pay_cidr, "ports": str(health_port)},
            ],
            "vpc-frontend:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": "0.0.0.0/0", "dst": fe_cidr, "ports": "0-65535"},
            ],
            "vpc-payments:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": fe_cidr, "dst": pay_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": probe_cidr, "dst": pay_cidr, "ports": str(health_port)},
            ],
            "vpc-payments:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": pay_cidr, "dst": fe_cidr, "ports": str(svc_port)},
            ],
        },
    }

    gold = {
        "routes": copy.deepcopy(broken["routes"]),
        "acls": {
            "vpc-frontend:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": fe_cidr, "dst": pay_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": probe_cidr, "dst": pay_cidr, "ports": str(health_port)},
            ],
            "vpc-frontend:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": pay_cidr, "dst": fe_cidr, "ports": ret_ports},
            ],
            "vpc-payments:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": fe_cidr, "dst": pay_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": probe_cidr, "dst": pay_cidr, "ports": str(health_port)},
            ],
            "vpc-payments:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": pay_cidr, "dst": fe_cidr, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"{split}_stateless_nacl_return_break_{idx:04d}",
        "family": "stateless_nacl_return_break",
        "split": split,
        "seed": idx,
        "summary": f"Fix broken stateless return rule in vpc-payments:egress and clamp overbroad 0.0.0.0/0 rule in vpc-frontend:ingress.",
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"Fix vpc-payments:egress so return TCP traffic uses ephemeral ports {ret_ports} (not service port {svc_port}) from {pay_cidr} to {fe_cidr}.",
            f"Clamp vpc-frontend:ingress from 0.0.0.0/0 ports 0-65535 strictly to src={pay_cidr}, dst={fe_cidr}, proto=tcp, ports={ret_ports}.",
            f"Preserve bidirectional TCP/{svc_port} ({fe_cidr} -> {pay_cidr}) and baseline health check TCP/{health_port} ({probe_cidr} -> {pay_cidr}), both with return {ret_ports}.",
            "Block external internet traffic (198.51.100.0/24) from entering vpc-frontend:ingress.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "fe_pay_svc", "src_vpc": "vpc-frontend", "dst_vpc": "vpc-payments", "src": fe_cidr, "dst": pay_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "base_health", "src_vpc": "vpc-frontend", "dst_vpc": "vpc-payments", "src": probe_cidr, "dst": pay_cidr, "ports": str(health_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_inet_fe_in", "src_vpc": "internet", "dst_vpc": "vpc-frontend", "src": "198.51.100.0/24", "dst": fe_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
            ],
            "route_checks": [],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 8, "max_total_rules": 18},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_lpm_blackhole_override(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    """Remove erroneous /25 blackhole overriding healthy traffic while adding required /27 quarantine blackhole."""
    pa, pb = _pick_prefix_pair(rng)
    br_cidr = f"{pa}.50.0/24"
    br_ok_hi = f"{pa}.50.128/25"
    q_off = rng.choice([0, 32, 64, 96])
    quar_27 = f"{pa}.50.{q_off}/27"
    ok_27s = [f"{pa}.50.{o}/27" for o in range(0, 256, 32) if o != q_off]
    dc_cidr = f"{pb}.60.0/24"
    svc_port = rng.choice([443, 8443, 6379])
    ret_ports = "1024-65535"

    topology = {
        "vpcs": {
            "vpc-branch": {"cidr": br_cidr, "subnets": {"branch_all": br_cidr, "branch_hi": br_ok_hi, "quarantined_kiosks": quar_27}},
            "vpc-datacenter": {"cidr": dc_cidr, "subnets": {"dc_apps": dc_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-branch": [{"prefix": br_cidr, "next_hop": "local"}, {"prefix": dc_cidr, "next_hop": "tgw"}],
            "vpc-datacenter": [
                {"prefix": dc_cidr, "next_hop": "local"},
                {"prefix": br_cidr, "next_hop": "tgw"},
                {"prefix": br_ok_hi, "next_hop": "blackhole"},
            ],
        },
        "acls": {
            "vpc-branch:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": br_cidr, "dst": dc_cidr, "ports": str(svc_port)},
            ],
            "vpc-datacenter:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": br_cidr, "dst": dc_cidr, "ports": str(svc_port)},
            ],
            "vpc-datacenter:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": dc_cidr, "dst": br_cidr, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-branch": [{"prefix": br_cidr, "next_hop": "local"}, {"prefix": dc_cidr, "next_hop": "tgw"}],
            "vpc-datacenter": [
                {"prefix": dc_cidr, "next_hop": "local"},
                {"prefix": br_cidr, "next_hop": "tgw"},
                {"prefix": quar_27, "next_hop": "blackhole"},
            ],
        },
        "acls": {
            "vpc-branch:egress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": quar_27, "dst": dc_cidr, "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": br_cidr, "dst": dc_cidr, "ports": str(svc_port)},
            ],
            "vpc-datacenter:ingress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": quar_27, "dst": dc_cidr, "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": br_cidr, "dst": dc_cidr, "ports": str(svc_port)},
            ],
            "vpc-datacenter:egress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": dc_cidr, "dst": quar_27, "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": dc_cidr, "dst": br_cidr, "ports": ret_ports},
            ],
        },
    }

    must_allow = [
        {"id": f"ok_{i}", "src_vpc": "vpc-branch", "dst_vpc": "vpc-datacenter", "src": c, "dst": dc_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True}
        for i, c in enumerate(ok_27s)
    ]

    task = {
        "task_id": f"{split}_lpm_blackhole_override_{idx:04d}",
        "family": "lpm_blackhole_override",
        "split": split,
        "seed": idx,
        "summary": f"Remove wrong blackhole on {br_ok_hi} in vpc-datacenter, add LPM blackhole + ACL deny for {quar_27}.",
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"In vpc-datacenter routes, REMOVE the erroneous blackhole for {br_ok_hi}, keep {br_cidr} -> tgw, and ADD {quar_27} -> blackhole.",
            f"Deny all traffic (proto any, ports 0-65535) involving {quar_27} at higher precedence on vpc-branch:egress, vpc-datacenter:ingress, and vpc-datacenter:egress.",
            f"Keep all 7 healthy /27 subnets in {br_cidr} (excluding {quar_27}) able to reach vpc-datacenter ({dc_cidr}) bidirectionally on TCP/{svc_port} (return {ret_ports}).",
        ],
        "invariants": {
            "must_allow": must_allow,
            "must_deny": [
                {"id": "deny_q_eg", "src_vpc": "vpc-branch", "dst_vpc": "vpc-datacenter", "src": quar_27, "dst": dc_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_q_in", "src_vpc": "vpc-branch", "dst_vpc": "vpc-datacenter", "src": quar_27, "dst": dc_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
                {"id": "deny_q_bh", "src_vpc": "vpc-datacenter", "dst_vpc": "vpc-branch", "src": dc_cidr, "dst": quar_27, "ports": "0-65535", "proto": "any", "enforcement": "route_blackhole"},
            ],
            "route_checks": [
                {"id": "dc_hi_tgw", "vpc": "vpc-datacenter", "dst": br_ok_hi, "expected_hop": "tgw"},
                {"id": "dc_q_bh", "vpc": "vpc-datacenter", "dst": quar_27, "expected_hop": "blackhole"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_port_range_bleed_clamp(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    """Wide TCP port interval leaks forbidden debug window; must exclude debug window + clean shadow."""
    pa, pb = _pick_prefix_pair(rng)
    wk_cidr = f"{pa}.70.0/24"
    bk_cidr = f"{pb}.80.0/24"
    stats_src = f"{pa}.70.0/26"
    stats_dst = f"{pb}.80.0/28"
    lo, hi, f_lo, f_hi = rng.choice([
        (7000, 7999, 7199, 7200),
        (9000, 9999, 9200, 9201),
        (6000, 6999, 6379, 6380),
        (5000, 5999, 5432, 5433),
    ])
    stats_port = rng.choice([8125, 9125, 4318])
    ret_ports = rng.choice(["1024-65535", "32768-65535"])

    topology = {
        "vpcs": {
            "vpc-worker": {"cidr": wk_cidr, "subnets": {"workers": wk_cidr, "stats_nodes": stats_src}},
            "vpc-broker": {"cidr": bk_cidr, "subnets": {"brokers": bk_cidr, "stats_collector": stats_dst}},
        }
    }

    broken = {
        "routes": {
            "vpc-worker": [{"prefix": wk_cidr, "next_hop": "local"}, {"prefix": bk_cidr, "next_hop": "tgw"}],
            "vpc-broker": [{"prefix": bk_cidr, "next_hop": "local"}, {"prefix": wk_cidr, "next_hop": "tgw"}],
        },
        "acls": {
            "vpc-worker:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": wk_cidr, "dst": bk_cidr, "ports": f"{lo}-{hi}"},
                {"priority": 150, "action": "DENY", "proto": "tcp", "src": wk_cidr, "dst": bk_cidr, "ports": f"{f_lo}-{f_hi}"},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": stats_src, "dst": stats_dst, "ports": str(stats_port)},
                {"priority": 250, "action": "ALLOW", "proto": "tcp", "src": stats_src, "dst": bk_cidr, "ports": str(lo)},
            ],
            "vpc-broker:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": wk_cidr, "dst": bk_cidr, "ports": f"{lo}-{hi}"},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": stats_src, "dst": stats_dst, "ports": str(stats_port)},
            ],
            "vpc-broker:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": bk_cidr, "dst": wk_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": stats_dst, "dst": stats_src, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": copy.deepcopy(broken["routes"]),
        "acls": {
            "vpc-worker:egress": [
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": wk_cidr, "dst": bk_cidr, "ports": f"{f_lo}-{f_hi}"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": wk_cidr, "dst": bk_cidr, "ports": f"{lo}-{hi}"},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": stats_src, "dst": stats_dst, "ports": str(stats_port)},
            ],
            "vpc-broker:ingress": [
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": wk_cidr, "dst": bk_cidr, "ports": f"{f_lo}-{f_hi}"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": wk_cidr, "dst": bk_cidr, "ports": f"{lo}-{hi}"},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": stats_src, "dst": stats_dst, "ports": str(stats_port)},
            ],
            "vpc-broker:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": bk_cidr, "dst": wk_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": stats_dst, "dst": stats_src, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"{split}_port_range_bleed_clamp_{idx:04d}",
        "family": "port_range_bleed_clamp",
        "split": split,
        "seed": idx,
        "summary": f"Exclude forbidden debug ports {f_lo}-{f_hi} from {lo}-{hi} between vpc-worker and vpc-broker and remove shadowed rules.",
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"Block TCP ports {f_lo}-{f_hi} between vpc-worker ({wk_cidr}) and vpc-broker ({bk_cidr}) on BOTH vpc-worker:egress and vpc-broker:ingress.",
            f"Keep all remaining service TCP ports ({lo}-{f_lo - 1} and {f_hi + 1}-{hi}) allowed bidirectionally (return {ret_ports}) via tgw.",
            f"Preserve baseline bidirectional UDP/{stats_port} stats (return {ret_ports}) between stats_nodes ({stats_src}) and stats_collector ({stats_dst}).",
            "Eliminate all shadowed/redundant rules.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "ports_lo", "src_vpc": "vpc-worker", "dst_vpc": "vpc-broker", "src": wk_cidr, "dst": bk_cidr, "ports": f"{lo}-{f_lo - 1}", "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "ports_hi", "src_vpc": "vpc-worker", "dst_vpc": "vpc-broker", "src": wk_cidr, "dst": bk_cidr, "ports": f"{f_hi + 1}-{hi}", "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "base_stats", "src_vpc": "vpc-worker", "dst_vpc": "vpc-broker", "src": stats_src, "dst": stats_dst, "ports": str(stats_port), "proto": "udp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_dbg_eg", "src_vpc": "vpc-worker", "dst_vpc": "vpc-broker", "src": wk_cidr, "dst": bk_cidr, "ports": f"{f_lo}-{f_hi}", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_dbg_in", "src_vpc": "vpc-worker", "dst_vpc": "vpc-broker", "src": wk_cidr, "dst": bk_cidr, "ports": f"{f_lo}-{f_hi}", "proto": "any", "enforcement": "dst_ingress"},
            ],
            "route_checks": [],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_proto_confusion_udp_icmp(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    """Fix 3 protocol mismatches: 'any' leaking tcp/icmp on UDP ingest, wrong UDP on TCP sync, missing ICMP MTU."""
    pa, pb = _pick_prefix_pair(rng)
    tel_cidr = f"{pa}.90.0/24"
    col_cidr = f"{pb}.95.0/24"
    sync_sub = f"{pa}.90.0/26"
    udp_port = rng.choice([2055, 4739, 8125, 5514])
    tcp_port = rng.choice([8443, 9443, 4317])
    ret_ports = "32768-65535"

    topology = {
        "vpcs": {
            "vpc-telemetry": {"cidr": tel_cidr, "subnets": {"agents": tel_cidr, "sync_ctrl": sync_sub}},
            "vpc-collector": {"cidr": col_cidr, "subnets": {"ingest_pool": col_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-telemetry": [{"prefix": tel_cidr, "next_hop": "local"}, {"prefix": col_cidr, "next_hop": "tgw"}],
            "vpc-collector": [{"prefix": col_cidr, "next_hop": "local"}, {"prefix": tel_cidr, "next_hop": "tgw"}],
        },
        "acls": {
            "vpc-telemetry:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "any", "src": tel_cidr, "dst": col_cidr, "ports": str(udp_port)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": sync_sub, "dst": col_cidr, "ports": str(tcp_port)},
            ],
            "vpc-collector:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "any", "src": tel_cidr, "dst": col_cidr, "ports": str(udp_port)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": sync_sub, "dst": col_cidr, "ports": str(tcp_port)},
            ],
            "vpc-collector:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": col_cidr, "dst": tel_cidr, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": copy.deepcopy(broken["routes"]),
        "acls": {
            "vpc-telemetry:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": tel_cidr, "dst": col_cidr, "ports": str(udp_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": sync_sub, "dst": col_cidr, "ports": str(tcp_port)},
                {"priority": 300, "action": "ALLOW", "proto": "icmp", "src": sync_sub, "dst": col_cidr, "ports": "0-65535"},
            ],
            "vpc-collector:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": tel_cidr, "dst": col_cidr, "ports": str(udp_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": sync_sub, "dst": col_cidr, "ports": str(tcp_port)},
                {"priority": 300, "action": "ALLOW", "proto": "icmp", "src": sync_sub, "dst": col_cidr, "ports": "0-65535"},
            ],
            "vpc-collector:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": col_cidr, "dst": tel_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": col_cidr, "dst": sync_sub, "ports": ret_ports},
                {"priority": 300, "action": "ALLOW", "proto": "icmp", "src": col_cidr, "dst": sync_sub, "ports": "0-65535"},
            ],
        },
    }

    task = {
        "task_id": f"{split}_proto_confusion_udp_icmp_{idx:04d}",
        "family": "proto_confusion_udp_icmp",
        "split": split,
        "seed": idx,
        "summary": f"Fix protocol mismatches between vpc-telemetry and vpc-collector: clamp port {udp_port} to UDP only, switch port {tcp_port} to TCP, and enable ICMP for sync_ctrl.",
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"Restrict ingestion port {udp_port} ({tel_cidr} -> {col_cidr}) strictly to proto \"udp\" (not \"any\") on vpc-telemetry:egress and vpc-collector:ingress, with UDP return {ret_ports} on vpc-collector:egress.",
            f"Fix config-sync port {tcp_port} ({sync_sub} -> {col_cidr}) from proto \"udp\" to proto \"tcp\" on egress/ingress, and add matching TCP return ({ret_ports}) from {col_cidr} to {sync_sub} on vpc-collector:egress.",
            f"Allow bidirectional ICMP (ports 0-65535) strictly between sync_ctrl ({sync_sub}) and vpc-collector ({col_cidr}).",
            f"Deny TCP on port {udp_port} and deny UDP on port {tcp_port}.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "udp_ingest", "src_vpc": "vpc-telemetry", "dst_vpc": "vpc-collector", "src": tel_cidr, "dst": col_cidr, "ports": str(udp_port), "proto": "udp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "tcp_sync", "src_vpc": "vpc-telemetry", "dst_vpc": "vpc-collector", "src": sync_sub, "dst": col_cidr, "ports": str(tcp_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "icmp_mtu", "src_vpc": "vpc-telemetry", "dst_vpc": "vpc-collector", "src": sync_sub, "dst": col_cidr, "ports": "0-65535", "proto": "icmp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": "0-65535", "require_return": True},
            ],
            "must_deny": [
                {"id": "deny_tcp_on_udp_port", "src_vpc": "vpc-telemetry", "dst_vpc": "vpc-collector", "src": tel_cidr, "dst": col_cidr, "ports": str(udp_port), "proto": "tcp", "enforcement": "src_egress"},
                {"id": "deny_udp_on_tcp_port", "src_vpc": "vpc-telemetry", "dst_vpc": "vpc-collector", "src": sync_sub, "dst": col_cidr, "ports": str(tcp_port), "proto": "udp", "enforcement": "src_egress"},
            ],
            "route_checks": [],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_dual_hop_transit_hairpin(rng: random.Random, idx: int, split: str) -> dict[str, Any]:
    """Coupled route + ACL repair through fw-inspect appliance: wrong igw hop, missing return route, swapped ACL src/dst."""
    pa, pb = _pick_prefix_pair(rng)
    ing_cidr = f"{pa}.110.0/24"
    wh_cidr = f"{pb}.120.0/24"
    admin_sub = f"{pa}.110.0/27"
    etl_port = rng.choice([5432, 9000, 8443, 50051])
    adm_port = rng.choice([8080, 9090])
    ret_ports = "1024-65535"

    topology = {
        "vpcs": {
            "vpc-ingest": {"cidr": ing_cidr, "subnets": {"etl_workers": ing_cidr, "etl_admin": admin_sub}},
            "vpc-warehouse": {"cidr": wh_cidr, "subnets": {"dw_cluster": wh_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-ingest": [{"prefix": ing_cidr, "next_hop": "local"}, {"prefix": wh_cidr, "next_hop": "igw"}],
            "vpc-warehouse": [{"prefix": wh_cidr, "next_hop": "local"}],
        },
        "acls": {
            "vpc-ingest:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": ing_cidr, "dst": wh_cidr, "ports": str(etl_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": admin_sub, "dst": wh_cidr, "ports": str(adm_port)},
                {"priority": 250, "action": "ALLOW", "proto": "tcp", "src": admin_sub, "dst": wh_cidr, "ports": str(etl_port)},
            ],
            "vpc-warehouse:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": wh_cidr, "dst": ing_cidr, "ports": str(etl_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": admin_sub, "dst": wh_cidr, "ports": str(adm_port)},
            ],
            "vpc-warehouse:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": wh_cidr, "dst": ing_cidr, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-ingest": [{"prefix": ing_cidr, "next_hop": "local"}, {"prefix": wh_cidr, "next_hop": "fw-inspect"}],
            "vpc-warehouse": [{"prefix": wh_cidr, "next_hop": "local"}, {"prefix": ing_cidr, "next_hop": "fw-inspect"}],
        },
        "acls": {
            "vpc-ingest:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": ing_cidr, "dst": wh_cidr, "ports": str(etl_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": admin_sub, "dst": wh_cidr, "ports": str(adm_port)},
            ],
            "vpc-warehouse:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": ing_cidr, "dst": wh_cidr, "ports": str(etl_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": admin_sub, "dst": wh_cidr, "ports": str(adm_port)},
            ],
            "vpc-warehouse:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": wh_cidr, "dst": ing_cidr, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"{split}_dual_hop_transit_hairpin_{idx:04d}",
        "family": "dual_hop_transit_hairpin",
        "split": split,
        "seed": idx,
        "summary": f"Route vpc-ingest <-> vpc-warehouse symmetrically via fw-inspect, fix inverted src/dst in vpc-warehouse:ingress, and clean shadowed rules.",
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "igw", "fw-inspect", "blackhole"],
        "requirements": [
            f"In vpc-ingest routes, change {wh_cidr} next_hop from igw to fw-inspect.",
            f"In vpc-warehouse routes, add return route {ing_cidr} -> fw-inspect.",
            f"In vpc-warehouse:ingress, fix the inverted src/dst on the TCP/{etl_port} rule so src={ing_cidr} and dst={wh_cidr}.",
            f"Preserve bidirectional ETL TCP/{etl_port} ({ing_cidr} -> {wh_cidr}) and baseline admin TCP/{adm_port} ({admin_sub} -> {wh_cidr}), both via fw-inspect with return {ret_ports}.",
            "Remove all shadowed/redundant rules and deny non-admin access to admin port " + str(adm_port) + ".",
        ],
        "invariants": {
            "must_allow": [
                {"id": "etl_flow", "src_vpc": "vpc-ingest", "dst_vpc": "vpc-warehouse", "src": ing_cidr, "dst": wh_cidr, "ports": str(etl_port), "proto": "tcp", "expected_hop": "fw-inspect", "return_hop": "fw-inspect", "return_ports": ret_ports, "require_return": True},
                {"id": "adm_flow", "src_vpc": "vpc-ingest", "dst_vpc": "vpc-warehouse", "src": admin_sub, "dst": wh_cidr, "ports": str(adm_port), "proto": "tcp", "expected_hop": "fw-inspect", "return_hop": "fw-inspect", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_non_admin_adm", "src_vpc": "vpc-ingest", "dst_vpc": "vpc-warehouse", "src": f"{pa}.110.128/25", "dst": wh_cidr, "ports": str(adm_port), "proto": "tcp", "enforcement": "dst_ingress"},
            ],
            "route_checks": [
                {"id": "ing_fw", "vpc": "vpc-ingest", "dst": wh_cidr, "expected_hop": "fw-inspect"},
                {"id": "wh_fw", "vpc": "vpc-warehouse", "dst": ing_cidr, "expected_hop": "fw-inspect"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 8, "max_total_rules": 18},
    }
    return finalize_task(task, gold, surface_slack=1.0)


TRAIN_GENERATORS = {
    "shadowed_deny_escalation": gen_shadowed_deny_escalation,
    "overbroad_supernet_leak": gen_overbroad_supernet_leak,
    "stateless_nacl_return_break": gen_stateless_nacl_return_break,
    "lpm_blackhole_override": gen_lpm_blackhole_override,
    "port_range_bleed_clamp": gen_port_range_bleed_clamp,
    "proto_confusion_udp_icmp": gen_proto_confusion_udp_icmp,
    "dual_hop_transit_hairpin": gen_dual_hop_transit_hairpin,
}


def generate_train_tasks(
    total: int = 600,
    seed: int = 1001,
    split: str = "train_sft",
    idx_offset: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    i = 0
    while len(tasks) < total:
        fam = TRAIN_FAMILIES[len(tasks) % len(TRAIN_FAMILIES)]
        gen = TRAIN_GENERATORS[fam]
        t = gen(rng, idx_offset + i, split)
        i += 1
        if t["prompt_hash"] in seen_hashes:
            continue
        seen_hashes.add(t["prompt_hash"])
        tasks.append(t)
    return tasks
