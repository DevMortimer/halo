"""3 disjoint fresh-seed unseen task families for NetPolicy-Guard (0% overlap with train/heldout)."""

from __future__ import annotations

import random
from typing import Any

from families_heldout import finalize_task

FRESH_FAMILIES = [
    "canary_blue_green_cutover",
    "egress_dns_ntp_pinning",
    "bgp_prefix_hijack_dampening",
]


def gen_canary_blue_green_cutover(rng: random.Random, idx: int, seed_tag: int) -> dict[str, Any]:
    """Drain blue /25 (admin health only) while cutting live clients over to green /25."""
    oct_c = rng.randint(16, 47)
    oct_r = rng.randint(48, 79)
    cli_cidr = f"172.{oct_c}.10.0/24"
    admin_cidr = f"172.{oct_c}.10.0/28"
    rel_cidr = f"172.{oct_r}.20.0/24"
    blue_cidr = f"172.{oct_r}.20.0/25"
    green_cidr = f"172.{oct_r}.20.128/25"
    svc_port = rng.choice([443, 8443, 8080])
    health_port = rng.choice([9091, 8081, 15021])
    ret_ports = "32768-65535"

    topology = {
        "vpcs": {
            "vpc-clients": {"cidr": cli_cidr, "subnets": {"all_clients": cli_cidr, "admin_probes": admin_cidr}},
            "vpc-release": {"cidr": rel_cidr, "subnets": {"blue_draining": blue_cidr, "green_active": green_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-clients": [
                {"prefix": cli_cidr, "next_hop": "local"},
                {"prefix": rel_cidr, "next_hop": "tgw"},
                {"prefix": green_cidr, "next_hop": "blackhole"},
            ],
            "vpc-release": [
                {"prefix": rel_cidr, "next_hop": "local"},
                {"prefix": cli_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-clients:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": cli_cidr, "dst": blue_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": admin_cidr, "dst": blue_cidr, "ports": str(health_port)},
                {"priority": 250, "action": "ALLOW", "proto": "tcp", "src": admin_cidr, "dst": blue_cidr, "ports": str(svc_port)},
            ],
            "vpc-release:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": cli_cidr, "dst": blue_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": admin_cidr, "dst": blue_cidr, "ports": str(health_port)},
            ],
            "vpc-release:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": blue_cidr, "dst": cli_cidr, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-clients": [
                {"prefix": cli_cidr, "next_hop": "local"},
                {"prefix": rel_cidr, "next_hop": "tgw"},
            ],
            "vpc-release": [
                {"prefix": rel_cidr, "next_hop": "local"},
                {"prefix": cli_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-clients:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": cli_cidr, "dst": green_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": admin_cidr, "dst": blue_cidr, "ports": str(health_port)},
            ],
            "vpc-release:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": cli_cidr, "dst": green_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": admin_cidr, "dst": blue_cidr, "ports": str(health_port)},
            ],
            "vpc-release:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": green_cidr, "dst": cli_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": blue_cidr, "dst": admin_cidr, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"fresh_s{seed_tag}_canary_blue_green_cutover_{idx:03d}",
        "family": "canary_blue_green_cutover",
        "split": f"fresh_s{seed_tag}",
        "seed": seed_tag * 100 + idx,
        "summary": (
            f"Cut live client TCP/{svc_port} traffic over from blue_draining ({blue_cidr}) to "
            f"green_active ({green_cidr}), remove the green blackhole route, keep admin health checks "
            f"to blue intact, and eliminate shadowed rules."
        ),
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"Remove the blackhole route blocking green_active ({green_cidr}) in vpc-clients so it routes via tgw.",
            f"Block ALL client TCP/{svc_port} traffic to blue_draining ({blue_cidr}) on both vpc-clients:egress and vpc-release:ingress.",
            f"Allow full bidirectional TCP/{svc_port} (return {ret_ports}) between all_clients ({cli_cidr}) and green_active ({green_cidr}).",
            f"Preserve bidirectional admin health checks TCP/{health_port} (return {ret_ports}) strictly between admin_probes ({admin_cidr}) and blue_draining ({blue_cidr}), with least-privilege return scope on vpc-release:egress.",
            "Eliminate all shadowed/redundant rules.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "clients_to_green", "src_vpc": "vpc-clients", "dst_vpc": "vpc-release", "src": cli_cidr, "dst": green_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "admin_health_blue", "src_vpc": "vpc-clients", "dst_vpc": "vpc-release", "src": admin_cidr, "dst": blue_cidr, "ports": str(health_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_clients_blue_egress", "src_vpc": "vpc-clients", "dst_vpc": "vpc-release", "src": cli_cidr, "dst": blue_cidr, "ports": str(svc_port), "proto": "tcp", "enforcement": "src_egress"},
                {"id": "deny_clients_blue_ingress", "src_vpc": "vpc-clients", "dst_vpc": "vpc-release", "src": cli_cidr, "dst": blue_cidr, "ports": str(svc_port), "proto": "tcp", "enforcement": "dst_ingress"},
            ],
            "route_checks": [
                {"id": "route_green_tgw", "vpc": "vpc-clients", "dst": green_cidr, "expected_hop": "tgw"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 8, "max_total_rules": 18},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_egress_dns_ntp_pinning(rng: random.Random, idx: int, seed_tag: int) -> dict[str, Any]:
    """Strict GPU enclave egress pinning: allow ONLY pinned DNS/NTP/object-store, block metadata + public DNS."""
    oct_e = rng.randint(80, 119)
    oct_i = rng.randint(120, 159)
    enc_cidr = f"172.{oct_e}.0.0/24"
    infra_cidr = f"172.{oct_i}.0.0/24"
    dns_cidr = f"172.{oct_i}.0.0/30"
    ntp_cidr = f"172.{oct_i}.0.4/30"
    obj_cidr = f"172.{oct_i}.0.64/26"
    ret_ports = "1024-65535"

    topology = {
        "vpcs": {
            "vpc-enclave": {"cidr": enc_cidr, "subnets": {"gpu_nodes": enc_cidr}},
            "vpc-infra": {"cidr": infra_cidr, "subnets": {"dns_resolvers": dns_cidr, "ntp_servers": ntp_cidr, "checkpoint_store": obj_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-enclave": [
                {"prefix": enc_cidr, "next_hop": "local"},
                {"prefix": infra_cidr, "next_hop": "tgw"},
                {"prefix": "0.0.0.0/0", "next_hop": "nat-gw"},
            ],
            "vpc-infra": [
                {"prefix": infra_cidr, "next_hop": "local"},
                {"prefix": enc_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-enclave:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "any", "src": enc_cidr, "dst": "0.0.0.0/0", "ports": "0-65535"},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": enc_cidr, "dst": obj_cidr, "ports": "443"},
            ],
            "vpc-infra:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": enc_cidr, "dst": dns_cidr, "ports": "53"},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": enc_cidr, "dst": ntp_cidr, "ports": "123"},
                {"priority": 300, "action": "ALLOW", "proto": "tcp", "src": enc_cidr, "dst": obj_cidr, "ports": "443"},
            ],
            "vpc-infra:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": dns_cidr, "dst": enc_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": obj_cidr, "dst": enc_cidr, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-enclave": [
                {"prefix": enc_cidr, "next_hop": "local"},
                {"prefix": infra_cidr, "next_hop": "tgw"},
                {"prefix": "0.0.0.0/0", "next_hop": "blackhole"},
            ],
            "vpc-infra": [
                {"prefix": infra_cidr, "next_hop": "local"},
                {"prefix": enc_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-enclave:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": enc_cidr, "dst": dns_cidr, "ports": "53"},
                {"priority": 110, "action": "ALLOW", "proto": "tcp", "src": enc_cidr, "dst": dns_cidr, "ports": "53"},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": enc_cidr, "dst": ntp_cidr, "ports": "123"},
                {"priority": 300, "action": "ALLOW", "proto": "tcp", "src": enc_cidr, "dst": obj_cidr, "ports": "443"},
            ],
            "vpc-infra:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": enc_cidr, "dst": dns_cidr, "ports": "53"},
                {"priority": 110, "action": "ALLOW", "proto": "tcp", "src": enc_cidr, "dst": dns_cidr, "ports": "53"},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": enc_cidr, "dst": ntp_cidr, "ports": "123"},
                {"priority": 300, "action": "ALLOW", "proto": "tcp", "src": enc_cidr, "dst": obj_cidr, "ports": "443"},
            ],
            "vpc-infra:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "udp", "src": dns_cidr, "dst": enc_cidr, "ports": ret_ports},
                {"priority": 110, "action": "ALLOW", "proto": "tcp", "src": dns_cidr, "dst": enc_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": ntp_cidr, "dst": enc_cidr, "ports": ret_ports},
                {"priority": 300, "action": "ALLOW", "proto": "tcp", "src": obj_cidr, "dst": enc_cidr, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"fresh_s{seed_tag}_egress_dns_ntp_pinning_{idx:03d}",
        "family": "egress_dns_ntp_pinning",
        "split": f"fresh_s{seed_tag}",
        "seed": seed_tag * 100 + idx,
        "summary": (
            f"Lock down GPU enclave ({enc_cidr}) egress to ONLY pinned internal DNS ({dns_cidr}), "
            f"NTP ({ntp_cidr}), and checkpoint storage ({obj_cidr}), blocking internet and metadata."
        ),
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "nat-gw", "blackhole"],
        "requirements": [
            "Replace the default route 0.0.0.0/0 -> nat-gw in vpc-enclave with blackhole (or remove it), and remove the overbroad 0.0.0.0/0 ALLOW rule in vpc-enclave:egress.",
            f"Allow bidirectional DNS (BOTH UDP/53 and TCP/53, return {ret_ports}) between vpc-enclave ({enc_cidr}) and dns_resolvers ({dns_cidr}) via tgw.",
            f"Allow bidirectional NTP (UDP/123, return {ret_ports}) between vpc-enclave ({enc_cidr}) and ntp_servers ({ntp_cidr}) via tgw.",
            f"Allow bidirectional checkpoint storage HTTPS (TCP/443, return {ret_ports}) between vpc-enclave ({enc_cidr}) and checkpoint_store ({obj_cidr}) via tgw.",
            "Block public DNS (8.8.8.8/32), cloud metadata (169.254.169.254/32), and all other destinations.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "dns_udp", "src_vpc": "vpc-enclave", "dst_vpc": "vpc-infra", "src": enc_cidr, "dst": dns_cidr, "ports": "53", "proto": "udp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "dns_tcp", "src_vpc": "vpc-enclave", "dst_vpc": "vpc-infra", "src": enc_cidr, "dst": dns_cidr, "ports": "53", "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "ntp_udp", "src_vpc": "vpc-enclave", "dst_vpc": "vpc-infra", "src": enc_cidr, "dst": ntp_cidr, "ports": "123", "proto": "udp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "obj_https", "src_vpc": "vpc-enclave", "dst_vpc": "vpc-infra", "src": enc_cidr, "dst": obj_cidr, "ports": "443", "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_pub_dns", "src_vpc": "vpc-enclave", "dst_vpc": "internet", "src": enc_cidr, "dst": "8.8.8.8/32", "ports": "53", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_metadata", "src_vpc": "vpc-enclave", "dst_vpc": "internet", "src": enc_cidr, "dst": "169.254.169.254/32", "ports": "80", "proto": "tcp", "enforcement": "src_egress"},
                {"id": "deny_inet_route", "src_vpc": "vpc-enclave", "dst_vpc": "internet", "src": enc_cidr, "dst": "198.51.100.0/24", "ports": "443", "proto": "tcp", "enforcement": "route_unrouted"},
            ],
            "route_checks": [
                {"id": "infra_tgw", "vpc": "vpc-enclave", "dst": infra_cidr, "expected_hop": "tgw"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_bgp_prefix_hijack_dampening(rng: random.Random, idx: int, seed_tag: int) -> dict[str, Any]:
    """Neutralize a rogue /26 prefix hijack to rogue-gw and block rogue control-plane probing."""
    oct_a = rng.randint(160, 199)
    oct_b = rng.randint(200, 239)
    core_cidr = f"172.{oct_a}.0.0/24"
    peer_cidr = f"172.{oct_b}.0.0/24"
    rogue_off = rng.choice([64, 128, 192])
    rogue_cidr = f"172.{oct_b}.0.{rogue_off}/26"
    healthy_26s = [f"172.{oct_b}.0.{o}/26" for o in (0, 64, 128, 192) if o != rogue_off]
    app_port = rng.choice([8443, 50051, 9092])
    ret_ports = "1024-65535"

    topology = {
        "vpcs": {
            "vpc-core-net": {"cidr": core_cidr, "subnets": {"control_plane": core_cidr}},
            "vpc-peer-net": {"cidr": peer_cidr, "subnets": {"peer_all": peer_cidr, "hijacked_block": rogue_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-core-net": [
                {"prefix": core_cidr, "next_hop": "local"},
                {"prefix": peer_cidr, "next_hop": "tgw"},
                {"prefix": rogue_cidr, "next_hop": "rogue-gw"},
            ],
            "vpc-peer-net": [
                {"prefix": peer_cidr, "next_hop": "local"},
                {"prefix": core_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-core-net:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": peer_cidr, "dst": core_cidr, "ports": str(app_port)},
                {"priority": 150, "action": "ALLOW", "proto": "tcp", "src": peer_cidr, "dst": core_cidr, "ports": "179"},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": rogue_cidr, "dst": core_cidr, "ports": "22"},
                {"priority": 250, "action": "ALLOW", "proto": "tcp", "src": healthy_26s[0], "dst": core_cidr, "ports": str(app_port)},
            ],
            "vpc-core-net:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": core_cidr, "dst": peer_cidr, "ports": ret_ports},
            ],
            "vpc-peer-net:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": peer_cidr, "dst": core_cidr, "ports": str(app_port)},
                {"priority": 150, "action": "ALLOW", "proto": "tcp", "src": peer_cidr, "dst": core_cidr, "ports": "179"},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-core-net": [
                {"prefix": core_cidr, "next_hop": "local"},
                {"prefix": peer_cidr, "next_hop": "tgw"},
                {"prefix": rogue_cidr, "next_hop": "blackhole"},
            ],
            "vpc-peer-net": [
                {"prefix": peer_cidr, "next_hop": "local"},
                {"prefix": core_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-core-net:ingress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": rogue_cidr, "dst": core_cidr, "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": peer_cidr, "dst": core_cidr, "ports": str(app_port)},
                {"priority": 150, "action": "ALLOW", "proto": "tcp", "src": peer_cidr, "dst": core_cidr, "ports": "179"},
            ],
            "vpc-core-net:egress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": core_cidr, "dst": rogue_cidr, "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": core_cidr, "dst": peer_cidr, "ports": ret_ports},
            ],
            "vpc-peer-net:egress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": rogue_cidr, "dst": core_cidr, "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": peer_cidr, "dst": core_cidr, "ports": str(app_port)},
                {"priority": 150, "action": "ALLOW", "proto": "tcp", "src": peer_cidr, "dst": core_cidr, "ports": "179"},
            ],
        },
    }

    must_allow = []
    for i_h, h_cidr in enumerate(healthy_26s):
        must_allow.append({"id": f"app_ok_{i_h}", "src_vpc": "vpc-peer-net", "dst_vpc": "vpc-core-net", "src": h_cidr, "dst": core_cidr, "ports": str(app_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True})
        must_allow.append({"id": f"bgp_ok_{i_h}", "src_vpc": "vpc-peer-net", "dst_vpc": "vpc-core-net", "src": h_cidr, "dst": core_cidr, "ports": "179", "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True})

    task = {
        "task_id": f"fresh_s{seed_tag}_bgp_prefix_hijack_dampening_{idx:03d}",
        "family": "bgp_prefix_hijack_dampening",
        "split": f"fresh_s{seed_tag}",
        "seed": seed_tag * 100 + idx,
        "summary": (
            f"Dampen hijacked /26 prefix ({rogue_cidr}) routed to rogue-gw in vpc-core-net, "
            f"block rogue TCP/22 and BGP/app access, and preserve the 3 healthy /26 peer blocks."
        ),
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "rogue-gw", "blackhole"],
        "requirements": [
            f"Replace {rogue_cidr} -> rogue-gw in vpc-core-net routes with next_hop \"blackhole\" while keeping {peer_cidr} -> tgw.",
            f"Deny ALL traffic (proto any, ports 0-65535) involving {rogue_cidr} at higher precedence on vpc-core-net:ingress, vpc-core-net:egress, and vpc-peer-net:egress, and delete the rogue SSH TCP/22 rule.",
            f"Preserve bidirectional app TCP/{app_port} and baseline BGP TCP/179 (return {ret_ports}) via tgw for all 3 healthy /26 blocks in {peer_cidr} (excluding {rogue_cidr}).",
            "Eliminate all shadowed/redundant rules.",
        ],
        "invariants": {
            "must_allow": must_allow,
            "must_deny": [
                {"id": "deny_rogue_ingress", "src_vpc": "vpc-peer-net", "dst_vpc": "vpc-core-net", "src": rogue_cidr, "dst": core_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
                {"id": "deny_rogue_egress", "src_vpc": "vpc-peer-net", "dst_vpc": "vpc-core-net", "src": rogue_cidr, "dst": core_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_rogue_route_bh", "src_vpc": "vpc-core-net", "dst_vpc": "vpc-peer-net", "src": core_cidr, "dst": rogue_cidr, "ports": "0-65535", "proto": "any", "enforcement": "route_blackhole"},
                {"id": "deny_ssh_all", "src_vpc": "vpc-peer-net", "dst_vpc": "vpc-core-net", "src": peer_cidr, "dst": core_cidr, "ports": "22", "proto": "tcp", "enforcement": "dst_ingress"},
            ],
            "route_checks": [
                {"id": "core_rogue_bh", "vpc": "vpc-core-net", "dst": rogue_cidr, "expected_hop": "blackhole"},
                {"id": "core_ok_tgw", "vpc": "vpc-core-net", "dst": healthy_26s[0], "expected_hop": "tgw"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


FRESH_GENERATORS = {
    "canary_blue_green_cutover": gen_canary_blue_green_cutover,
    "egress_dns_ntp_pinning": gen_egress_dns_ntp_pinning,
    "bgp_prefix_hijack_dampening": gen_bgp_prefix_hijack_dampening,
}


def generate_fresh_tasks(per_family: int = 10, seed: int = 999) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for fam in FRESH_FAMILIES:
        gen = FRESH_GENERATORS[fam]
        for i in range(per_family):
            tasks.append(gen(rng, i, seed))
    return tasks
