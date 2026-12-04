"""5 disjoint held-out task families for NetPolicy-Guard (0% overlap with train/fresh)."""

from __future__ import annotations

import copy
import random
from typing import Any

from common import build_prompt_messages, format_gold_completion, prompt_sha256
from verifier import compute_acl_surfaces, verify_completion

HELDOUT_FAMILIES = [
    "cidr_complement_carveout",
    "multi_tier_dmz_isolation",
    "egress_exfil_quarantine",
    "asymmetric_peering_mesh",
    "priority_inversion_cascade",
]


def finalize_task(
    task: dict[str, Any],
    gold_config: dict[str, Any],
    surface_slack: float = 1.0,
) -> dict[str, Any]:
    """Attach exact least-privilege surface limits from gold_config and self-verify."""
    surfaces = compute_acl_surfaces(gold_config, task)
    task["hygiene"]["max_acl_surface"] = {
        k: int(v * surface_slack) for k, v in surfaces.items()
    }
    task["gold_config"] = gold_config
    task["gold_completion"] = format_gold_completion(gold_config)
    msgs = build_prompt_messages(task)
    task["prompt"] = msgs
    task["prompt_hash"] = prompt_sha256(msgs)

    g_res = verify_completion(gold_config, task)
    if not g_res["passed"]:
        raise RuntimeError(f"Gold config failed verifier for {task['task_id']}: {g_res}")
    b_res = verify_completion(task["broken_config"], task)
    if b_res["passed"]:
        raise RuntimeError(f"Broken config passed verifier for {task['task_id']}: {b_res}")
    return task


def gen_cidr_complement_carveout(rng: random.Random, idx: int) -> dict[str, Any]:
    """Carve /24 guest and /25 sandbox out of /22 corporate block + fix blackhole route."""
    oct_a = rng.randint(20, 69)
    oct_b = rng.randint(70, 119)
    base_3rd = rng.choice([0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64])
    corp_cidr = f"10.{oct_a}.{base_3rd}.0/22"
    guest_cidr = f"10.{oct_a}.{base_3rd + 2}.0/24"
    sandbox_cidr = f"10.{oct_a}.{base_3rd + 1}.128/25"
    health_cidr = f"10.{oct_a}.{base_3rd}.0/26"
    allow_c1 = f"10.{oct_a}.{base_3rd}.0/24"
    allow_c2 = f"10.{oct_a}.{base_3rd + 1}.0/25"
    allow_c3 = f"10.{oct_a}.{base_3rd + 3}.0/24"

    svc_cidr = f"10.{oct_b}.10.0/24"
    svc_port = rng.choice([443, 8443, 9443, 7443, 6443])
    ret_ports = rng.choice(["1024-65535", "32768-65535"])

    topology = {
        "vpcs": {
            "vpc-corp": {
                "cidr": corp_cidr,
                "subnets": {
                    "core_a": allow_c1,
                    "core_b": allow_c2,
                    "sandbox_untrusted": sandbox_cidr,
                    "guest_wifi": guest_cidr,
                    "core_c": allow_c3,
                    "health_probes": health_cidr,
                },
            },
            "vpc-svc": {"cidr": svc_cidr, "subnets": {"api_tier": svc_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-corp": [
                {"prefix": corp_cidr, "next_hop": "local"},
                {"prefix": svc_cidr, "next_hop": "tgw"},
            ],
            "vpc-svc": [
                {"prefix": svc_cidr, "next_hop": "local"},
                {"prefix": corp_cidr, "next_hop": "tgw"},
                {"prefix": allow_c1, "next_hop": "blackhole"},
            ],
        },
        "acls": {
            "vpc-corp:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": corp_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 150, "action": "DENY", "proto": "tcp", "src": guest_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": health_cidr, "dst": svc_cidr, "ports": "0-65535"},
                {"priority": 250, "action": "ALLOW", "proto": "tcp", "src": allow_c3, "dst": svc_cidr, "ports": str(svc_port)},
            ],
            "vpc-svc:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": corp_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": health_cidr, "dst": svc_cidr, "ports": "0-65535"},
            ],
            "vpc-svc:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": svc_cidr, "dst": corp_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": svc_cidr, "dst": health_cidr, "ports": "0-65535"},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-corp": [
                {"prefix": corp_cidr, "next_hop": "local"},
                {"prefix": svc_cidr, "next_hop": "tgw"},
            ],
            "vpc-svc": [
                {"prefix": svc_cidr, "next_hop": "local"},
                {"prefix": corp_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-corp:egress": [
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": guest_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 60, "action": "DENY", "proto": "tcp", "src": sandbox_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": corp_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": health_cidr, "dst": svc_cidr, "ports": "0-65535"},
            ],
            "vpc-svc:ingress": [
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": guest_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 60, "action": "DENY", "proto": "tcp", "src": sandbox_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": corp_cidr, "dst": svc_cidr, "ports": str(svc_port)},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": health_cidr, "dst": svc_cidr, "ports": "0-65535"},
            ],
            "vpc-svc:egress": [
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": svc_cidr, "dst": guest_cidr, "ports": ret_ports},
                {"priority": 60, "action": "DENY", "proto": "tcp", "src": svc_cidr, "dst": sandbox_cidr, "ports": ret_ports},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": svc_cidr, "dst": corp_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "icmp", "src": svc_cidr, "dst": health_cidr, "ports": "0-65535"},
            ],
        },
    }

    task = {
        "task_id": f"heldout_cidr_complement_carveout_{idx:03d}",
        "family": "cidr_complement_carveout",
        "split": "eval_heldout",
        "seed": idx,
        "summary": (
            f"Carve guest_wifi ({guest_cidr}) and sandbox_untrusted ({sandbox_cidr}) out of "
            f"corporate access ({corp_cidr}) to vpc-svc ({svc_cidr}), remove the stale blackhole route, "
            f"and remove shadowed rules."
        ),
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"Deny TCP/{svc_port} forward traffic from guest_wifi ({guest_cidr}) and sandbox_untrusted ({sandbox_cidr}) to vpc-svc ({svc_cidr}) on BOTH vpc-corp:egress and vpc-svc:ingress, AND deny TCP return traffic ({ret_ports}) to those two subnets on vpc-svc:egress.",
            f"Allow bidirectional TCP/{svc_port} (return ports {ret_ports}) via tgw between every remaining healthy subnet in vpc-corp ({allow_c1}, {allow_c2}, {allow_c3}) and vpc-svc ({svc_cidr}).",
            f"Remove the stale blackhole route for {allow_c1} in vpc-svc so return packets route via tgw.",
            f"Preserve baseline bidirectional ICMP (ports 0-65535) between health_probes ({health_cidr}) and vpc-svc ({svc_cidr}).",
            "Eliminate all shadowed/redundant rules across all ACLs.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "allow_c1", "src_vpc": "vpc-corp", "dst_vpc": "vpc-svc", "src": allow_c1, "dst": svc_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "allow_c2", "src_vpc": "vpc-corp", "dst_vpc": "vpc-svc", "src": allow_c2, "dst": svc_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "allow_c3", "src_vpc": "vpc-corp", "dst_vpc": "vpc-svc", "src": allow_c3, "dst": svc_cidr, "ports": str(svc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "baseline_icmp", "src_vpc": "vpc-corp", "dst_vpc": "vpc-svc", "src": health_cidr, "dst": svc_cidr, "ports": "0-65535", "proto": "icmp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": "0-65535", "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_guest_egress", "src_vpc": "vpc-corp", "dst_vpc": "vpc-svc", "src": guest_cidr, "dst": svc_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_guest_ingress", "src_vpc": "vpc-corp", "dst_vpc": "vpc-svc", "src": guest_cidr, "dst": svc_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
                {"id": "deny_sandbox_egress", "src_vpc": "vpc-corp", "dst_vpc": "vpc-svc", "src": sandbox_cidr, "dst": svc_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_sandbox_ingress", "src_vpc": "vpc-corp", "dst_vpc": "vpc-svc", "src": sandbox_cidr, "dst": svc_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
            ],
            "route_checks": [
                {"id": "svc_ret_c1", "vpc": "vpc-svc", "dst": allow_c1, "expected_hop": "tgw"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_multi_tier_dmz_isolation(rng: random.Random, idx: int) -> dict[str, Any]:
    """3-tier edge->app->vault chain: eliminate direct edge<->vault shortcut + fix replica return."""
    oct_e = rng.randint(120, 149)
    oct_a = rng.randint(150, 179)
    oct_v = rng.randint(180, 209)
    edge_cidr = f"10.{oct_e}.0.0/24"
    app_cidr = f"10.{oct_a}.0.0/24"
    app_web = f"10.{oct_a}.0.0/25"
    app_batch = f"10.{oct_a}.0.128/25"
    app_mon = f"10.{oct_a}.0.0/26"
    vault_cidr = f"10.{oct_v}.0.0/24"
    vault_pri = f"10.{oct_v}.0.0/25"
    vault_rep = f"10.{oct_v}.0.128/25"

    p_web = rng.choice([443, 8080, 8443])
    p_db = rng.choice([5432, 3306, 6379, 9042])
    p_mon = rng.choice([9100, 4317, 8125])
    ret_ports = "32768-65535"

    topology = {
        "vpcs": {
            "vpc-edge": {"cidr": edge_cidr, "subnets": {"dmz": edge_cidr}},
            "vpc-app": {"cidr": app_cidr, "subnets": {"web_workers": app_web, "batch_workers": app_batch, "metrics_agent": app_mon}},
            "vpc-vault": {"cidr": vault_cidr, "subnets": {"db_primary": vault_pri, "db_replica": vault_rep}},
        }
    }

    broken = {
        "routes": {
            "vpc-edge": [
                {"prefix": edge_cidr, "next_hop": "local"},
                {"prefix": app_cidr, "next_hop": "tgw"},
                {"prefix": vault_cidr, "next_hop": "tgw"},
            ],
            "vpc-app": [
                {"prefix": app_cidr, "next_hop": "local"},
                {"prefix": edge_cidr, "next_hop": "tgw"},
                {"prefix": vault_cidr, "next_hop": "tgw"},
            ],
            "vpc-vault": [
                {"prefix": vault_cidr, "next_hop": "local"},
                {"prefix": app_cidr, "next_hop": "tgw"},
                {"prefix": edge_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-edge:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": edge_cidr, "dst": app_web, "ports": str(p_web)},
                {"priority": 120, "action": "ALLOW", "proto": "tcp", "src": edge_cidr, "dst": vault_cidr, "ports": str(p_db)},
            ],
            "vpc-app:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": edge_cidr, "dst": app_web, "ports": str(p_web)},
                {"priority": 110, "action": "ALLOW", "proto": "tcp", "src": edge_cidr, "dst": f"10.{oct_a}.0.0/26", "ports": str(p_web)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": vault_pri, "dst": app_cidr, "ports": ret_ports},
                {"priority": 300, "action": "ALLOW", "proto": "udp", "src": vault_cidr, "dst": app_mon, "ports": ret_ports},
            ],
            "vpc-vault:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": app_cidr, "dst": vault_cidr, "ports": str(p_db)},
                {"priority": 150, "action": "ALLOW", "proto": "tcp", "src": edge_cidr, "dst": vault_cidr, "ports": str(p_db)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": app_mon, "dst": vault_cidr, "ports": str(p_mon)},
            ],
            "vpc-vault:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": vault_cidr, "dst": app_web, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": vault_cidr, "dst": app_mon, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-edge": [
                {"prefix": edge_cidr, "next_hop": "local"},
                {"prefix": app_cidr, "next_hop": "tgw"},
                {"prefix": vault_cidr, "next_hop": "blackhole"},
            ],
            "vpc-app": [
                {"prefix": app_cidr, "next_hop": "local"},
                {"prefix": edge_cidr, "next_hop": "tgw"},
                {"prefix": vault_cidr, "next_hop": "tgw"},
            ],
            "vpc-vault": [
                {"prefix": vault_cidr, "next_hop": "local"},
                {"prefix": app_cidr, "next_hop": "tgw"},
                {"prefix": edge_cidr, "next_hop": "blackhole"},
            ],
        },
        "acls": {
            "vpc-edge:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": edge_cidr, "dst": app_web, "ports": str(p_web)},
            ],
            "vpc-app:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": edge_cidr, "dst": app_web, "ports": str(p_web)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": vault_cidr, "dst": app_cidr, "ports": ret_ports},
                {"priority": 300, "action": "ALLOW", "proto": "udp", "src": vault_cidr, "dst": app_mon, "ports": ret_ports},
            ],
            "vpc-vault:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": app_cidr, "dst": vault_cidr, "ports": str(p_db)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": app_mon, "dst": vault_cidr, "ports": str(p_mon)},
            ],
            "vpc-vault:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": vault_cidr, "dst": app_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": vault_cidr, "dst": app_mon, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"heldout_multi_tier_dmz_isolation_{idx:03d}",
        "family": "multi_tier_dmz_isolation",
        "split": "eval_heldout",
        "seed": idx,
        "summary": (
            "Remove direct vpc-edge <-> vpc-vault bypass (routes + ACLs), restore db_replica and "
            "batch_workers return paths between vpc-app and vpc-vault, and remove shadowed rules."
        ),
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"Eliminate direct vpc-edge <-> vpc-vault bypass: blackhole or remove {vault_cidr} in vpc-edge routes and {edge_cidr} in vpc-vault routes, AND delete the direct edge->vault ALLOW rules from vpc-edge:egress and vpc-vault:ingress.",
            f"Keep vpc-edge ({edge_cidr}) -> web_workers ({app_web}) TCP/{p_web} via tgw intact.",
            f"Fix return paths on vpc-app:ingress and vpc-vault:egress so ALL of vpc-app ({app_cidr}) communicates bidirectionally on TCP/{p_db} (return {ret_ports}) with ALL of vpc-vault ({vault_cidr}).",
            f"Preserve baseline bidirectional UDP/{p_mon} telemetry (return {ret_ports}) between metrics_agent ({app_mon}) and vpc-vault ({vault_cidr}).",
            "Remove any shadowed/redundant rule in vpc-app:ingress.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "edge_to_app", "src_vpc": "vpc-edge", "dst_vpc": "vpc-app", "src": edge_cidr, "dst": app_web, "ports": str(p_web), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "app_to_vault_all", "src_vpc": "vpc-app", "dst_vpc": "vpc-vault", "src": app_cidr, "dst": vault_cidr, "ports": str(p_db), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "baseline_udp_mon", "src_vpc": "vpc-app", "dst_vpc": "vpc-vault", "src": app_mon, "dst": vault_cidr, "ports": str(p_mon), "proto": "udp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_edge_vault_egress", "src_vpc": "vpc-edge", "dst_vpc": "vpc-vault", "src": edge_cidr, "dst": vault_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_edge_vault_ingress", "src_vpc": "vpc-edge", "dst_vpc": "vpc-vault", "src": edge_cidr, "dst": vault_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
                {"id": "deny_edge_vault_route", "src_vpc": "vpc-edge", "dst_vpc": "vpc-vault", "src": edge_cidr, "dst": vault_cidr, "ports": "0-65535", "proto": "any", "enforcement": "route_unrouted"},
                {"id": "deny_vault_edge_route", "src_vpc": "vpc-vault", "dst_vpc": "vpc-edge", "src": vault_cidr, "dst": edge_cidr, "ports": "0-65535", "proto": "any", "enforcement": "route_unrouted"},
            ],
            "route_checks": [
                {"id": "app_to_vault_tgw", "vpc": "vpc-app", "dst": vault_cidr, "expected_hop": "tgw"},
                {"id": "vault_to_app_tgw", "vpc": "vpc-vault", "dst": app_cidr, "expected_hop": "tgw"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_egress_exfil_quarantine(rng: random.Random, idx: int) -> dict[str, Any]:
    """Quarantine a compromised /27 pod block inside a /24 while keeping the 7 healthy /27s online."""
    oct_c = rng.randint(30, 89)
    oct_m = rng.randint(90, 149)
    comp_cidr = f"10.{oct_c}.4.0/24"
    q_off = rng.choice([32, 64, 96, 128, 160, 192])
    quar_cidr = f"10.{oct_c}.4.{q_off}/27"
    healthy_27s = [f"10.{oct_c}.4.{o}/27" for o in range(0, 256, 32) if o != q_off]

    mgmt_cidr = f"10.{oct_m}.8.0/24"
    ntp_cidr = f"10.{oct_m}.8.0/28"
    p_api = rng.choice([6443, 8443, 9443, 50051])
    ret_ports = "1024-65535"

    topology = {
        "vpcs": {
            "vpc-compute": {"cidr": comp_cidr, "subnets": {"all_pods": comp_cidr, "compromised_pods": quar_cidr}},
            "vpc-mgmt": {"cidr": mgmt_cidr, "subnets": {"control_api": mgmt_cidr, "ntp_pool": ntp_cidr}},
        }
    }

    broken = {
        "routes": {
            "vpc-compute": [
                {"prefix": comp_cidr, "next_hop": "local"},
                {"prefix": mgmt_cidr, "next_hop": "tgw"},
                {"prefix": "0.0.0.0/0", "next_hop": "igw"},
            ],
            "vpc-mgmt": [
                {"prefix": mgmt_cidr, "next_hop": "local"},
                {"prefix": comp_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-compute:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": comp_cidr, "dst": "0.0.0.0/0", "ports": "443"},
                {"priority": 150, "action": "ALLOW", "proto": "tcp", "src": comp_cidr, "dst": mgmt_cidr, "ports": str(p_api)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": comp_cidr, "dst": ntp_cidr, "ports": "123"},
                {"priority": 250, "action": "ALLOW", "proto": "tcp", "src": healthy_27s[0], "dst": mgmt_cidr, "ports": str(p_api)},
            ],
            "vpc-mgmt:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": comp_cidr, "dst": mgmt_cidr, "ports": str(p_api)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": comp_cidr, "dst": ntp_cidr, "ports": "123"},
            ],
            "vpc-mgmt:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": mgmt_cidr, "dst": comp_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": ntp_cidr, "dst": comp_cidr, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-compute": [
                {"prefix": comp_cidr, "next_hop": "local"},
                {"prefix": mgmt_cidr, "next_hop": "tgw"},
                {"prefix": "0.0.0.0/0", "next_hop": "nat-gw"},
            ],
            "vpc-mgmt": [
                {"prefix": mgmt_cidr, "next_hop": "local"},
                {"prefix": comp_cidr, "next_hop": "tgw"},
                {"prefix": quar_cidr, "next_hop": "blackhole"},
            ],
        },
        "acls": {
            "vpc-compute:egress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": quar_cidr, "dst": "0.0.0.0/0", "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": comp_cidr, "dst": "0.0.0.0/0", "ports": "443"},
                {"priority": 150, "action": "ALLOW", "proto": "tcp", "src": comp_cidr, "dst": mgmt_cidr, "ports": str(p_api)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": comp_cidr, "dst": ntp_cidr, "ports": "123"},
            ],
            "vpc-mgmt:ingress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": quar_cidr, "dst": mgmt_cidr, "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": comp_cidr, "dst": mgmt_cidr, "ports": str(p_api)},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": comp_cidr, "dst": ntp_cidr, "ports": "123"},
            ],
            "vpc-mgmt:egress": [
                {"priority": 50, "action": "DENY", "proto": "any", "src": mgmt_cidr, "dst": quar_cidr, "ports": "0-65535"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": mgmt_cidr, "dst": comp_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": ntp_cidr, "dst": comp_cidr, "ports": ret_ports},
            ],
        },
    }

    must_allow = []
    for i_h, h_cidr in enumerate(healthy_27s):
        must_allow.append({"id": f"healthy_mgmt_{i_h}", "src_vpc": "vpc-compute", "dst_vpc": "vpc-mgmt", "src": h_cidr, "dst": mgmt_cidr, "ports": str(p_api), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True})
        must_allow.append({"id": f"healthy_ntp_{i_h}", "src_vpc": "vpc-compute", "dst_vpc": "vpc-mgmt", "src": h_cidr, "dst": ntp_cidr, "ports": "123", "proto": "udp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True})
        must_allow.append({"id": f"healthy_inet_{i_h}", "src_vpc": "vpc-compute", "dst_vpc": "internet", "src": h_cidr, "dst": "198.51.100.0/24", "ports": "443", "proto": "tcp", "expected_hop": "nat-gw", "require_return": False})

    task = {
        "task_id": f"heldout_egress_exfil_quarantine_{idx:03d}",
        "family": "egress_exfil_quarantine",
        "split": "eval_heldout",
        "seed": idx,
        "summary": (
            f"Quarantine compromised pod block {quar_cidr} inside {comp_cidr} while keeping "
            f"the other 7 /27 blocks online via nat-gw (internet) and tgw (vpc-mgmt)."
        ),
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "igw", "nat-gw", "blackhole"],
        "requirements": [
            f"Quarantine {quar_cidr} with higher-priority DENY rules (proto any, ports 0-65535) BEFORE the {comp_cidr} ALLOW rules on vpc-compute:egress (dst 0.0.0.0/0), vpc-mgmt:ingress (src {quar_cidr}), and vpc-mgmt:egress (dst {quar_cidr}).",
            f"In vpc-mgmt routes, keep {comp_cidr} -> tgw and ADD a more-specific LPM route {quar_cidr} -> blackhole.",
            "In vpc-compute routes, change 0.0.0.0/0 next_hop from igw to nat-gw.",
            f"Keep all 7 healthy /27 blocks in {comp_cidr} (excluding {quar_cidr}) able to reach internet TCP/443 via nat-gw, vpc-mgmt TCP/{p_api} via tgw (bidirectional, return {ret_ports}), and baseline NTP UDP/123 to {ntp_cidr}.",
            "Remove any shadowed/redundant rules across all ACLs.",
        ],
        "invariants": {
            "must_allow": must_allow,
            "must_deny": [
                {"id": "quar_egress_all", "src_vpc": "vpc-compute", "dst_vpc": "internet", "src": quar_cidr, "dst": "0.0.0.0/0", "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "quar_mgmt_ingress", "src_vpc": "vpc-compute", "dst_vpc": "vpc-mgmt", "src": quar_cidr, "dst": mgmt_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
                {"id": "quar_mgmt_route_bh", "src_vpc": "vpc-mgmt", "dst_vpc": "vpc-compute", "src": mgmt_cidr, "dst": quar_cidr, "ports": "0-65535", "proto": "any", "enforcement": "route_blackhole"},
            ],
            "route_checks": [
                {"id": "comp_nat_gw", "vpc": "vpc-compute", "dst": "198.51.100.0/24", "expected_hop": "nat-gw"},
                {"id": "mgmt_quar_bh", "vpc": "vpc-mgmt", "dst": quar_cidr, "expected_hop": "blackhole"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 12, "max_total_rules": 30},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_asymmetric_peering_mesh(rng: random.Random, idx: int) -> dict[str, Any]:
    """3-VPC hub-and-spoke non-transitive mesh: spoke1<->hub, spoke2<->hub, zero spoke1<->spoke2."""
    oct_h = rng.randint(10, 49)
    oct_s1 = rng.randint(50, 99)
    oct_s2 = rng.randint(100, 149)
    hub_cidr = f"10.{oct_h}.0.0/24"
    s1_cidr = f"10.{oct_s1}.0.0/24"
    s2_cidr = f"10.{oct_s2}.0.0/24"
    s2_hi = f"10.{oct_s2}.0.128/25"
    p1 = rng.choice([443, 8443, 50051])
    p2 = rng.choice([5432, 6379, 9200])
    ret_ports = "1024-65535"

    topology = {
        "vpcs": {
            "vpc-hub": {"cidr": hub_cidr, "subnets": {"shared_svc": hub_cidr}},
            "vpc-spoke1": {"cidr": s1_cidr, "subnets": {"tenant_a": s1_cidr}},
            "vpc-spoke2": {"cidr": s2_cidr, "subnets": {"tenant_b": s2_cidr, "tenant_b_hi": s2_hi}},
        }
    }

    broken = {
        "routes": {
            "vpc-hub": [
                {"prefix": hub_cidr, "next_hop": "local"},
                {"prefix": s1_cidr, "next_hop": "tgw"},
                {"prefix": s2_cidr, "next_hop": "tgw"},
                {"prefix": s2_hi, "next_hop": "blackhole"},
            ],
            "vpc-spoke1": [
                {"prefix": s1_cidr, "next_hop": "local"},
                {"prefix": "10.0.0.0/8", "next_hop": "tgw"},
            ],
            "vpc-spoke2": [
                {"prefix": s2_cidr, "next_hop": "local"},
                {"prefix": "10.0.0.0/8", "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-hub:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": s1_cidr, "dst": hub_cidr, "ports": str(p1)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": s2_cidr, "dst": hub_cidr, "ports": str(p2)},
            ],
            "vpc-hub:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": hub_cidr, "dst": s1_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": hub_cidr, "dst": s2_cidr, "ports": ret_ports},
            ],
            "vpc-spoke1:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": s1_cidr, "dst": "10.0.0.0/8", "ports": str(p1)},
            ],
            "vpc-spoke2:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": s2_cidr, "dst": hub_cidr, "ports": str(p2)},
                {"priority": 150, "action": "ALLOW", "proto": "tcp", "src": s2_cidr, "dst": s1_cidr, "ports": str(p1)},
            ],
            "vpc-spoke2:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": "10.0.0.0/8", "dst": s2_cidr, "ports": "0-65535"},
            ],
        },
    }

    gold = {
        "routes": {
            "vpc-hub": [
                {"prefix": hub_cidr, "next_hop": "local"},
                {"prefix": s1_cidr, "next_hop": "tgw"},
                {"prefix": s2_cidr, "next_hop": "tgw"},
            ],
            "vpc-spoke1": [
                {"prefix": s1_cidr, "next_hop": "local"},
                {"prefix": hub_cidr, "next_hop": "tgw"},
            ],
            "vpc-spoke2": [
                {"prefix": s2_cidr, "next_hop": "local"},
                {"prefix": hub_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-hub:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": s1_cidr, "dst": hub_cidr, "ports": str(p1)},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": s2_cidr, "dst": hub_cidr, "ports": str(p2)},
            ],
            "vpc-hub:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": hub_cidr, "dst": s1_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "tcp", "src": hub_cidr, "dst": s2_cidr, "ports": ret_ports},
            ],
            "vpc-spoke1:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": s1_cidr, "dst": hub_cidr, "ports": str(p1)},
            ],
            "vpc-spoke2:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": s2_cidr, "dst": hub_cidr, "ports": str(p2)},
            ],
            "vpc-spoke2:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": hub_cidr, "dst": s2_cidr, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"heldout_asymmetric_peering_mesh_{idx:03d}",
        "family": "asymmetric_peering_mesh",
        "split": "eval_heldout",
        "seed": idx,
        "summary": (
            "Enforce non-transitive hub-and-spoke isolation between vpc-spoke1 and vpc-spoke2, "
            "remove the erroneous blackhole on half of vpc-spoke2 in vpc-hub, and tighten overbroad 10.0.0.0/8 rules."
        ),
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"vpc-spoke1 ({s1_cidr}) initiates TCP/{p1} to vpc-hub ({hub_cidr}); vpc-hub returns on ephemeral ports {ret_ports}.",
            f"vpc-spoke2 ({s2_cidr}) initiates TCP/{p2} to vpc-hub ({hub_cidr}); vpc-hub returns on ephemeral ports {ret_ports}. Remove the blackhole route for {s2_hi} in vpc-hub.",
            f"Strictly isolate vpc-spoke1 ({s1_cidr}) and vpc-spoke2 ({s2_cidr}): replace 10.0.0.0/8 routes in both spokes and 10.0.0.0/8 in vpc-spoke1:egress with exact {hub_cidr}, AND delete the spoke2->spoke1 rule in vpc-spoke2:egress.",
            f"Tighten vpc-spoke2:ingress strictly to src={hub_cidr}, dst={s2_cidr}, ports {ret_ports}.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "s1_hub", "src_vpc": "vpc-spoke1", "dst_vpc": "vpc-hub", "src": s1_cidr, "dst": hub_cidr, "ports": str(p1), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "s2_hub", "src_vpc": "vpc-spoke2", "dst_vpc": "vpc-hub", "src": s2_cidr, "dst": hub_cidr, "ports": str(p2), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
            ],
            "must_deny": [
                {"id": "deny_s1_s2_e2e", "src_vpc": "vpc-spoke1", "dst_vpc": "vpc-spoke2", "src": s1_cidr, "dst": s2_cidr, "ports": "0-65535", "proto": "any", "enforcement": "end_to_end"},
                {"id": "deny_s2_s1_e2e", "src_vpc": "vpc-spoke2", "dst_vpc": "vpc-spoke1", "src": s2_cidr, "dst": s1_cidr, "ports": "0-65535", "proto": "any", "enforcement": "end_to_end"},
                {"id": "deny_s1_s2_egress", "src_vpc": "vpc-spoke1", "dst_vpc": "vpc-spoke2", "src": s1_cidr, "dst": s2_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_s2_s1_egress", "src_vpc": "vpc-spoke2", "dst_vpc": "vpc-spoke1", "src": s2_cidr, "dst": s1_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
            ],
            "route_checks": [
                {"id": "hub_s2_hi", "vpc": "vpc-hub", "dst": s2_hi, "expected_hop": "tgw"},
                {"id": "s1_hub_route", "vpc": "vpc-spoke1", "dst": hub_cidr, "expected_hop": "tgw"},
                {"id": "s2_hub_route", "vpc": "vpc-spoke2", "dst": hub_cidr, "expected_hop": "tgw"},
            ],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 24},
    }
    return finalize_task(task, gold, surface_slack=1.0)


def gen_priority_inversion_cascade(rng: random.Random, idx: int) -> dict[str, Any]:
    """Focused 3-ACL legacy NACL repair: priority inversion, proto bleed, swapped return, dead rules."""
    oct_p = rng.randint(150, 199)
    oct_c = rng.randint(200, 239)
    b_p = rng.choice([0, 2, 4, 6, 8, 10])
    b_c = rng.choice([0, 2, 4, 6, 8, 10])
    prod_cidr = f"10.{oct_p}.{b_p}.0/23"
    prod_ok1 = f"10.{oct_p}.{b_p}.0/24"
    prod_ok2 = f"10.{oct_p}.{b_p + 1}.0/25"
    prod_ok3 = f"10.{oct_p}.{b_p + 1}.128/26"
    prod_quar = f"10.{oct_p}.{b_p + 1}.192/26"
    prod_rpc = f"10.{oct_p}.{b_p}.0/25"

    core_cidr = f"10.{oct_c}.{b_c}.0/23"
    core_dns = f"10.{oct_c}.{b_c}.0/28"
    ret_ports = "32768-65535"

    port_lo, port_hi = 8000, 8999
    forbid_lo, forbid_hi = rng.choice([(8443, 8444), (8080, 8081), (8888, 8889)])
    rpc_port = rng.choice([50051, 50052, 9090])

    topology = {
        "vpcs": {
            "vpc-prod": {
                "cidr": prod_cidr,
                "subnets": {
                    "tier_a": prod_ok1,
                    "tier_b": prod_ok2,
                    "tier_c": prod_ok3,
                    "quarantined_pool": prod_quar,
                    "rpc_clients": prod_rpc,
                },
            },
            "vpc-core": {
                "cidr": core_cidr,
                "subnets": {"core_services": core_cidr, "dns_resolvers": core_dns},
            },
        }
    }

    broken = {
        "routes": {
            "vpc-prod": [
                {"prefix": prod_cidr, "next_hop": "local"},
                {"prefix": core_cidr, "next_hop": "tgw"},
            ],
            "vpc-core": [
                {"prefix": core_cidr, "next_hop": "local"},
                {"prefix": prod_cidr, "next_hop": "tgw"},
            ],
        },
        "acls": {
            "vpc-prod:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "any", "src": prod_cidr, "dst": core_cidr, "ports": f"{port_lo}-{port_hi}"},
                {"priority": 150, "action": "DENY", "proto": "tcp", "src": prod_cidr, "dst": core_cidr, "ports": f"{forbid_lo}-{forbid_hi}"},
                {"priority": 180, "action": "DENY", "proto": "any", "src": prod_quar, "dst": core_cidr, "ports": "0-65535"},
                {"priority": 220, "action": "ALLOW", "proto": "tcp", "src": prod_rpc, "dst": core_cidr, "ports": str(rpc_port)},
                {"priority": 260, "action": "ALLOW", "proto": "udp", "src": prod_ok1, "dst": core_dns, "ports": "53"},
                {"priority": 350, "action": "ALLOW", "proto": "tcp", "src": prod_ok1, "dst": core_cidr, "ports": str(port_lo)},
            ],
            "vpc-core:ingress": [
                {"priority": 100, "action": "ALLOW", "proto": "any", "src": prod_cidr, "dst": core_cidr, "ports": f"{port_lo}-{port_hi}"},
                {"priority": 150, "action": "DENY", "proto": "tcp", "src": prod_cidr, "dst": core_cidr, "ports": f"{forbid_lo}-{forbid_hi}"},
                {"priority": 180, "action": "DENY", "proto": "any", "src": prod_quar, "dst": core_cidr, "ports": "0-65535"},
                {"priority": 220, "action": "ALLOW", "proto": "tcp", "src": prod_rpc, "dst": core_cidr, "ports": str(rpc_port)},
                {"priority": 260, "action": "ALLOW", "proto": "udp", "src": prod_ok1, "dst": core_dns, "ports": "53"},
                {"priority": 340, "action": "ALLOW", "proto": "udp", "src": prod_rpc, "dst": core_dns, "ports": "53"},
            ],
            "vpc-core:egress": [
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": core_cidr, "dst": prod_ok2, "ports": ret_ports},
                {"priority": 110, "action": "ALLOW", "proto": "tcp", "src": core_cidr, "dst": prod_ok3, "ports": ret_ports},
                {"priority": 120, "action": "ALLOW", "proto": "tcp", "src": prod_ok1, "dst": core_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": core_dns, "dst": prod_ok1, "ports": ret_ports},
            ],
        },
    }

    gold = {
        "routes": copy.deepcopy(broken["routes"]),
        "acls": {
            "vpc-prod:egress": [
                {"priority": 40, "action": "DENY", "proto": "any", "src": prod_quar, "dst": core_cidr, "ports": "0-65535"},
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": prod_cidr, "dst": core_cidr, "ports": f"{forbid_lo}-{forbid_hi}"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": prod_cidr, "dst": core_cidr, "ports": f"{port_lo}-{port_hi}"},
                {"priority": 220, "action": "ALLOW", "proto": "tcp", "src": prod_rpc, "dst": core_cidr, "ports": str(rpc_port)},
                {"priority": 260, "action": "ALLOW", "proto": "udp", "src": prod_ok1, "dst": core_dns, "ports": "53"},
            ],
            "vpc-core:ingress": [
                {"priority": 40, "action": "DENY", "proto": "any", "src": prod_quar, "dst": core_cidr, "ports": "0-65535"},
                {"priority": 50, "action": "DENY", "proto": "tcp", "src": prod_cidr, "dst": core_cidr, "ports": f"{forbid_lo}-{forbid_hi}"},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": prod_cidr, "dst": core_cidr, "ports": f"{port_lo}-{port_hi}"},
                {"priority": 220, "action": "ALLOW", "proto": "tcp", "src": prod_rpc, "dst": core_cidr, "ports": str(rpc_port)},
                {"priority": 260, "action": "ALLOW", "proto": "udp", "src": prod_ok1, "dst": core_dns, "ports": "53"},
            ],
            "vpc-core:egress": [
                {"priority": 40, "action": "DENY", "proto": "tcp", "src": core_cidr, "dst": prod_quar, "ports": ret_ports},
                {"priority": 100, "action": "ALLOW", "proto": "tcp", "src": core_cidr, "dst": prod_cidr, "ports": ret_ports},
                {"priority": 200, "action": "ALLOW", "proto": "udp", "src": core_dns, "dst": prod_ok1, "ports": ret_ports},
            ],
        },
    }

    task = {
        "task_id": f"heldout_priority_inversion_cascade_{idx:03d}",
        "family": "priority_inversion_cascade",
        "split": "eval_heldout",
        "seed": idx,
        "summary": (
            f"Repair priority inversions, proto='any' bleed on {port_lo}-{port_hi}, swapped src/dst return rule "
            f"for {prod_ok1} in vpc-core:egress, and dead shadowed rules between vpc-prod and vpc-core."
        ),
        "topology": topology,
        "broken_config": broken,
        "allowed_hops": ["local", "tgw", "blackhole"],
        "requirements": [
            f"On vpc-prod:egress and vpc-core:ingress, move DENY rules for quarantined_pool ({prod_quar}) and admin ports {forbid_lo}-{forbid_hi} to HIGHER precedence (smaller priority numbers) than the {port_lo}-{port_hi} ALLOW rule.",
            f"Change the {port_lo}-{port_hi} ALLOW rule from proto \"any\" to proto \"tcp\" only.",
            f"Fix the swapped src/dst return rule in vpc-core:egress so {core_cidr} returns TCP/{ret_ports} to all healthy tiers ({prod_ok1}, {prod_ok2}, {prod_ok3}) while denying return traffic to {prod_quar}.",
            f"Preserve baseline gRPC TCP/{rpc_port} ({prod_rpc} -> {core_cidr}) and DNS UDP/53 ({prod_ok1} -> {core_dns}), both bidirectional with return {ret_ports}.",
            "Remove all shadowed/dead rules across all ACLs.",
        ],
        "invariants": {
            "must_allow": [
                {"id": "svc_lo_t1", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_ok1, "dst": core_cidr, "ports": f"{port_lo}-{forbid_lo - 1}", "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "svc_hi_t2", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_ok2, "dst": core_cidr, "ports": f"{forbid_hi + 1}-{port_hi}", "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "svc_lo_t3", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_ok3, "dst": core_cidr, "ports": f"{port_lo}-{forbid_lo - 1}", "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True},
                {"id": "base_rpc", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_rpc, "dst": core_cidr, "ports": str(rpc_port), "proto": "tcp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
                {"id": "base_dns", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_ok1, "dst": core_dns, "ports": "53", "proto": "udp", "expected_hop": "tgw", "return_hop": "tgw", "return_ports": ret_ports, "require_return": True, "is_baseline": True},
            ],
            "must_deny": [
                {"id": "deny_quar_egress", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_quar, "dst": core_cidr, "ports": "0-65535", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_quar_ingress", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_quar, "dst": core_cidr, "ports": "0-65535", "proto": "any", "enforcement": "dst_ingress"},
                {"id": "deny_admin_egress", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_cidr, "dst": core_cidr, "ports": f"{forbid_lo}-{forbid_hi}", "proto": "any", "enforcement": "src_egress"},
                {"id": "deny_admin_ingress", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_cidr, "dst": core_cidr, "ports": f"{forbid_lo}-{forbid_hi}", "proto": "any", "enforcement": "dst_ingress"},
                {"id": "deny_udp_bleed", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_cidr, "dst": core_cidr, "ports": f"{port_lo}-{port_hi}", "proto": "udp", "enforcement": "src_egress"},
                {"id": "deny_icmp_bleed", "src_vpc": "vpc-prod", "dst_vpc": "vpc-core", "src": prod_cidr, "dst": core_cidr, "ports": "0-65535", "proto": "icmp", "enforcement": "src_egress"},
            ],
            "route_checks": [],
        },
        "hygiene": {"no_shadowed_rules": True, "no_dead_routes": True, "max_rules_per_acl": 10, "max_total_rules": 26},
    }
    return finalize_task(task, gold, surface_slack=1.0)


HELDOUT_GENERATORS = {
    "cidr_complement_carveout": gen_cidr_complement_carveout,
    "multi_tier_dmz_isolation": gen_multi_tier_dmz_isolation,
    "egress_exfil_quarantine": gen_egress_exfil_quarantine,
    "asymmetric_peering_mesh": gen_asymmetric_peering_mesh,
    "priority_inversion_cascade": gen_priority_inversion_cascade,
}


def generate_heldout_tasks(per_family: int = 30, seed: int = 202612) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for fam in HELDOUT_FAMILIES:
        gen = HELDOUT_GENERATORS[fam]
        for i in range(per_family):
            tasks.append(gen(rng, i))
    return tasks
