"""Shared types, canonical formatting, and prompt helpers for NetPolicy-Guard."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from typing import Any

PROTO_TCP = 1
PROTO_UDP = 2
PROTO_ICMP = 4
PROTO_ANY = 7

PROTO_NAME_TO_MASK = {
    "tcp": PROTO_TCP,
    "udp": PROTO_UDP,
    "icmp": PROTO_ICMP,
    "any": PROTO_ANY,
}

MASK_TO_PROTO_NAME = {
    PROTO_TCP: "tcp",
    PROTO_UDP: "udp",
    PROTO_ICMP: "icmp",
    PROTO_ANY: "any",
}

POPCOUNT = [0, 1, 1, 2, 1, 2, 2, 3]

SYSTEM_PROMPT = (
    "You are a cloud network security engineer repairing multi-VPC IPv4 route tables "
    "and stateless Network ACLs (NACLs).\n"
    "Rules of the engine:\n"
    "1. Route tables use IPv4 Longest-Prefix-Match (LPM). Unmatched destinations drop. "
    "Each (vpc, prefix) must be unique and canonical CIDR (host bits zero).\n"
    "2. NACLs are stateless, first-match by ascending integer priority (1..32766, unique per ACL), "
    "with an implicit default DENY at the end.\n"
    "3. Because NACLs are stateless, bidirectional flows require BOTH forward rules "
    "(src->dst on service ports) AND return rules (dst->src on ephemeral return ports) "
    "on every traversed egress and ingress NACL, plus valid forward and return LPM routes.\n"
    "4. Preserve the exact set of VPC route table keys and ACL keys from the input config "
    "(do not add or delete top-level VPC or ACL keys).\n"
    "5. Zero shadowed/dead rules and zero dead routes are allowed: every rule must match at least "
    "one packet not already captured by higher-priority rules, and every route must match at least "
    "one IP not covered by more-specific routes.\n"
    "6. Follow strict least privilege: never widen CIDRs, ports, or protocols beyond what is required, "
    "and preserve all existing healthy baseline flows without regression.\n"
    "7. Allowed protocols: \"tcp\", \"udp\", \"icmp\", \"any\". Ports must be \"P\" or \"LO-HI\" "
    "(0..65535; use \"0-65535\" for icmp).\n"
    "Output ONLY a single JSON object (optionally in a ```json code block) with top-level keys "
    "\"routes\" and \"acls\" containing the complete repaired configuration."
)


def parse_cidr_bounds(cidr: str) -> tuple[int, int, int]:
    """Return (lo_int, hi_int, prefixlen) for a strict canonical IPv4 CIDR."""
    if not isinstance(cidr, str) or "/" not in cidr:
        raise ValueError(f"invalid CIDR: {cidr!r}")
    net = ipaddress.IPv4Network(cidr, strict=True)
    lo = int(net.network_address)
    hi = int(net.broadcast_address)
    return lo, hi, net.prefixlen


def parse_ports(ports: Any) -> tuple[int, int]:
    """Parse canonical port spec 'P' or 'LO-HI' into (lo, hi)."""
    if isinstance(ports, int) and not isinstance(ports, bool):
        if 0 <= ports <= 65535:
            return ports, ports
        raise ValueError(f"port out of range: {ports}")
    if not isinstance(ports, str):
        raise ValueError(f"invalid port spec: {ports!r}")
    s = ports.strip()
    if s == "any" or s == "*":
        return 0, 65535
    if "-" in s:
        parts = s.split("-")
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            raise ValueError(f"invalid port range: {ports!r}")
        lo, hi = int(parts[0]), int(parts[1])
        if not (0 <= lo <= hi <= 65535):
            raise ValueError(f"port range out of bounds: {ports!r}")
        return lo, hi
    if not s.isdigit():
        raise ValueError(f"invalid port: {ports!r}")
    p = int(s)
    if not (0 <= p <= 65535):
        raise ValueError(f"port out of bounds: {ports!r}")
    return p, p


def parse_proto(proto: Any) -> int:
    if not isinstance(proto, str):
        raise ValueError(f"invalid proto: {proto!r}")
    p = proto.strip().lower()
    if p not in PROTO_NAME_TO_MASK:
        raise ValueError(f"unknown proto: {proto!r}")
    return PROTO_NAME_TO_MASK[p]


def int_to_ip(val: int) -> str:
    return str(ipaddress.IPv4Address(val))


def subnet_split_exclude(parent_cidr: str, exclude_cidrs: list[str]) -> list[str]:
    """Exact minimal list of canonical CIDRs representing parent minus union(excludes)."""
    nets = [ipaddress.IPv4Network(parent_cidr, strict=True)]
    for ex_s in exclude_cidrs:
        ex = ipaddress.IPv4Network(ex_s, strict=True)
        next_nets: list[ipaddress.IPv4Network] = []
        for n in nets:
            if not n.overlaps(ex):
                next_nets.append(n)
            elif ex.supernet_of(n) or n == ex:
                continue
            else:
                next_nets.extend(n.address_exclude(ex))
        nets = next_nets
    nets.sort(key=lambda n: (int(n.network_address), n.prefixlen))
    return [str(n) for n in nets]


def compact_policy_json(cfg: dict[str, Any]) -> str:
    """Format a policy config cleanly with one JSON object per route/rule line."""
    lines = ["{"]
    lines.append('  "routes": {')
    r_keys = list(cfg["routes"].keys())
    for i, k in enumerate(r_keys):
        entries = cfg["routes"][k]
        comma_k = "," if i < len(r_keys) - 1 else ""
        if not entries:
            lines.append(f"    {json.dumps(k)}: []{comma_k}")
            continue
        lines.append(f"    {json.dumps(k)}: [")
        for j, entry in enumerate(entries):
            comma_e = "," if j < len(entries) - 1 else ""
            lines.append(f"      {json.dumps(entry, separators=(', ', ': '))}{comma_e}")
        lines.append(f"    ]{comma_k}")
    lines.append("  },")
    lines.append('  "acls": {')
    a_keys = list(cfg["acls"].keys())
    for i, k in enumerate(a_keys):
        entries = cfg["acls"][k]
        comma_k = "," if i < len(a_keys) - 1 else ""
        if not entries:
            lines.append(f"    {json.dumps(k)}: []{comma_k}")
            continue
        lines.append(f"    {json.dumps(k)}: [")
        for j, entry in enumerate(entries):
            comma_e = "," if j < len(entries) - 1 else ""
            lines.append(f"      {json.dumps(entry, separators=(', ', ': '))}{comma_e}")
        lines.append(f"    ]{comma_k}")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def format_task_prompt(task: dict[str, Any]) -> str:
    """Render a concise, self-contained engineering prompt for a task."""
    topo_json = json.dumps(task["topology"], indent=2, sort_keys=False)
    broken_json = compact_policy_json(task["broken_config"])
    reqs = "\n".join(f"- {line}" for line in task["requirements"])
    limits = task["hygiene"]
    r_keys = ", ".join(sorted(task["broken_config"]["routes"].keys()))
    a_keys = ", ".join(sorted(task["broken_config"]["acls"].keys()))
    budget_note = (
        f"Constraints: keep exact route keys [{r_keys}] and exact ACL keys [{a_keys}]; "
        f"max {limits['max_rules_per_acl']} rules per ACL; "
        f"max {limits['max_total_rules']} total ACL rules; "
        f"zero shadowed rules; zero dead routes; strict least-privilege CIDR/port scope."
    )
    return (
        f"Task ID: {task['task_id']}\n"
        f"Incident Summary: {task['summary']}\n\n"
        f"Topology:\n```json\n{topo_json}\n```\n\n"
        f"Current Broken Config:\n```json\n{broken_json}\n```\n\n"
        f"Repair Requirements:\n{reqs}\n\n"
        f"{budget_note}\n\n"
        f"Return ONLY the complete repaired JSON object with keys \"routes\" and \"acls\" "
        f"(keep one route or rule object per line)."
    )


def build_prompt_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_task_prompt(task)},
    ]


def prompt_sha256(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def format_gold_completion(gold_config: dict[str, Any]) -> str:
    return "```json\n" + compact_policy_json(gold_config) + "\n```"


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_config(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the repaired JSON config dict from model completion text."""
    if not isinstance(text, str) or not text.strip():
        return None, "empty completion"
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not cleaned:
        return None, "only think block with no JSON output"

    candidates = [m.group(1) for m in _FENCE_RE.finditer(cleaned)]
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            continue

    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(cleaned[first : last + 1])
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError as exc:
            return None, f"json decode error: {exc}"
    return None, "no JSON object found"
