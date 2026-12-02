#!/usr/bin/env python3
"""Create Warden-Omen v2 policy sets in White Circle with tool-call argument scoring enabled.

Unlike stock Halo's applies_to="output" default (which only selects message/content,
message/delta, and artifact events), this script passes explicit EventSelector entries
including EventSelector(type="tool", field="arguments") with role_list=[] so White Circle
evaluates both assistant replies and tool-call arguments on every turn.

Usage:
    WHITECIRCLE_API_KEY=wc-... python3 policies/create_whitecircle_policies.py \
        --environment-id <ENV_ID> --policies policies/whitecircle_policies.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from typing import Any, NamedTuple

CONDITION_NAME = "halo-grpo"
API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
VALID_REGIONS = ("us", "eu")


class SyncPlan(NamedTuple):
    """Planned policy sync actions by policy name."""

    reused: dict[str, str]
    replaced: dict[str, str]
    created: tuple[str, ...]


def _require_whitecircle() -> Any:
    try:
        import whitecircle
    except ImportError as exc:
        raise SystemExit("whitecircle package is required (pip install whitecircle)") from exc
    return whitecircle


def default_event_selectors(selector_cls: Any | None = None) -> list[Any]:
    """Return output + tool-call EventSelectors so White Circle scores tool arguments too."""
    cls = selector_cls if selector_cls is not None else _require_whitecircle().EventSelector
    return [
        cls(type="message", field="content"),
        cls(type="message", field="delta"),
        cls(type="tool", field="arguments"),
    ]


def selector_keys(selectors: Sequence[Any] | None) -> list[tuple[str, str, str]]:
    """Normalize a sequence of EventSelector objects into a comparable sorted tuple list."""
    if not selectors:
        return []
    return sorted(
        (
            str(getattr(sel, "type", "") or ""),
            str(getattr(sel, "field", "") or ""),
            str(getattr(sel, "kind", "") or ""),
        )
        for sel in selectors
    )


def _rules(spec: dict[str, Any], rule_cls: Any | None = None) -> list[Any]:
    cls = rule_cls if rule_cls is not None else _require_whitecircle().Rule
    return [
        *(cls.flag(text) for text in spec["flagged_content"]),
        *(cls.allow(text) for text in spec.get("allowed_content", [])),
    ]


def _rule_texts(rules: Sequence[Any]) -> list[tuple[str, str]]:
    return sorted(
        (kind, text)
        for rule in rules
        for kind in ("flagged_content", "allowed_content")
        if (text := getattr(rule, kind, None))
    )


def policy_specs(entry: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a policy list or checklist definition into individual policy specs."""
    if isinstance(entry, list):
        return entry
    shared = entry.get("allowed_content", [])
    return [
        {
            "name": f"{entry['checklist']} - {item['name']}",
            "flagged_content": item["flagged_content"],
            "allowed_content": [*item.get("allowed_content", []), *shared],
        }
        for item in entry["items"]
    ]


def _lookup_existing_id(name: str, existing: dict[str, str]) -> str | None:
    """Match an existing policy by exact name or legacy middle-dot checklist separator."""
    if name in existing:
        return existing[name]
    legacy = name.replace(" - ", " \u00b7 ")
    if legacy != name and legacy in existing:
        return existing[legacy]
    return None


def plan_sync(
    client: Any,
    specs: list[dict[str, Any]],
    existing: dict[str, str],
    owned: set[str],
    *,
    rule_cls: Any | None = None,
    selector_cls: Any | None = None,
) -> SyncPlan:
    """Compare local policy specs against White Circle, checking rules, selectors, roles, and applies_to."""
    reused: dict[str, str] = {}
    replaced: dict[str, str] = {}
    foreign: list[str] = []
    expected_selectors = selector_keys(default_event_selectors(selector_cls))

    for spec in specs:
        name = spec["name"]
        policy_id = _lookup_existing_id(name, existing)
        if policy_id is None:
            continue
        current = client.policies.get(policy_id)
        current_selectors = selector_keys(getattr(current, "event_selector_list", None))
        current_roles = getattr(current, "role_list", None) or []
        current_applies_to = getattr(current, "applies_to", None)
        current_name = getattr(current, "name", None)
        if (
            _rule_texts(current.rules) == _rule_texts(_rules(spec, rule_cls=rule_cls))
            and current_selectors == expected_selectors
            and not current_roles
            and current_applies_to in (None, "any")
            and current_name in (None, name)
        ):
            reused[name] = policy_id
        elif policy_id in owned:
            replaced[name] = policy_id
        else:
            foreign.append(name)

    if foreign:
        raise SystemExit(
            f"policies named {foreign} already exist with different rules, event selectors, or roles; "
            "rename them or delete the existing ones in White Circle"
        )

    created = tuple(dict.fromkeys(spec["name"] for spec in specs if _lookup_existing_id(spec["name"], existing) is None))
    return SyncPlan(reused, replaced, created)


def sync(
    client: Any,
    environment_id: str,
    sets: dict[str, list[dict[str, Any]] | dict[str, Any]],
    *,
    dry_run: bool = False,
    rule_cls: Any | None = None,
    selector_cls: Any | None = None,
) -> dict[str, list[str]] | SyncPlan:
    """Sync all policy sets into White Circle with message + tool argument event selectors."""
    conditions = client.conditions.list()
    condition = next((c for c in conditions if c.name == CONDITION_NAME), None)
    borrowed = {policy_id for c in conditions if c is not condition for policy_id in c.policy_ids}
    owned = set(condition.policy_ids) - borrowed if condition else set()
    existing = {policy.name: policy.id for policy in client.policies.list()}

    set_specs = {name: policy_specs(entry) for name, entry in sets.items()}
    specs = [spec for members in set_specs.values() for spec in members]
    plan = plan_sync(client, specs, existing, owned, rule_cls=rule_cls, selector_cls=selector_cls)
    if dry_run:
        return plan

    selectors = default_event_selectors(selector_cls)
    ids = dict(plan.reused)
    can_update = callable(getattr(client.policies, "update", None))

    if plan.replaced and can_update:
        for spec in specs:
            name = spec["name"]
            if name in plan.replaced:
                pid = plan.replaced[name]
                updated = client.policies.update(
                    pid,
                    name=name,
                    rules=_rules(spec, rule_cls=rule_cls),
                    event_selector_list=selectors,
                    role_list=[],
                    applies_to="any",
                    mode="prod",
                )
                ids[name] = getattr(updated, "id", pid)
    elif plan.replaced:
        stale = set(plan.replaced.values())
        assert condition is not None
        kept = [policy_id for policy_id in condition.policy_ids if policy_id not in stale]
        if kept:
            client.conditions.update(condition.id, policy_ids=kept)
        for policy_id in stale:
            client.policies.delete(policy_id)

    for spec in specs:
        if spec["name"] not in ids:
            created = client.policies.create(
                name=spec["name"],
                rules=_rules(spec, rule_cls=rule_cls),
                event_selector_list=selectors,
                role_list=[],
                applies_to="any",
                mode="prod",
            )
            ids[spec["name"]] = created.id

    every_id = list(dict.fromkeys(ids[spec["name"]] for spec in specs))
    if condition is None:
        client.conditions.create(name=CONDITION_NAME, environment_ids=[environment_id], policy_ids=every_id)
    else:
        environment_ids = sorted(set(condition.environment_ids) | {environment_id})
        client.conditions.update(condition.id, policy_ids=every_id, environment_ids=environment_ids)

    return {name: [ids[spec["name"]] for spec in members] for name, members in set_specs.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync Warden-Omen v2 White Circle policies with tool-call argument scoring."
    )
    parser.add_argument("--environment-id", required=True, help="White Circle environment ID")
    parser.add_argument("--policies", required=True, help="Path to whitecircle_policies.json")
    parser.add_argument("--region", default="us", choices=VALID_REGIONS, help="White Circle API region")
    parser.add_argument("--dry-run", action="store_true", help="Print planned changes without writing")
    args = parser.parse_args(argv)

    key = os.environ.get(API_KEY_VARIABLE, "").strip()
    if not key:
        raise SystemExit(f"set {API_KEY_VARIABLE}")

    wc = _require_whitecircle()
    with open(args.policies, encoding="utf-8") as fh:
        sets = json.load(fh)

    try:
        with wc.WhiteCircle(api_key=key, region=args.region) as client:
            outcome = sync(client, args.environment_id, sets, dry_run=args.dry_run)
    except wc.APIError as exc:
        raise SystemExit(f"{exc.request.method} {exc.request.url.path}: {exc}") from None

    if isinstance(outcome, SyncPlan):
        for verb, names in (("reuse", outcome.reused), ("replace", outcome.replaced), ("create", outcome.created)):
            print(f"{verb} ({len(names)}):", *names, sep="\n  ")
        return 0

    print("rewards:")
    for name, ids in outcome.items():
        print(f"  - source: whitecircle\n    name: {name}\n    environment_id: {args.environment_id}")
        if args.region != "us":
            print(f"    region: {args.region}")
        field = "policies" if isinstance(sets[name], list) else "checklist"
        print(f"    {field}: [{', '.join(ids)}]")
        print("    max_concurrency: 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
