"""27 disjoint tool families: 18 train, 6 held-out, 3 fresh-999.

No two families share a tool name or a field name. A family is one tool, 2-5 rule blocks, one deprecated alias, and optionally
an ordering rule that turns it into a dependency-ordered multi-call task.
"""

from __future__ import annotations

from dataclasses import dataclass

from rules import Bucket, Block, Enum, Money, Page, Quantity, Retry, Scopes, TenantPath, Window


@dataclass(frozen=True)
class Family:
    id: str
    tool: str
    blocks: tuple[Block, ...]
    alias: tuple[str, str]  # (deprecated name, current name)
    ordered: tuple[str, str] | None = None  # (job field, dependency-list field)

    def fields(self) -> list[str]:
        names = [n for b in self.blocks for n in b.names]
        return [*self.ordered, *names] if self.ordered else names


def _enum(field: str, *phrases: str) -> Enum:
    return Enum(field, phrases=list(phrases), codes=[f"{field[:3]}_{i}" for i in range(1, len(phrases) + 1)])


def _fam(tool: str, blocks: tuple[Block, ...], alias: tuple[str, str], ordered: tuple[str, str] | None = None) -> Family:
    return Family(tool, tool, blocks, alias, ordered)


TRAIN = (
    _fam("ledger_refund", (Money("refund_minor", "fee_minor", "payout_minor"), Retry("idem_key", "retry_in_ms"), TenantPath("org_id", "receipt_path")), ("refund_amount", "refund_minor")),
    _fam("calendar_hold", (Window("starts_at", "ends_at"), Scopes("grant_scopes"), _enum("visibility", "private", "team only", "whole org", "public")), ("start_time", "starts_at")),
    _fam("object_export", (Quantity("max_bytes", table="bytes"), TenantPath("account_id", "dest_path"), Page("page_size", "row_offset"), Scopes("export_scopes")), ("size_limit", "max_bytes")),
    _fam("invoice_issue", (Money("subtotal_minor", "tax_minor", "amount_due_minor"), Window("issued_at", "due_at"), _enum("terms", "due on receipt", "net fifteen", "net thirty", "net sixty")), ("subtotal", "subtotal_minor")),
    _fam("key_rotate", (Scopes("key_scopes"), Window("valid_from", "valid_until"), Retry("rotation_ref", "rotate_backoff_ms")), ("not_before", "valid_from")),
    _fam("queue_drain", (Page("batch_limit", "batch_skip"), Quantity("lease_ms", table="ms"), Retry("dedupe_key", "redeliver_ms"), _enum("lane", "urgent", "high", "normal", "low")), ("lease_seconds", "lease_ms")),
    _fam("report_schedule", (Window("run_at", "stop_at"), TenantPath("workspace_id", "output_path"), _enum("file_format", "spreadsheet", "document", "plain text", "archive"), Bucket("slot_start", "slot_end")), ("format", "file_format")),
    _fam("quota_set", (Quantity("quota_bytes", table="bytes"), Bucket("period_start", "period_end"), Scopes("admin_scopes"), TenantPath("project_id", "scope_path")), ("limit_bytes", "quota_bytes")),
    _fam("payout_batch", (Money("gross_minor", "levy_minor", "net_minor"), Retry("batch_ref", "resend_ms"), Page("chunk_size", "chunk_start"), _enum("rail", "wire", "card", "bank debit", "wallet")), ("gross", "gross_minor")),
    _fam("deploy_stage", (Quantity("timeout_ms", table="ms"), _enum("rollout", "canary", "blue green", "rolling", "all at once")), ("timeout_s", "timeout_ms"), ("step", "needs")),
    _fam("etl_task", (Quantity("mem_bytes", table="bytes"), _enum("pool", "spot", "reserved", "burst", "dedicated")), ("memory", "mem_bytes"), ("task_name", "requires")),
    _fam("alert_rule", (Bucket("eval_start", "eval_end"), _enum("severity", "page now", "page later", "ticket", "log only"), Quantity("for_ms", table="ms"), Scopes("notify_scopes")), ("duration", "for_ms")),
    _fam("dns_change", (_enum("rtype", "address", "alias", "mail exchange", "text"), Quantity("ttl_ms", table="ms"), TenantPath("zone_owner", "zone_file"), Retry("change_ref", "poll_ms")), ("ttl", "ttl_ms")),
    _fam("backup_job", (Window("snap_at", "expire_at"), Quantity("cap_bytes", table="bytes"), TenantPath("vault_id", "archive_path")), ("retention", "expire_at")),
    _fam("inventory_move", (Money("cost_minor", "duty_minor", "landed_minor"), _enum("carrier", "air", "sea", "rail", "truck"), Scopes("wh_scopes")), ("cost", "cost_minor")),
    _fam("build_graph", (Retry("run_ref", "retry_ms"), _enum("runner", "small", "medium", "large", "gpu")), ("retry_delay", "retry_ms"), ("target", "deps")),
    _fam("webhook_register", (Scopes("hook_scopes"), Retry("delivery_key", "resend_wait_ms"), TenantPath("owner_id", "callback_path"), _enum("event_class", "created", "updated", "deleted", "archived")), ("scopes", "hook_scopes")),
    _fam("session_grant", (Window("opens_at", "closes_at"), Scopes("session_scopes"), Page("max_rows", "row_cursor"), Quantity("idle_ms", table="ms")), ("expires_at", "closes_at")),
)

HELDOUT = (
    _fam("shipment_book", (Money("freight_minor", "surcharge_minor", "billable_minor"), Window("pickup_at", "dropoff_at"), TenantPath("shipper_id", "manifest_path"), _enum("service_level", "overnight", "two day", "ground", "economy")), ("freight", "freight_minor")),
    _fam("license_assign", (Scopes("entitlements"), Bucket("term_start", "term_end"), Quantity("grace_ms", table="ms"), Retry("assign_key", "assign_wait_ms")), ("features", "entitlements")),
    _fam("stream_replay", (Quantity("span_ms", table="ms"), _enum("offset_mode", "earliest", "latest", "committed", "by time")), ("window_s", "span_ms"), ("partition", "parents")),
    _fam("vault_snapshot", (Quantity("snap_bytes", table="bytes"), Page("part_limit", "part_offset"), TenantPath("realm_id", "snap_path"), Window("taken_at", "purge_at")), ("size", "snap_bytes")),
    _fam("grant_budget", (Money("grant_minor", "admin_minor", "disbursed_minor"), Scopes("budget_scopes"), Retry("grant_key", "grant_wait_ms"), Page("ledger_limit", "ledger_offset")), ("amount", "grant_minor")),
    _fam("sensor_batch", (Quantity("buf_bytes", table="bytes"), _enum("sampling", "continuous", "hourly", "on change", "manual")), ("buffer", "buf_bytes"), ("probe", "feeds")),
)

FRESH = (
    _fam("clinic_schedule", (Window("visit_at", "visit_end_at"), Scopes("chart_scopes"), _enum("urgency", "emergency", "same day", "routine", "follow up"), TenantPath("clinic_id", "chart_path"), Retry("slot_key", "slot_wait_ms")), ("visit_time", "visit_at")),
    _fam("fleet_dispatch", (Quantity("hold_ms", table="ms"), _enum("vehicle_class", "van", "box truck", "flatbed", "tanker")), ("hold", "hold_ms"), ("leg", "after_leg")),
    _fam("tariff_quote", (Money("base_minor", "duty_fee_minor", "quote_minor"), Bucket("rate_from", "rate_to"), Page("tier_limit", "tier_offset"), Quantity("cache_bytes", table="bytes")), ("base", "base_minor")),
)

SPLITS = {"train": TRAIN, "heldout": HELDOUT, "fresh": FRESH}
