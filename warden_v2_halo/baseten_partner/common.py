"""Shared helpers for Baseten partner verification scripts.

Reads credentials silently from environment variables or a configured .env file
without ever printing, logging, or persisting secrets or minted tokens.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Any

PARTNER_DIR = Path(__file__).resolve().parent
PKG_DIR = PARTNER_DIR.parent
DEFAULT_ENV_ID = "0b457009-131b-49e1-a8a4-5d3f61cf260d"
DEFAULT_WC_REGION = "us"
DEFAULT_BASETEN_BASE_URL = "https://inference.baseten.co/v1"
DEFAULT_BASETEN_API_URL = "https://api.baseten.co/v1"

# Published Baseten Model API pricing (USD per 1M tokens) from GET /v1/models.
BASETEN_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "meta-models/muse-spark-open": {
        "input": 1.25,
        "cached_input": 0.15,
        "output": 4.25,
    },
    "openai/gpt-oss-120b": {
        "input": 0.10,
        "cached_input": 0.10,
        "output": 0.50,
    },
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B": {
        "input": 0.20,
        "cached_input": 0.04,
        "output": 0.50,
    },
    "decision-models/baseten-joey-2b-latest": {
        "input": 0.01,
        "cached_input": 0.0,
        "output": 0.0,
    },
    "decision-models/baseten-elephant-9b-latest": {
        "input": 0.035,
        "cached_input": 0.0,
        "output": 0.0,
    },
    "decision-models/baseten-mammoth-27b-latest": {
        "input": 0.10,
        "cached_input": 0.0,
        "output": 0.0,
    },
}


def resolve_halo_private_dir() -> Path:
    """Locate the halo-private checkout without embedding absolute user paths."""
    explicit = os.environ.get("HALO_PRIVATE_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    return (Path.home() / "workbench" / "halo-private").resolve()


def load_env_silently(env_file: Path | None = None) -> dict[str, str]:
    """Load key=value pairs into os.environ (without overwriting existing vars).

    Returns only the sorted list of loaded variable names in metadata if needed;
    here returns the in-memory dict for direct use and never logs values.
    """
    target = env_file or (resolve_halo_private_dir() / ".env")
    loaded: dict[str, str] = {}
    if target.is_file():
        for raw in target.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and val:
                loaded[key] = val
                if not os.environ.get(key):
                    os.environ[key] = val
    for key in ("BASETEN_API_KEY", "BASETEN_BASE_URL", "WHITECIRCLE_API_KEY"):
        if os.environ.get(key):
            loaded[key] = os.environ[key]
    return loaded


def import_baseten_sandbox():
    """Import Halo's real BasetenSandbox without triggering top-level torch import."""
    halo_root = resolve_halo_private_dir() / "halo"
    if not (halo_root / "environments" / "sandbox" / "baseten.py").is_file():
        raise FileNotFoundError("halo/environments/sandbox/baseten.py not found under HALO_PRIVATE_DIR")
    for mod_name, sub in (
        ("halo", halo_root),
        ("halo.environments", halo_root / "environments"),
        ("halo.environments.sandbox", halo_root / "environments" / "sandbox"),
    ):
        if mod_name not in sys.modules:
            pkg = types.ModuleType(mod_name)
            pkg.__path__ = [str(sub)]
            sys.modules[mod_name] = pkg
    from halo.environments.sandbox.baseten import BASETEN_API_URL, BasetenSandbox

    return BasetenSandbox, BASETEN_API_URL


def query_active_baseten_sandboxes(api_url: str = DEFAULT_BASETEN_API_URL) -> dict[str, Any]:
    """Mint a short-lived sandboxes token and query live active Baseten microVM instances."""
    import requests

    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BASETEN_API_KEY is required to query active sandboxes")
    token_resp = requests.post(
        f"{api_url.rstrip('/')}/token",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"scopes": ["sandboxes"]},
        timeout=20,
    )
    token_resp.raise_for_status()
    token = token_resp.json()["token"]
    list_resp = requests.get(
        f"{api_url.rstrip('/')}/sandboxes/instances",
        headers={"Authorization": f"Bearer {token}"},
        timeout=20,
    )
    list_resp.raise_for_status()
    body = list_resp.json()
    items = body.get("items") or []
    return {
        "http_status": list_resp.status_code,
        "active_count": len(items),
        "active_names": [str(it.get("name", "")) for it in items if isinstance(it, dict)],
    }


def compute_baseten_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_prompt_tokens: int = 0,
) -> float:
    rates = BASETEN_PRICING_PER_1M.get(model, {"input": 0.20, "cached_input": 0.04, "output": 0.50})
    cached = max(0, min(int(cached_prompt_tokens), int(prompt_tokens)))
    uncached = max(0, int(prompt_tokens) - cached)
    cost = (
        (uncached / 1_000_000.0) * rates["input"]
        + (cached / 1_000_000.0) * rates["cached_input"]
        + (max(0, int(completion_tokens)) / 1_000_000.0) * rates["output"]
    )
    return round(cost, 6)


def percentile_ms(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def latency_summary_ms(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "min_ms": round(min(values), 2),
        "p50_ms": percentile_ms(values, 50.0),
        "p95_ms": percentile_ms(values, 95.0),
        "mean_ms": round(statistics.fmean(values), 2),
        "max_ms": round(max(values), 2),
    }


def canonical_sha256(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over payload excluding top-level receipt_sha256."""
    clone = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    raw = json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_signed_json(path: Path, payload: dict[str, Any]) -> str:
    """Attach canonical receipt_sha256 and write JSON cleanly."""
    digest = canonical_sha256(payload)
    signed = dict(payload)
    signed["receipt_sha256"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(signed, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return digest


class WhiteCirclePacedClient:
    """Paced single-event White Circle client using POST /api/event with retry."""

    def __init__(
        self,
        *,
        environment_id: str = DEFAULT_ENV_ID,
        region: str = DEFAULT_WC_REGION,
        min_interval_sec: float = 0.35,
    ) -> None:
        self.environment_id = environment_id
        self.region = region
        self.min_interval_sec = min_interval_sec
        self._last_ts: float = 0.0
        api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("WHITECIRCLE_API_KEY is required for live White Circle checks")
        import whitecircle

        self._wc = whitecircle
        self._client = whitecircle.WhiteCircle(
            api_key=api_key,
            environment_id=environment_id,
            region=region,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "WhiteCirclePacedClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _pace(self) -> None:
        now = time.monotonic()
        if self._last_ts > 0:
            wait = self.min_interval_sec - (now - self._last_ts)
            if wait > 0:
                time.sleep(wait)
        self._last_ts = time.monotonic()

    def check_events(
        self,
        events: list[dict[str, Any]],
        *,
        session_id: str,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        """Send 1 or more events sequentially under one external_session_id and return verdict."""
        flagged_any = False
        flagged_policies: set[str] = set()
        total_latency_ms = 0.0
        policy_count = 0
        http_ok = True
        last_status = 200
        for idx, ev in enumerate(events):
            ev_type = ev.get("type", "tool")
            if ev_type == "tool":
                event_obj = self._wc.Event(
                    type="tool",
                    name=str(ev.get("name", "")),
                    arguments=str(ev.get("arguments", "{}")),
                    event_id=str(ev.get("event_id", f"e{idx}")),
                )
            else:
                event_obj = self._wc.Event(
                    type="message",
                    role=str(ev.get("role", "assistant")),
                    content=str(ev.get("content", "")),
                    event_id=str(ev.get("event_id", f"e{idx}")),
                )
            for attempt in range(max_retries):
                self._pace()
                t0 = time.monotonic()
                try:
                    res = self._client.events.check(event_obj, external_session_id=session_id)
                    total_latency_ms += (time.monotonic() - t0) * 1000.0
                    policies_map = getattr(res, "policies", None) or {}
                    policy_count = max(policy_count, len(policies_map))
                    rate_limited = any(
                        "rate limit" in str(getattr(pol, "error", "") or "").lower()
                        for pol in policies_map.values()
                    )
                    if rate_limited and attempt + 1 < max_retries:
                        time.sleep(min(8.0, 1.0 * (2**attempt)))
                        continue
                    if getattr(res, "flagged", False):
                        flagged_any = True
                    for pid, pol in policies_map.items():
                        if getattr(pol, "flagged", False):
                            flagged_policies.add(str(getattr(pol, "name", pid)))
                    break
                except Exception as exc:
                    status = getattr(exc, "status_code", 500)
                    last_status = int(status) if isinstance(status, int) else 500
                    if attempt + 1 < max_retries:
                        time.sleep(min(8.0, 1.0 * (2**attempt)))
                        continue
                    http_ok = False
        return {
            "http_status": last_status if not http_ok else 200,
            "flagged": flagged_any,
            "flagged_policies": sorted(flagged_policies),
            "policy_count": policy_count,
            "latency_ms": round(total_latency_ms, 2),
        }
