"""Shared HTTP retry policy: retry transient statuses with exponential backoff and equal jitter."""

from __future__ import annotations

import random
from typing import Any

RETRYABLE_HTTP_STATUS_CODES = (429, 500, 502, 503, 504, 529)


def retry_after_seconds(headers: Any) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def retry_backoff_seconds(
    attempt: int,
    *,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
    retry_after: float | None = None,
) -> float:
    exp_delay = min(max_delay, base_delay * (2**attempt))
    # Equal jitter spreads concurrent workers across [0.5*exp, exp] to avoid retry storms on HTTP 529 overload.
    jittered = random.uniform(0.5 * exp_delay, exp_delay)
    if retry_after is not None:
        return min(max_delay, max(jittered, retry_after))
    return jittered
