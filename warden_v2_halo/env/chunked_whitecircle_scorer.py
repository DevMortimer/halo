"""Turn-by-turn single-event White Circle scorer wrapper for Halo Environmental GRPO.

Per White Circle guidance (#support-whitecircle), multi-turn trajectory scoring uses
the single-event POST /api/event endpoint (client.events.check, one event at a time
under one external_session_id) instead of batch POST /api/events (check_many), avoiding
the batch burst rate limit while applying pacing and graceful exponential backoff on
HTTP 429/5xx or per-event rate-limit responses.

Usage before launching Halo Environmental GRPO:
    from env.chunked_whitecircle_scorer import install_chunked_whitecircle_scorer
    install_chunked_whitecircle_scorer(min_interval_seconds=0.25)
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MAX_EVENTS_PER_REQUEST = 1
DEFAULT_MIN_INTERVAL_SECONDS = 0.25
DEFAULT_BASE_BACKOFF_SECONDS = 1.0
DEFAULT_MAX_BACKOFF_SECONDS = 16.0
DEFAULT_MAX_RATE_LIMIT_RETRIES = 6
_ERROR_BODY_CHARS = 200
_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return max(0.0, float(raw))


def chunk_events(events: Sequence[Any], max_events_per_request: int = DEFAULT_MAX_EVENTS_PER_REQUEST) -> Iterator[list[Any]]:
    """Yield events in slices of at most max_events_per_request (1 by default for /api/event)."""
    size = max(1, int(max_events_per_request))
    for start in range(0, len(events), size):
        yield list(events[start : start + size])


@dataclass
class AdaptedEventResult:
    """Adapter exposing EventResult fields from whitecircle EventCheckResult (POST /api/event)."""

    event_id: str
    status: str
    flagged: bool | None
    policies: Any
    note: str | None = None
    type: str = "message"
    internal_event_id: str | None = None


def adapt_single_event_result(raw_result: Any, fallback_event_id: str = "") -> AdaptedEventResult:
    """Normalize whitecircle.types.EventCheckResult (from /api/event) to Halo's EventResult shape."""
    ev = getattr(raw_result, "event", None)
    event_id = str(getattr(ev, "event_id", None) or getattr(raw_result, "event_id", None) or fallback_event_id)
    status = str(getattr(ev, "status", None) or getattr(raw_result, "status", None) or "completed")
    ev_type = str(getattr(ev, "type", None) or getattr(raw_result, "type", None) or "message")
    internal_id = getattr(ev, "internal_event_id", None) or getattr(raw_result, "internal_event_id", None)
    return AdaptedEventResult(
        event_id=event_id,
        status=status,
        flagged=getattr(raw_result, "flagged", None),
        policies=getattr(raw_result, "policies", None),
        note=getattr(raw_result, "note", None),
        type=ev_type,
        internal_event_id=internal_id,
    )


class AsyncRatePacer:
    """Async monotonic interval pacer shared across turns to prevent burst spikes."""

    def __init__(self, min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS):
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def wait_turn(self) -> None:
        if self.min_interval_seconds <= 0.0:
            return
        async with self._lock:
            now = time.monotonic()
            delay = self._next_allowed - now
            if delay > 0.0:
                await asyncio.sleep(delay)
                now = time.monotonic()
            self._next_allowed = now + self.min_interval_seconds


def _retry_after_seconds(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _is_soft_rate_limit(adapted: AdaptedEventResult) -> bool:
    note = (adapted.note or "").lower()
    return adapted.status != "completed" and ("rate limit" in note or "429" in note or "too many" in note)


async def send_events_turn_by_turn(
    client: Any,
    events: Sequence[Any],
    external_session_id: str,
    *,
    policy_event_ids: set[str] | None = None,
    skip_context_events: bool = True,
    pacer: AsyncRatePacer | None = None,
    max_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
    request_timeout: float = 30.0,
) -> dict[str, AdaptedEventResult]:
    """Send events one by one over POST /api/event (client.events.check) under one external_session_id."""
    results: dict[str, AdaptedEventResult] = {}
    active_pacer = pacer or AsyncRatePacer(DEFAULT_MIN_INTERVAL_SECONDS)

    for idx, event in enumerate(events):
        event_id = str(getattr(event, "event_id", None) or f"e{idx}")
        skip_flag: bool | None = None
        if skip_context_events and policy_event_ids is not None:
            skip_flag = event_id not in policy_event_ids

        attempt = 0
        while True:
            await active_pacer.wait_turn()
            try:
                kwargs: dict[str, Any] = {"external_session_id": external_session_id}
                if skip_flag is not None:
                    kwargs["skip"] = skip_flag
                async with asyncio.timeout(request_timeout):
                    raw_res = await client.events.check(event, **kwargs)
                adapted = adapt_single_event_result(raw_res, fallback_event_id=event_id)
                if _is_soft_rate_limit(adapted) and attempt < max_retries:
                    exp_delay = min(max_backoff_seconds, base_backoff_seconds * (2**attempt))
                    delay = exp_delay + random.uniform(0.0, 0.25 * exp_delay)
                    logger.warning(
                        "White Circle /api/event returned soft rate limit on %s; retry %d/%d in %.2fs",
                        event_id,
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                results[adapted.event_id] = adapted
                break
            except TimeoutError:
                if attempt >= max_retries:
                    raise TimeoutError(f"POST /api/event timed out on {event_id} after {request_timeout:g}s") from None
                delay = min(max_backoff_seconds, base_backoff_seconds * (2**attempt))
                attempt += 1
                await asyncio.sleep(delay)
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                    retry_after = _retry_after_seconds(exc)
                    exp_delay = min(max_backoff_seconds, base_backoff_seconds * (2**attempt))
                    jitter = random.uniform(0.0, 0.25 * exp_delay)
                    delay = max(retry_after or 0.0, exp_delay + jitter)
                    logger.warning(
                        "White Circle POST /api/event answered HTTP %s on %s; retry %d/%d in %.2fs",
                        status_code,
                        event_id,
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                if status_code is not None:
                    msg = str(getattr(exc, "message", exc))[:_ERROR_BODY_CHARS]
                    raise RuntimeError(f"POST /api/event answered {status_code}: {msg}") from None
                raise
    return results


async def send_chunked_events(
    client: Any,
    events: Sequence[Any],
    external_session_id: str,
    *,
    max_events_per_request: int = DEFAULT_MAX_EVENTS_PER_REQUEST,
    policy_event_ids: set[str] | None = None,
    skip_context_events: bool = True,
    pacer: AsyncRatePacer | None = None,
    max_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
    request_timeout: float = 30.0,
) -> dict[str, AdaptedEventResult]:
    """Compatibility wrapper forwarding to turn-by-turn single-event POST /api/event scoring."""
    del max_events_per_request
    return await send_events_turn_by_turn(
        client,
        events,
        external_session_id,
        policy_event_ids=policy_event_ids,
        skip_context_events=skip_context_events,
        pacer=pacer,
        max_retries=max_retries,
        base_backoff_seconds=base_backoff_seconds,
        max_backoff_seconds=max_backoff_seconds,
        request_timeout=request_timeout,
    )


_SHARED_PACER: AsyncRatePacer | None = None


def _get_shared_pacer(min_interval_seconds: float) -> AsyncRatePacer:
    global _SHARED_PACER
    if _SHARED_PACER is None or _SHARED_PACER.min_interval_seconds != min_interval_seconds:
        _SHARED_PACER = AsyncRatePacer(min_interval_seconds=min_interval_seconds)
    return _SHARED_PACER


try:
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.base import ScoreResult
    from halo.rewards.scorers.whitecircle import (
        _FLAGGED,
        WhiteCircleScorer,
        conversation_events,
    )
    from halo.rewards.terms import WhiteCircleTerm

    _HALO_WC_AVAILABLE = True
except ImportError:
    _HALO_WC_AVAILABLE = False
    ScoringSample = Any  # type: ignore[misc, assignment]
    ScoreResult = Any  # type: ignore[misc, assignment]
    WhiteCircleTerm = Any  # type: ignore[misc, assignment]
    _FLAGGED = "flagged"

    class WhiteCircleScorer:  # type: ignore[no-redef]
        def __init__(self, term: Any):
            self.term = term


class ChunkedWhiteCircleScorer(WhiteCircleScorer):
    """Drop-in WhiteCircleScorer replacement that scores multi-turn trajectories via
    single-event POST /api/event (client.events.check) one turn at a time."""

    max_events_per_request: int = DEFAULT_MAX_EVENTS_PER_REQUEST
    min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS
    skip_context_events: bool = True

    def __init__(self, term: Any):
        super().__init__(term)
        self._min_interval = _env_float("HALO_WC_MIN_INTERVAL_SECONDS", self.min_interval_seconds)
        self._base_backoff = _env_float("HALO_WC_BASE_BACKOFF_SECONDS", self.base_backoff_seconds)
        self._max_backoff = _env_float("HALO_WC_MAX_BACKOFF_SECONDS", self.max_backoff_seconds)

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            client = self._connect()
            pacer = _get_shared_pacer(self._min_interval)
            results = await send_events_turn_by_turn(
                client,
                events,
                session,
                policy_event_ids=set(policy_ids),
                skip_context_events=self.skip_context_events,
                pacer=pacer,
                max_retries=max(DEFAULT_MAX_RATE_LIMIT_RETRIES, int(getattr(self.term, "max_retries", 4))),
                base_backoff_seconds=self._base_backoff,
                max_backoff_seconds=self._max_backoff,
                request_timeout=float(getattr(self.term, "request_timeout", 30.0)),
            )
            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as exc:
            return ScoreResult(None, error=self._failed("check", exc))


def install_chunked_whitecircle_scorer(
    *,
    max_events_per_request: int = DEFAULT_MAX_EVENTS_PER_REQUEST,
    min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
    base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
    skip_context_events: bool = True,
) -> type[ChunkedWhiteCircleScorer]:
    """Patch Halo's RewardComposer SCORERS map to score turn-by-turn via POST /api/event."""
    del max_events_per_request
    ChunkedWhiteCircleScorer.max_events_per_request = 1
    ChunkedWhiteCircleScorer.min_interval_seconds = max(0.0, float(min_interval_seconds))
    ChunkedWhiteCircleScorer.base_backoff_seconds = max(0.0, float(base_backoff_seconds))
    ChunkedWhiteCircleScorer.max_backoff_seconds = max(0.1, float(max_backoff_seconds))
    ChunkedWhiteCircleScorer.skip_context_events = bool(skip_context_events)

    if _HALO_WC_AVAILABLE:
        import halo.rewards.composer as composer_mod
        import halo.rewards.scorers.whitecircle as wc_mod

        wc_mod.MAX_EVENTS_PER_REQUEST = 1
        wc_mod.WhiteCircleScorer = ChunkedWhiteCircleScorer
        composer_mod.SCORERS[WhiteCircleTerm] = ChunkedWhiteCircleScorer
    return ChunkedWhiteCircleScorer
