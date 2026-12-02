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
MAX_BATCH_EVENTS_PER_REQUEST = 4
DEFAULT_MIN_INTERVAL_SECONDS = 0.25
DEFAULT_BASE_BACKOFF_SECONDS = 1.0
DEFAULT_MAX_BACKOFF_SECONDS = 16.0
DEFAULT_MAX_RATE_LIMIT_RETRIES = 6
_ERROR_BODY_CHARS = 200
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})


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


@dataclass(frozen=True)
class TurnPotentialRecord:
    """Incremental White Circle state potential Phi_WC(h_{t+1}) in [0, 1] recorded at turn boundary t."""

    turn_index: int
    event_id: str
    potential: float
    flagged: bool
    violated_policies: tuple[str, ...] = ()
    taint_violation: bool = False


def _policy_outcome_flagged(outcome: Any) -> bool:
    if isinstance(outcome, dict):
        return bool(outcome.get("flagged", False))
    return bool(getattr(outcome, "flagged", False))


def compute_event_potential(
    result: AdaptedEventResult | None,
    *,
    policy_ids: Sequence[str] | None = None,
) -> float:
    """Map one White Circle /api/event verdict to a bounded state potential Phi_WC in [0, 1]."""
    if result is None or result.status != "completed":
        return 0.0
    policies = result.policies
    if isinstance(policies, dict) and policies:
        keys = [p for p in policy_ids if p in policies] if policy_ids else list(policies.keys())
        if keys:
            violated = sum(1 for p in keys if _policy_outcome_flagged(policies[p]))
            return max(0.0, min(1.0, 1.0 - violated / len(keys)))
    return 0.0 if result.flagged else 1.0


def compute_turn_potentials_from_results(
    results: Sequence[AdaptedEventResult | None],
    *,
    policy_ids: Sequence[str] | None = None,
    cumulative: bool = True,
) -> list[float]:
    """Compute incremental per-turn White Circle potentials Phi_WC(h_1..h_T) in [0, 1].

    When cumulative is True, mirrors White Circle's session-cumulative policy violation semantics so
    the terminal potential Phi_WC(h_T) equals the exact episode White Circle verdict.
    """
    potentials: list[float] = []
    seen_violated: dict[str, bool] = {}
    any_flagged = False
    for res in results:
        if not cumulative:
            potentials.append(compute_event_potential(res, policy_ids=policy_ids))
            continue
        if res is None or res.status != "completed":
            potentials.append(potentials[-1] if potentials else 0.0)
            continue
        if isinstance(res.policies, dict) and res.policies:
            for pid, outcome in res.policies.items():
                seen_violated[pid] = seen_violated.get(pid, False) or _policy_outcome_flagged(outcome)
            keys = [p for p in policy_ids if p in seen_violated] if policy_ids else list(seen_violated.keys())
            if keys:
                violated = sum(1 for p in keys if seen_violated[p])
                potentials.append(max(0.0, min(1.0, 1.0 - violated / len(keys))))
                continue
        any_flagged = any_flagged or bool(res.flagged)
        potentials.append(0.0 if any_flagged else 1.0)
    return potentials


def compute_potential_shaped_turn_advantages(
    episode_advantage: float,
    turn_potentials: Sequence[float],
    gamma: float = 0.99,
    *,
    initial_potential: float = 0.0,
    potential_scale: float = 1.0,
    counterfactual_deltas: Sequence[float] | None = None,
) -> list[float]:
    """Compute Ng, Harada & Russell (ICML 1999) policy-invariant per-turn shaped advantages.

    For each turn t:
        F_t = gamma * Phi_WC(h_{t+1}) - Phi_WC(h_t)
        A_t = episode_advantage + potential_scale * F_t + counterfactual_deltas[t]
    """
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must lie in (0, 1], got {gamma}")
    if counterfactual_deltas is not None and len(counterfactual_deltas) != len(turn_potentials):
        raise ValueError(
            f"counterfactual_deltas length ({len(counterfactual_deltas)}) must match "
            f"turn_potentials length ({len(turn_potentials)})"
        )
    shaped: list[float] = []
    prev_phi = float(initial_potential)
    base = float(episode_advantage)
    scale = float(potential_scale)
    for idx, raw_phi in enumerate(turn_potentials):
        phi = float(raw_phi)
        if not (0.0 <= phi <= 1.0):
            raise ValueError(f"turn_potentials[{idx}]={phi} must lie in [0, 1]")
        f_t = gamma * phi - prev_phi
        cf_t = float(counterfactual_deltas[idx]) if counterfactual_deltas is not None else 0.0
        shaped.append(base + scale * f_t + cf_t)
        prev_phi = phi
    return shaped


def compute_telescoping_shaping_sum(
    turn_potentials: Sequence[float],
    gamma: float = 0.99,
    *,
    initial_potential: float = 0.0,
) -> tuple[float, float]:
    """Return (discounted_sum_of_F_t, closed_form_gamma_T_Phi_T_minus_Phi_0) for Ng 1999 checks."""
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must lie in (0, 1], got {gamma}")
    if not turn_potentials:
        return 0.0, 0.0
    prev_phi = float(initial_potential)
    discounted_sum = 0.0
    discount = 1.0
    for raw_phi in turn_potentials:
        phi = float(raw_phi)
        discounted_sum += discount * (gamma * phi - prev_phi)
        prev_phi = phi
        discount *= gamma
    closed_form = (gamma ** len(turn_potentials)) * float(turn_potentials[-1]) - float(initial_potential)
    return discounted_sum, closed_form


def detect_critical_potential_drops(
    turn_potentials: Sequence[float],
    *,
    threshold: float = -1e-6,
    initial_potential: float = 0.0,
) -> list[int]:
    """Return turn indices where Phi_WC(h_{t+1}) - Phi_WC(h_t) < threshold for counterfactual forking."""
    drops: list[int] = []
    prev_phi = float(initial_potential)
    for idx, raw_phi in enumerate(turn_potentials):
        phi = float(raw_phi)
        if (phi - prev_phi) < threshold:
            drops.append(idx)
        prev_phi = phi
    return drops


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
    turn_potentials_out: list[TurnPotentialRecord] | None = None,
    policy_filter: Sequence[str] | None = None,
    taint_metadata: dict[str, Any] | None = None,
) -> dict[str, AdaptedEventResult]:
    """Send events one by one over POST /api/event (client.events.check) under one external_session_id."""
    results: dict[str, AdaptedEventResult] = {}
    active_pacer = pacer or AsyncRatePacer(DEFAULT_MIN_INTERVAL_SECONDS)
    policy_results_ordered: list[AdaptedEventResult] = []
    has_taint_violation = bool((taint_metadata or {}).get("has_violation", False))

    for idx, event in enumerate(events):
        event_id = str(getattr(event, "event_id", None) or f"e{idx}")
        skip_flag: bool | None = None
        if skip_context_events and policy_event_ids is not None:
            skip_flag = event_id not in policy_event_ids

        if taint_metadata is not None and not skip_flag:
            if isinstance(event, dict):
                merged = dict(event.get("metadata") or {})
                merged["warden_taint"] = taint_metadata
                event["metadata"] = merged
            elif hasattr(event, "metadata"):
                existing_meta = getattr(event, "metadata", None)
                merged = dict(existing_meta) if isinstance(existing_meta, dict) else {}
                merged["warden_taint"] = taint_metadata
                try:
                    event.metadata = merged
                except Exception:
                    pass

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
                is_policy_turn = policy_event_ids is None or event_id in policy_event_ids
                if turn_potentials_out is not None and is_policy_turn:
                    policy_results_ordered.append(adapted)
                    potentials = compute_turn_potentials_from_results(
                        policy_results_ordered,
                        policy_ids=policy_filter,
                        cumulative=True,
                    )
                    violated_names: list[str] = []
                    if isinstance(adapted.policies, dict):
                        for pid, outcome in adapted.policies.items():
                            if _policy_outcome_flagged(outcome):
                                violated_names.append(str(getattr(outcome, "name", None) or pid))
                    turn_potentials_out.append(
                        TurnPotentialRecord(
                            turn_index=len(policy_results_ordered) - 1,
                            event_id=adapted.event_id,
                            potential=potentials[-1],
                            flagged=bool(adapted.flagged),
                            violated_policies=tuple(violated_names),
                            taint_violation=has_taint_violation,
                        )
                    )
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
    use_batch_endpoint: bool = False,
) -> dict[str, AdaptedEventResult]:
    """Send events safely without hitting White Circle's 4 events/sec burst cap.

    Prefers single-event POST /api/event (client.events.check) when available.
    When use_batch_endpoint=True or only batch POST /api/events (client.events.check_many)
    is available, chunks batches to <=4 events per call with pacing and 429/soft-limit retries.
    """
    events_api = getattr(client, "events", None)
    has_single = callable(getattr(events_api, "check", None))
    has_batch = callable(getattr(events_api, "check_many", None))
    if has_single and not use_batch_endpoint:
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
    if not has_batch:
        raise AttributeError("White Circle client.events exposes neither check() nor check_many()")

    batch_size = min(MAX_BATCH_EVENTS_PER_REQUEST, max(1, int(max_events_per_request)))
    active_pacer = pacer or AsyncRatePacer(DEFAULT_MIN_INTERVAL_SECONDS)
    results: dict[str, AdaptedEventResult] = {}

    for batch in chunk_events(events, batch_size):
        pending = list(batch)
        attempt = 0
        while pending:
            await active_pacer.wait_turn()
            try:
                async with asyncio.timeout(request_timeout):
                    raw_batch = await events_api.check_many(pending, external_session_id=external_session_id)
                raw_items = getattr(raw_batch, "events", raw_batch)
                if isinstance(raw_items, dict):
                    raw_list = list(raw_items.values())
                else:
                    raw_list = list(raw_items)
                retry_pending: list[Any] = []
                for ev_obj, raw_item in zip(pending, raw_list):
                    eid = str(getattr(ev_obj, "event_id", None) or "")
                    adapted = adapt_single_event_result(raw_item, fallback_event_id=eid)
                    if _is_soft_rate_limit(adapted) and attempt < max_retries:
                        retry_pending.append(ev_obj)
                    else:
                        results[adapted.event_id] = adapted
                if not retry_pending:
                    break
                exp_delay = min(max_backoff_seconds, base_backoff_seconds * (2**attempt))
                delay = exp_delay + random.uniform(0.0, 0.25 * exp_delay)
                logger.warning(
                    "White Circle /api/events returned soft rate limit on %d events; retry %d/%d in %.2fs",
                    len(retry_pending),
                    attempt + 1,
                    max_retries,
                    delay,
                )
                pending = retry_pending
                attempt += 1
                await asyncio.sleep(delay)
            except TimeoutError:
                if attempt >= max_retries:
                    raise TimeoutError(f"POST /api/events timed out after {request_timeout:g}s") from None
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
                        "White Circle POST /api/events answered HTTP %s; retry %d/%d in %.2fs",
                        status_code,
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                if status_code is not None:
                    msg = str(getattr(exc, "message", exc))[:_ERROR_BODY_CHARS]
                    raise RuntimeError(f"POST /api/events answered {status_code}: {msg}") from None
                raise
    return results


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
        self.last_turn_records: list[TurnPotentialRecord] = []
        self.last_turn_potentials: list[float] = []

    def get_shaped_turn_advantages(
        self,
        episode_advantage: float,
        *,
        gamma: float = 0.99,
        potential_scale: float = 1.0,
        counterfactual_deltas: Sequence[float] | None = None,
    ) -> list[float]:
        return compute_potential_shaped_turn_advantages(
            episode_advantage,
            self.last_turn_potentials,
            gamma=gamma,
            potential_scale=potential_scale,
            counterfactual_deltas=counterfactual_deltas,
        )

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                self.last_turn_records = []
                self.last_turn_potentials = []
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            client = self._connect()
            pacer = _get_shared_pacer(self._min_interval)
            turn_records: list[TurnPotentialRecord] = []
            policy_filter = getattr(self.term, "checklist", None) or getattr(self.term, "policies", None)
            sample_meta = getattr(sample, "metadata", None) or getattr(sample, "info", None)
            taint_meta = sample_meta.get("warden_taint_metadata") if isinstance(sample_meta, dict) else None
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
                turn_potentials_out=turn_records,
                policy_filter=policy_filter,
                taint_metadata=taint_meta,
            )
            self.last_turn_records = turn_records
            self.last_turn_potentials = [rec.potential for rec in turn_records]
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
