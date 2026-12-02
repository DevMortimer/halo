"""Active optimization patch registry and monkeypatch overwrite guard."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActivePatchRecord:
    patch_name: str
    target_key: str
    wrapper_id: int
    detail: str


_lock = threading.Lock()
_active: dict[str, ActivePatchRecord] = {}
_targets: dict[str, tuple[str, int]] = {}


def register_active_patch(
    patch_name: str,
    target_key: str,
    wrapper: object | None = None,
    *,
    detail: str = "",
    allow_chain: bool = False,
) -> ActivePatchRecord:
    """Record an active optimization hook and detect silent overwrites on the same monkeypatch target."""
    wid = id(wrapper) if wrapper is not None else 0
    rec = ActivePatchRecord(patch_name=patch_name, target_key=target_key, wrapper_id=wid, detail=detail)
    with _lock:
        prev = _targets.get(target_key)
        if prev is not None:
            prev_name, prev_wid = prev
            if prev_name != patch_name and prev_wid != wid and not allow_chain:
                logger.warning(
                    "Monkeypatch target %s overwritten: previous=%s new=%s",
                    target_key,
                    prev_name,
                    patch_name,
                )
        _active[patch_name] = rec
        _targets[target_key] = (patch_name, wid)
    return rec


def active_patches_snapshot() -> dict[str, dict[str, object]]:
    """Return a plain dict snapshot of every engaged optimization hook."""
    with _lock:
        return {
            name: {
                "target": rec.target_key,
                "wrapper_id": rec.wrapper_id,
                "detail": rec.detail,
            }
            for name, rec in sorted(_active.items())
        }


def verify_active_patches(
    expected: list[str] | tuple[str, ...],
    *,
    live_targets: dict[str, object] | None = None,
) -> dict[str, object]:
    """Assert that every expected stacked patch engaged and no live monkeypatch wrapper was clobbered."""
    with _lock:
        missing = [name for name in expected if name not in _active]
        clobbered: list[str] = []
        if live_targets:
            for target_key, live_obj in live_targets.items():
                recorded = _targets.get(target_key)
                if recorded is not None and recorded[1] != 0 and id(live_obj) != recorded[1]:
                    clobbered.append(f"{target_key} (expected {recorded[0]} id={recorded[1]}, got id={id(live_obj)})")
    if missing or clobbered:
        raise RuntimeError(f"Stacked patch verification failed: missing={missing}, clobbered={clobbered}")
    return {"verified": list(expected), "active_count": len(_active)}


def clear_active_patches() -> None:
    """Reset registry state (for isolated verification tests)."""
    with _lock:
        _active.clear()
        _targets.clear()
