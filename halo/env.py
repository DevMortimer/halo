"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()


def async_offload_enabled() -> bool:
    """Whether asynchronous pinned-host activation boundary offload is enabled."""
    return env_flag("HALO_ASYNC_OFFLOAD", False)


def ep_pipeline_auto() -> bool:
    """Whether DeepEP automatically slices tokens per rank above HALO_EP_PIPELINE_MAX_TOKENS_PER_CHUNK."""
    return env_flag("HALO_EP_PIPELINE_AUTO", True)


def ep_pipeline_chunks() -> int:
    """Fixed token-slice count for modulo-pipelined DeepEP overlap; 0 uses auto mode."""
    return env_non_negative_int("HALO_EP_PIPELINE_CHUNKS", 0)


def ep_pipeline_max_tokens_per_chunk() -> int:
    """Maximum tokens per rank per DeepEP pipeline slice in auto mode."""
    return env_positive_int("HALO_EP_PIPELINE_MAX_TOKENS_PER_CHUNK", 16384)


def ep_replay_evict_combined() -> bool:
    """Whether linear-tail MoE layers evict combined replay buffers after forward."""
    return env_flag("HALO_EP_REPLAY_EVICT_COMBINED", True)


def ep_replay_offload_combined() -> bool:
    """Whether evicted DeepEP replay buffers needed by downstream consumers offload to pinned host memory."""
    return env_flag("HALO_EP_REPLAY_OFFLOAD_COMBINED", True)


def fsdp2_prefetch_layers(default: int = 2) -> int:
    """Explicit FSDP2 forward and backward prefetch depth; 0 disables prefetch."""
    return env_non_negative_int("HALO_FSDP2_PREFETCH_LAYERS", default)


def fused_lora_enabled() -> bool:
    """Whether SAC-safe fused addmm PEFT LoRA linear forward is enabled."""
    return env_flag("HALO_FUSED_LORA", True)


def heterogeneous_gc_plan_enabled() -> bool:
    """Whether heterogeneous per-layer Revolve and SAC gradient checkpointing planning is enabled."""
    return env_flag("HALO_HETEROGENEOUS_GC_PLAN", False)


def mistral4_fused_head_enabled() -> bool:
    """Whether chunked fused linear cross-entropy for Mistral 4 and Ministral 3 is enabled."""
    return env_flag("HALO_MISTRAL4_FUSED_HEAD", True)


def mistral4_fused_mla_rope_enabled() -> bool:
    """Whether fused Triton MLA RoPE and normalization kernels for Mistral 4 are enabled."""
    return env_flag("HALO_MISTRAL4_FUSED_MLA_ROPE", True)


def mistral4_fused_norm_enabled() -> bool:
    """Whether fused Triton RMSNorm kernels for Mistral 4 and Ministral 3 are enabled."""
    return env_flag("HALO_MISTRAL4_FUSED_NORM", True)


def mistral4_shared_overlap_enabled() -> bool:
    """Whether Mistral 4 overlaps shared-expert FFN with routed EP all-to-all; falls back to HALO_EP_SHARED_OVERLAP."""
    if env_str("HALO_EP_SHARED_OVERLAP") is not None:
        return env_flag("HALO_EP_SHARED_OVERLAP")
    return env_flag("HALO_MISTRAL4_SHARED_OVERLAP", True)


def selective_checkpointing_mode() -> str:
    """Optional global selective activation checkpointing mode (selective_compute or selective_compact)."""
    return (env_str("HALO_SELECTIVE_CHECKPOINTING") or "").strip().lower()


def shared_prefix_min_len(default: int = 64) -> int:
    """Minimum shared prefix length in tokens needed to activate tree packing."""
    return env_positive_int("HALO_SHARED_PREFIX_MIN_LEN", default)


def shared_prefix_tree_enabled() -> bool:
    """Whether zero-duplication shared-prefix tree packing is enabled for GRPO, DPO, and SMPO."""
    return env_flag("HALO_SHARED_PREFIX_TREE", True)


def sparse_weight_sync_enabled() -> bool:
    """Whether register-fused sparse BF16 delta tracking is enabled by default in AdamWBF16."""
    return env_flag("HALO_SPARSE_WEIGHT_SYNC", False)


def sparse_weight_sync_threshold(default: float = 0.15) -> float:
    """Maximum changed-element ratio before a tensor falls back from sparse delta sync to dense sync."""
    value = env_float("HALO_SPARSE_WEIGHT_SYNC_THRESHOLD", default)
    if not 0.0 <= value <= 1.0:
        return default
    return value


def triton_cache_shared() -> bool:
    """Whether multi-GPU ranks share one TRITON_CACHE_DIR instead of per-rank subdirectories."""
    return env_flag("HALO_TRITON_CACHE_SHARED", False)
