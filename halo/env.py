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
    if raw is None or not _is_set(raw):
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


def fast_text_gigatoken_enabled() -> bool:
    """``HALO_FAST_TEXT_GIGATOKEN=0`` keeps single-process text tokenization on the HF ``tokenizers`` Rust backend."""
    return env_flag("HALO_FAST_TEXT_GIGATOKEN", True)


def fast_text_native_enabled() -> bool:
    """``HALO_FAST_TEXT_NATIVE=0`` disables the native C++17 parquet, BPE, BFD packing, and Arrow IPC prep engine."""
    return env_flag("HALO_FAST_TEXT_NATIVE", True)


def lazy_load_threads() -> int:
    """Checkpoint tensors a lazy safetensors load reads at once: ``HALO_LAZY_LOAD_THREADS=1`` reads them one by one."""
    return max(1, env_non_negative_int("HALO_LAZY_LOAD_THREADS", 4))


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


def fused_lora_enabled() -> bool:
    """Whether SAC-safe fused addmm PEFT LoRA linear forward is enabled."""
    return env_flag("HALO_FUSED_LORA", True)


def inkling2_fused_attn_res_enabled() -> bool:
    """Whether fused Triton attention residual kernels for Inkling-2 are enabled."""
    return env_flag("HALO_INKLING2_FUSED_ATTN_RES", True)


def inkling2_fused_head_enabled() -> bool:
    """Whether chunked fused linear cross-entropy for Inkling-2 is enabled."""
    return env_flag("HALO_INKLING2_FUSED_HEAD", True)


def inkling2_fused_message_gate_enabled() -> bool:
    """Whether the fused Triton message gate kernel for Inkling-2 is enabled."""
    return env_flag("HALO_INKLING2_FUSED_MESSAGE_GATE", True)


def inkling2_router_replay_enabled() -> bool:
    """Whether a checkpoint recompute replays the first pass's Inkling-2 top-k expert indices."""
    return env_flag("HALO_INKLING2_ROUTER_REPLAY", True)


def loop_budget_sac_enabled() -> bool:
    """Whether single-rank training skips activation checkpointing while live GPU memory stays under budget."""
    return env_flag("HALO_INKLING2_LOOP_BUDGET_SAC", True)


def loop_budget_sac_max_alloc_gib(total_gib: float) -> float:
    """Upper bound, in GiB, on live allocation under which a checkpointed layer is run uncheckpointed; unset, 78% of the
    device's memory up to 96 GiB, so an 80 GiB card keeps headroom for the skipped layer's activations."""
    return env_positive_float("HALO_LOOP_SAC_MAX_ALLOC_GIB", min(96.0, round(0.78 * total_gib, 1)))


def inkling2_fused_short_conv_enabled() -> bool:
    """Whether the fused Triton short-convolution kernel for Inkling-2 is enabled."""
    return env_flag("HALO_INKLING2_FUSED_SHORT_CONV", True)


def sub_batch_rescue_enabled() -> bool:
    """Whether a micro-batch that does not fit in memory in the first optimizer steps is trained as row slices;
    ``HALO_SUB_BATCH_RESCUE=0`` trains it whole."""
    return env_flag("HALO_SUB_BATCH_RESCUE", True)


def active_token_flce_enabled() -> bool:
    """Whether fused linear cross-entropy slices to supervised tokens using CPU-precomputed indices;
    ``HALO_ACTIVE_TOKEN_FLCE=0`` scores all positions including ignored prompt and padding tokens."""
    return env_flag("HALO_ACTIVE_TOKEN_FLCE", True)


def selective_uncheckpoint_enabled() -> bool:
    """Whether worst-case-guarded selective activation uncheckpointing is enabled;
    ``HALO_SELECTIVE_UNCHECKPOINT=0`` keeps full gradient checkpointing on every layer."""
    return env_flag("HALO_SELECTIVE_UNCHECKPOINT", True)


def selective_uncheckpoint_multirank_enabled() -> bool:
    """Multi-rank selective activation uncheckpointing with rank-synchronized worst-case probing;
    enabled by default and opt-out via ``HALO_SELECTIVE_UNCHECKPOINT_MULTIRANK=0``."""
    return env_flag("HALO_SELECTIVE_UNCHECKPOINT_MULTIRANK", True)


def adamw_fused_step_enabled() -> bool:
    """Whether multi-tensor AdamWBF16 launches on Ampere through Blackwell GPUs and single-rank deferred
    gradient-clipping scale handoff are enabled; ``HALO_ADAMW_FUSED_STEP=0`` falls back to per-tensor launches
    and eager in-place gradient clipping."""
    return env_flag("HALO_ADAMW_FUSED_STEP", True)


def inkling_batched_flex_enabled() -> bool:
    """Whether Inkling 2 relative FlexAttention batches uniform-mask multi-row inputs into a single launch;
    ``HALO_INKLING_BATCHED_FLEX=0`` restores row-by-row execution."""
    return env_flag("HALO_INKLING_BATCHED_FLEX", True)

def fused_multi_lora_enabled() -> bool:
    """Whether sibling-grouped multi-projection PEFT LoRA fusion is enabled."""
    return env_flag("HALO_FUSED_MULTI_LORA", True)


def inkling2_wave11_enabled() -> bool:
    """Whether Wave 11 Inkling 2 direct Triton launch, single-pass attention residual, and direct LoRA dispatch are enabled."""
    return env_flag("HALO_INKLING2_WAVE11", True)


