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


def softcap_flce_enabled() -> bool:
    return env_flag("HALO_SOFTCAP_FLCE", default=True)


def fast_offline_grpo_enabled() -> bool:
    """Whether offline GRPO scores completions from the backbone's hidden state and the head in chunks over real tokens,
    with the logits plane of a full forward never built; ``HALO_FAST_OFFLINE_GRPO=0`` takes the model's own forward."""
    return env_flag("HALO_FAST_OFFLINE_GRPO", True)


def packed_offline_grpo_enabled() -> bool:
    """Whether offline GRPO runs a batch's real tokens as one packed ``[1, N]`` row where the model's attention keeps the
    documents apart; ``HALO_PACKED_OFFLINE_GRPO=0`` runs the padded rows."""
    return env_flag("HALO_PACKED_OFFLINE_GRPO", True)


def fused_wrapper_loss_enabled() -> bool:
    """Whether a Gemma 4 multimodal wrapper's SFT forward scores its labels through the fused head loss."""
    return env_flag("HALO_FUSED_WRAPPER_LOSS", True)


def sub_batch_rescue_enabled() -> bool:
    """Whether a micro-batch that does not fit in memory in the first optimizer steps is trained as row slices;
    ``HALO_SUB_BATCH_RESCUE=0`` trains it whole."""
    return env_flag("HALO_SUB_BATCH_RESCUE", True)


def dynamic_gc_guard_enabled() -> bool:
    """Whether SFT runs a dynamic ``mem_get_info`` selective gradient-checkpointing guard when ``gradient_checkpointing``
    is off; ``HALO_DYNAMIC_GC_GUARD=0`` disables it."""
    return env_flag("HALO_DYNAMIC_GC_GUARD", True)


def moe_post_router_fusion_enabled() -> bool:
    """``HALO_MOE_POST_ROUTER_FUSION=0`` disables weighted-GLU commutation, bias fusion, and fast permute."""
    return env_flag("HALO_MOE_POST_ROUTER_FUSION", True)


def moe_triton_grouped_mm_mode() -> str:
    """Resolved ``HALO_MOE_TRITON_GROUPED_MM`` setting: ``"auto"`` (SM < 90), ``"on"``, or ``"off"``."""
    raw = (env_str("HALO_MOE_TRITON_GROUPED_MM") or "auto").strip().lower()
    if raw == "auto":
        return "auto"
    parsed = parse_flag(raw)
    return "on" if parsed else "off"


def active_token_flce_enabled() -> bool:
    """Whether fused linear cross-entropy slices to supervised tokens using CPU-precomputed indices;
    ``HALO_ACTIVE_TOKEN_FLCE=0`` scores all positions including ignored prompt and padding tokens."""
    return env_flag("HALO_ACTIVE_TOKEN_FLCE", True)


def selective_uncheckpoint_enabled() -> bool:
    """Whether worst-case-guarded selective activation uncheckpointing is enabled;
    ``HALO_SELECTIVE_UNCHECKPOINT=0`` keeps full gradient checkpointing on every layer."""
    return env_flag("HALO_SELECTIVE_UNCHECKPOINT", True)


def selective_uncheckpoint_multirank_enabled() -> bool:
    """Opt-in multi-rank selective activation uncheckpointing with rank-synchronized worst-case probing;
    default off so distributed EP/FSDP runs keep full checkpointing unless explicitly opted in."""
    return env_flag("HALO_SELECTIVE_UNCHECKPOINT_MULTIRANK", False)


def adamw_fused_step_enabled() -> bool:
    """Whether multi-tensor AdamWBF16 launches on Ampere through Blackwell GPUs and single-rank deferred
    gradient-clipping scale handoff are enabled; ``HALO_ADAMW_FUSED_STEP=0`` falls back to per-tensor launches
    and eager in-place gradient clipping."""
    return env_flag("HALO_ADAMW_FUSED_STEP", True)


def tiled_global_attention_enabled() -> bool:
    """Whether wide-head global causal layers past the full-score budget run Q-tiled TensorCore attention
    instead of mem-efficient SDPA; ``HALO_TILED_GLOBAL_ATTENTION=0`` restores stock SDPA."""
    return env_flag("HALO_TILED_GLOBAL_ATTENTION", True)
