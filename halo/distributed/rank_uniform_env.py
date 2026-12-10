"""Job-wide settings every rank must agree on, plus the AST/runtime coverage self-check."""

from __future__ import annotations

import ast
import os
import re
from datetime import timedelta
from pathlib import Path

from halo.checkpoint.writing import (
    resolve_checkpoint_write_threads,
    resolve_checkpoint_writers_per_node,
    validate_checkpoint_write_threads,
    validate_checkpoint_writers_per_node,
)
from halo.distributed.expert_parallel.deepep.capacity import GIN_MAX_TOKENS_PER_RANK
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_CAPACITY_DEDUP,
)
from halo.distributed.grad_reduce import GRAD_BUCKET_MB
from halo.env import (
    active_token_flce_enabled,
    adamw_fused_step_enabled,
    env_flag,
    env_positive_int,
    ep_shared_overlap_enabled,
    ep_weight_ship_enabled,
    exact_step_enabled,
    fast_offline_grpo_enabled,
    fast_text_gigatoken_enabled,
    fast_text_native_enabled,
    fs_probe_timeout,
    fused_lora_enabled,
    fused_multi_lora_enabled,
    grpo_shared_prefix_kv_enabled,
    lazy_load_threads,
    nccl_timeout,
    qwen3_wave9_enabled,
    sm90_fp8_linear_enabled,
    store_timeout,
    weight_sync_gather_ahead,
    zero_sync_step_enabled,
)
from halo.kernels.fused_glu import fused_glu_enabled
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.ranks import has_process_group
from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES
from halo.weight_sync.parity_probe import resolve_parity_probe_mode

_env_uniformity_verified = False

_HALO_ENV_RE = re.compile(r"^HALO_[A-Z0-9_]+$")

_LOCAL_ENV_PREFIXES = ("HALO_S3_", "HALO_SANDBOX_")
_LOCAL_ENV_SUFFIXES = (
    "_TIMEOUT_SECONDS",
    "_DATA_ROOT",
    "_TORCH_NUM_THREADS",
    "_EVAL_EXTRA_BODY",
    "_PREFLIGHT_PARALLELISM",
    "_WEIGHT_SYNC_MEM_LOG",
)

_UPSTREAM_STATIC_ENV_MODULES = frozenset(
    {
        "data.sources.dataset_cache",
        "data.sources.s3_client",
        "diagnostics.py_spy",
        "distributed.expert_parallel.deepep.capacity",
        "distributed.expert_parallel.deepep.settings",
        "distributed.grad_reduce",
        "kernels.fused_glu",
        "trainers.grpo.rollout.engine_preflight",
        "weight_sync.chunking",
        "weight_sync.clients.base",
        "weight_sync.transport.bounded_waits",
    }
)


def _is_rank_local(var: str) -> bool:
    return var.startswith(_LOCAL_ENV_PREFIXES) or var.endswith(_LOCAL_ENV_SUFFIXES)


def rank_uniform_settings() -> dict[str, object]:
    """Settings every rank of a collective path must agree on, as resolved values."""
    return {
        "HALO_EP_CAPACITY_DEDUP": EP_CAPACITY_DEDUP,
        "HALO_DEEPEP_GPU_TIMEOUT_SECONDS": DEEPEP_GPU_TIMEOUT_S,
        "HALO_DEEPEP_NUM_SMS": DEEPEP_NUM_SMS,
        "HALO_DEEPEP_NUM_QPS": DEEPEP_NUM_QPS,
        "HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK": GIN_MAX_TOKENS_PER_RANK,
        "HALO_GRAD_BUCKET_MB": GRAD_BUCKET_MB,
        "HALO_CHECKPOINT_WRITE_THREADS": resolve_checkpoint_write_threads(),
        "HALO_CHECKPOINT_WRITERS_PER_NODE": resolve_checkpoint_writers_per_node(),
        "DIST_NCCL_TIMEOUT_MINUTES": nccl_timeout() // timedelta(minutes=1),
        "DIST_STORE_TIMEOUT_HOURS": store_timeout() // timedelta(hours=1),
        "DIST_FS_PROBE_TIMEOUT_SECONDS": fs_probe_timeout() // timedelta(seconds=1),
        "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN", "").strip() or None,
        FLASH_ATTENTION_DETERMINISTIC_ENV: flash_attention_deterministic(),
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
        "HALO_FP32_MATMUL_PRECISION": resolved_float32_matmul_precision(),
        "HALO_WEIGHT_SYNC_GATHER_AHEAD": weight_sync_gather_ahead(),
        "HALO_WEIGHT_SYNC_PARITY_PROBE": resolve_parity_probe_mode(),
        "HALO_WEIGHT_SYNC_CHUNK_MB": WEIGHT_SYNC_CHUNK_BYTES >> 20,
        "HALO_FUSED_GLU": fused_glu_enabled(),
        "HALO_DEEPGEMM_NATIVE": env_flag("HALO_DEEPGEMM_NATIVE", True),
        "HALO_DSA_MATMUL": env_flag("HALO_DSA_MATMUL", False),
        "HALO_FLA_L2NORM_FIXED_NB": env_flag("HALO_FLA_L2NORM_FIXED_NB", True),
        "HALO_GATED_RESIDUAL_KERNELS": env_flag("HALO_GATED_RESIDUAL_KERNELS", True),
        "HALO_HC_KERNELS": env_flag("HALO_HC_KERNELS", True),
        "HALO_LOWP_WEIGHT_CACHE": env_flag("HALO_LOWP_WEIGHT_CACHE", True),
        "HALO_PP_FUSED_HEAD_LOSS": env_flag("HALO_PP_FUSED_HEAD_LOSS", True),
        "HALO_QSA_KERNEL": env_flag("HALO_QSA_KERNEL", True),
        "HALO_QSA_INDEXER_MIB": env_positive_int("HALO_QSA_INDEXER_MIB", 256),
        "HALO_ACTIVE_TOKEN_FLCE": active_token_flce_enabled(),
        "HALO_ADAMW_FUSED_STEP": adamw_fused_step_enabled(),
        "HALO_EP_SHARED_OVERLAP": ep_shared_overlap_enabled(),
        "HALO_EP_WEIGHT_SHIP": ep_weight_ship_enabled(),
        "HALO_EXACT_STEP": exact_step_enabled(),
        "HALO_FAST_OFFLINE_GRPO": fast_offline_grpo_enabled(),
        "HALO_FAST_TEXT_GIGATOKEN": fast_text_gigatoken_enabled(),
        "HALO_FAST_TEXT_NATIVE": fast_text_native_enabled(),
        "HALO_FUSED_LORA": fused_lora_enabled(),
        "HALO_FUSED_MULTI_LORA": fused_multi_lora_enabled(),
        "HALO_GRPO_SHARED_PREFIX_KV": grpo_shared_prefix_kv_enabled(),
        "HALO_LAZY_LOAD_THREADS": lazy_load_threads(),
        "HALO_QWEN3_WAVE9": qwen3_wave9_enabled(),
        "HALO_SM90_FP8_LINEAR": sm90_fp8_linear_enabled(),
        "HALO_ZERO_SYNC_STEP": zero_sync_step_enabled(),
    }


def verify_rank_uniform_env_coverage(package_root: Path | None = None) -> list[str]:
    """Verify every non-local HALO_* toggle is registered and never cached at module import."""
    pkg = package_root or Path(__file__).resolve().parents[1]
    registered = set(rank_uniform_settings().keys())
    env_file = pkg.joinpath("env" + ".py")
    env_funcs = {n.name for n in ast.parse(env_file.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef)}
    issues: list[str] = []
    for py in sorted(pkg.rglob("*.py")):
        mod = ".".join(py.relative_to(pkg).with_suffix("").parts)
        if mod == "distributed.rank_uniform_env":
            continue
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and _HALO_ENV_RE.match(arg.value)
                        and not _is_rank_local(arg.value)
                        and arg.value not in registered
                    ):
                        issues.append(f"unregistered toggle {arg.value} in {mod}")
        if mod != "env" and mod not in _UPSTREAM_STATIC_ENV_MODULES and ".env" in src:
            imported = {
                alias.asname or alias.name
                for n in tree.body
                if isinstance(n, ast.ImportFrom) and n.module and n.module.endswith(".env")
                for alias in n.names
            }
            for n in tree.body:
                if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                    for sub in ast.walk(n.value):
                        if isinstance(sub, ast.Call):
                            fn = sub.func
                            nm = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
                            if nm in imported and nm in env_funcs:
                                issues.append(f"{mod}:{n.lineno} caches env.{nm}() at import time")
    return sorted(set(issues))


def agree_rank_uniform_env() -> None:
    """COLLECTIVE over the world, once per process: raise when ranks disagree on a job-wide setting."""
    global _env_uniformity_verified
    if _env_uniformity_verified:
        return
    reject_divergent_settings(
        rank_uniform_settings(),
        "Rank-uniform toolkit environment",
        "Every rank of the job must agree on every registered toolkit environment toggle before entering collectives.",
    )
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()
