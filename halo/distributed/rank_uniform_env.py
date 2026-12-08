"""Job-wide settings every rank must agree on, and the COLLECTIVE check that refuses a divergence."""

import os
from datetime import timedelta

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
    dynamic_gc_guard_enabled,
    fast_offline_grpo_enabled,
    fast_text_gigatoken_enabled,
    fast_text_native_enabled,
    fs_probe_timeout,
    fused_wrapper_loss_enabled,
    lazy_load_threads,
    moe_post_router_fusion_enabled,
    moe_triton_grouped_mm_mode,
    nccl_timeout,
    packed_offline_grpo_enabled,
    selective_uncheckpoint_enabled,
    selective_uncheckpoint_multirank_enabled,
    softcap_flce_enabled,
    store_timeout,
    sub_batch_rescue_enabled,
    tiled_global_attention_enabled,
    weight_sync_gather_ahead,
)
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.ranks import has_process_group
from halo.weight_sync.parity_probe import resolve_parity_probe_mode

# Fixed by the launch or written identically on every rank (``full_determinism``), so one join per process is enough.
_env_uniformity_verified = False


def rank_uniform_settings() -> dict[str, object]:
    """Settings every rank of a collective path must agree on, as resolved values, so a launcher exporting a default on
    the head node only still passes. ``EP_DISABLE_GIN`` is DeepEP's raw string; unset or blank, the elastic backend
    derives it from topology identically on every rank of a group."""
    return {
        "HALO_EP_CAPACITY_DEDUP": EP_CAPACITY_DEDUP,
        "HALO_DEEPEP_GPU_TIMEOUT_SECONDS": DEEPEP_GPU_TIMEOUT_S,
        "HALO_DEEPEP_NUM_SMS": DEEPEP_NUM_SMS,
        "HALO_DEEPEP_NUM_QPS": DEEPEP_NUM_QPS,
        "HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK": GIN_MAX_TOKENS_PER_RANK,
        # In the operator's unit, so a divergence message names a value they can grep for.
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
        "HALO_ACTIVE_TOKEN_FLCE": active_token_flce_enabled(),
        "HALO_ADAMW_FUSED_STEP": adamw_fused_step_enabled(),
        "HALO_SELECTIVE_UNCHECKPOINT": selective_uncheckpoint_enabled(),
        "HALO_SELECTIVE_UNCHECKPOINT_MULTIRANK": selective_uncheckpoint_multirank_enabled(),
        "HALO_SUB_BATCH_RESCUE": sub_batch_rescue_enabled(),
        "HALO_TILED_GLOBAL_ATTENTION": tiled_global_attention_enabled(),
        "HALO_MOE_POST_ROUTER_FUSION": moe_post_router_fusion_enabled(),
        "HALO_MOE_TRITON_GROUPED_MM": moe_triton_grouped_mm_mode(),
        "HALO_DYNAMIC_GC_GUARD": dynamic_gc_guard_enabled(),
        "HALO_FAST_OFFLINE_GRPO": fast_offline_grpo_enabled(),
        "HALO_FAST_TEXT_GIGATOKEN": fast_text_gigatoken_enabled(),
        "HALO_FAST_TEXT_NATIVE": fast_text_native_enabled(),
        "HALO_FUSED_WRAPPER_LOSS": fused_wrapper_loss_enabled(),
        "HALO_LAZY_LOAD_THREADS": lazy_load_threads(),
        "HALO_PACKED_OFFLINE_GRPO": packed_offline_grpo_enabled(),
        "HALO_SOFTCAP_FLCE": softcap_flce_enabled(),
    }


def agree_rank_uniform_env() -> None:
    """COLLECTIVE over the world, once per process: raise when ranks disagree on a setting, since a divergence hangs
    (with ``HALO_EP_CAPACITY_DEDUP`` off a rank runs the capacity all-reduce on every MoE layer, its peers once).
    Latches only once a process group exists. Also refuses a negative ``HALO_CHECKPOINT_WRITE_THREADS`` and a
    negative ``HALO_CHECKPOINT_WRITERS_PER_NODE``."""
    global _env_uniformity_verified
    if _env_uniformity_verified:
        return
    reject_divergent_settings(
        rank_uniform_settings(),
        "Rank-uniform toolkit environment",
        "Every rank of the job must agree on these — the check is world-wide, because "
        "HALO_EP_CAPACITY_DEDUP changes how many collectives a rank runs, HALO_GRAD_BUCKET_MB sets "
        "the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA sweeps alike), "
        "HALO_CHECKPOINT_WRITE_THREADS whether a rank refuses a save its peers have entered, "
        "HALO_CHECKPOINT_WRITERS_PER_NODE which ranks retain which chunks of a gathered save, "
        "DIST_NCCL_TIMEOUT_MINUTES / DIST_STORE_TIMEOUT_HOURS decide which rank gives up on a join "
        "first, DIST_FS_PROBE_TIMEOUT_SECONDS how long every rank looks for the filesystem probe's file, "
        "FLASH_ATTENTION_DETERMINISTIC which attention backend a head_dim-256 model loads (FA4 or its "
        "fallback), HALO_FLEX_SLIDING and HALO_TILED_GLOBAL_ATTENTION which kernels an SDPA run of a sliding-window or wide-head model loads, "
        "HALO_FP32_MATMUL_PRECISION whether a rank's fp32 matmuls round through TF32, "
        "HALO_WEIGHT_SYNC_GATHER_AHEAD the order in which the RL weight sync issues its expert gathers, "
        "HALO_WEIGHT_SYNC_PARITY_PROBE whether a rank runs the first push's probe forward, "
        "HALO_SUB_BATCH_RESCUE whether a rank joins the pre-forward slice-count vote, "
        "HALO_SELECTIVE_UNCHECKPOINT and HALO_SELECTIVE_UNCHECKPOINT_MULTIRANK whether ranks selectively uncheckpoint decoder layers, "
        "HALO_ADAMW_FUSED_STEP whether ranks use multi-tensor AdamWBF16 launches and deferred gradient clipping, "
        "HALO_MOE_POST_ROUTER_FUSION and HALO_MOE_TRITON_GROUPED_MM which MoE expert fusion and "
        "grouped-GEMM kernels every rank launches, and the rest are wire "
        "parameters shared by both ends of the all-to-all.",
    )
    # Agreed by now, so a refused count raises on every rank before a save's first gather.
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()