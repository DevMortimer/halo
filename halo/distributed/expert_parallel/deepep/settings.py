"""Job-wide DeepEP knobs, read once from the environment. Imports no backend or process group, so the rank-uniform
check reads them without loading DeepEP, and a test reloads this module alone to re-resolve them."""

from halo.env import (
    env_flag,
    env_non_negative_int,
    env_positive_int,
    ep_pipeline_auto,
    ep_pipeline_chunks,
    ep_pipeline_max_tokens_per_chunk,
    ep_replay_evict_combined,
    ep_replay_offload_combined,
)

# 0 restores the per-layer capacity all-reduce, for a model whose later MoE layers dispatch more
# tokens than its first.
EP_CAPACITY_DEDUP = env_flag("HALO_EP_CAPACITY_DEDUP", True)
# Device-side spin budget for the dispatch/combine NVLink barrier, in seconds (DeepEP's own default is 100). The clock
# starts when a rank enters the barrier, so it bounds rank skew, not idle time; save paths and teardown first align
# ranks on host-blocking collectives. Raise it only for a legitimately skewed phase that can outlast it.
DEEPEP_DEFAULT_GPU_TIMEOUT_S = 100
DEEPEP_GPU_TIMEOUT_S = env_positive_int("HALO_DEEPEP_GPU_TIMEOUT_SECONDS", DEEPEP_DEFAULT_GPU_TIMEOUT_S)
# Dispatch/combine SM count (0 = auto), honoured by both backends.
DEEPEP_NUM_SMS = env_non_negative_int("HALO_DEEPEP_NUM_SMS", 0)
# RDMA queue-pair count (0 = auto); more QPs help the latency-bound all-to-all on EFA Gin. The
# elastic backend only: V1 takes no per-call QP count, so the legacy backend warns instead.
DEEPEP_NUM_QPS = env_non_negative_int("HALO_DEEPEP_NUM_QPS", 0)
# SM count when get_theoretical_num_sms divides by zero on an inter-node Blackwell topology.
DEEPEP_DEFAULT_INTERNODE_NUM_SMS = 24
# Token-sliced modulo pipeline chunk count (0 = auto, 1 = off, >= 2 = fixed slices per MoE layer).
EP_PIPELINE_CHUNKS = ep_pipeline_chunks()
# Auto-enable token slicing whenever tokens/rank exceeds EP_PIPELINE_MAX_TOKENS_PER_CHUNK.
EP_PIPELINE_AUTO = ep_pipeline_auto()
# Per-slice token cap in auto mode; keeps ElasticBuffer safely below the 64k deadlock ceiling.
EP_PIPELINE_MAX_TOKENS_PER_CHUNK = ep_pipeline_max_tokens_per_chunk()
# Evict redundant cached combine outputs from RecomputeScope during checkpointed MoE forwards.
EP_REPLAY_EVICT_COMBINED = ep_replay_evict_combined()
# Offload cached combine outputs to pinned host memory when a post-combine norm reads their values.
EP_REPLAY_OFFLOAD_COMBINED = ep_replay_offload_combined()
