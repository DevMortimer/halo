
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from halo.models.attention.sdpa_flex_sliding import (
    _SAVED_BYTES_PER_SCORE,
    MATMUL_GLOBAL_BUDGET_BYTES,
    SDPA_FLEX_SLIDING,
)
from halo.models.attention.selection import FLASH_MAX_HEAD_DIM, effective_attn_implementation
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, plan_layers
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.dtensor import local_numel

FUSED_HEAD_LOGIT_BYTES = 128 * 1024 * 1024
DYNAMIC_GC_VRAM_THRESHOLD = 0.92
_EP_ACTIVATION_SKEW = 1.25


def dynamic_gc_layer_checkpointed(index: int, every_n_layers: int) -> bool:
    if every_n_layers == CHECKPOINTING_OFF:
        return False
    if every_n_layers > 0:
        return index % every_n_layers == 0
    return index % -every_n_layers != 0


def dynamic_gc_checkpointed_count(num_layers: int, every_n_layers: int) -> int:
    return sum(dynamic_gc_layer_checkpointed(index, every_n_layers) for index in range(num_layers))


def dynamic_gc_policies(num_layers: int) -> list[int]:
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2, -3, -4, -5, -6, -8, -12, -16):
        count = dynamic_gc_checkpointed_count(num_layers, k)
        if abs(k) <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    if checkpointed < num_layers:
        policies.append(1)
    return policies


def estimate_layer_activation_bytes(model: nn.Module, rows: int, seq: int, *, ep_size: int = 1) -> tuple[list[int], int]:
    base = base_transformers_model(model)
    cfg = text_config(base.config)
    hidden = int(get_config_field(cfg, "hidden_size", 2048) or 2048)
    dense_inter = int(get_config_field(cfg, "intermediate_size", 0) or 0)
    moe_inter = int(get_config_field(cfg, "moe_intermediate_size", 0) or 0)
    top_k = int(get_config_field(cfg, "top_k_experts", None) or get_config_field(cfg, "num_experts_per_tok", None) or 0)
    layer_types = get_config_field(cfg, "layer_types", None)
    per_layer_config = getattr(cfg, "per_layer_config", None)
    num_layers = len(plan_layers(model))
    matmul_scores = effective_attn_implementation(base.config) == SDPA_FLEX_SLIDING
    elem_bytes = 2
    tokens = rows * seq
    shared_per_tok = 4 * hidden + (3 * dense_inter + 2 * hidden if dense_inter > 0 else 0)
    moe_per_tok = 0
    if moe_inter > 0 and top_k > 0:
        skew = _EP_ACTIVATION_SKEW if ep_size > 1 else 1.0
        moe_per_tok = int(top_k * (3 * moe_inter + hidden) * skew)
    layer_bytes = []
    for index in range(num_layers):
        layer_cfg = per_layer_config[index] if per_layer_config else cfg
        heads = int(getattr(layer_cfg, "num_attention_heads", None) or 16)
        kv_heads = int(getattr(layer_cfg, "num_key_value_heads", None) or heads)
        windowed = layer_types[index] == "sliding_attention" if layer_types else False
        head_dim = int((None if windowed else getattr(cfg, "global_head_dim", None)) or getattr(layer_cfg, "head_dim", None) or hidden // heads)
        attn_per_tok = 4 * heads * head_dim + 5 * kv_heads * head_dim
        saved = tokens * (attn_per_tok + shared_per_tok + moe_per_tok) * elem_bytes
        scores = rows * heads * seq * seq * _SAVED_BYTES_PER_SCORE
        if matmul_scores and not windowed and head_dim > FLASH_MAX_HEAD_DIM and scores <= MATMUL_GLOBAL_BUDGET_BYTES:
            saved += scores
        layer_bytes.append(saved)
    return layer_bytes, tokens * hidden * elem_bytes


def _local_bytes(param: torch.Tensor) -> int:
    return local_numel(param) * param.element_size()


def estimate_pending_optimizer_bytes(model: nn.Module) -> int:
    return 2 * sum(_local_bytes(p) for p in model.parameters() if p.requires_grad)


def estimate_pending_gradient_bytes(model: nn.Module) -> int:
    return sum(_local_bytes(p) for p in model.parameters() if p.requires_grad and p.grad is None)


def estimate_unsharded_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters() if local_numel(p) != p.numel())


def select_dynamic_gc_policy(*, layer_bytes: Sequence[int], live_used_bytes: int, pending_opt_bytes: int, layer_input_bytes: int, head_bytes: int, total_bytes: int, pending_grad_bytes: int = 0, unsharded_bytes: int = 0, threshold: float = DYNAMIC_GC_VRAM_THRESHOLD, ) -> tuple[int, int]:
    budget = int(total_bytes * threshold)
    num_layers = len(layer_bytes)
    static_bytes = live_used_bytes + pending_opt_bytes
    predicted = static_bytes + pending_grad_bytes
    for k in dynamic_gc_policies(num_layers):
        dropped = [dynamic_gc_layer_checkpointed(index, k) for index in range(num_layers)]
        kept_bytes = sum(saved for saved, drop in zip(layer_bytes, dropped, strict=True) if not drop)
        recompute_peak = max((saved for saved, drop in zip(layer_bytes, dropped, strict=True) if drop), default=0)
        forward_bytes = unsharded_bytes + head_bytes + kept_bytes + sum(dropped) * layer_input_bytes
        predicted = static_bytes + max(pending_grad_bytes, forward_bytes) + recompute_peak
        if predicted <= budget:
            return k, predicted
    return 1, predicted
