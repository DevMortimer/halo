"""Predicted peak VRAM of a training step and the lightest selective gradient-checkpointing policy that fits under 92%
of device total memory; the sub-batch rescue sizes its row slices from it."""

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

# Rows of the chunked head loss kept live at once, in bytes: the logits plane never exists whole.
FUSED_HEAD_LOGIT_BYTES = 128 * 1024 * 1024
# Share of device total VRAM above which selective gradient checkpointing engages. A reference sweep's largest batch
# is the largest the base tree fits, and checkpointing a point the base fits costs speed and rescues nothing. With the
# fused head loss the fullest such point of Gemma 4 26B-A4B EP2 on a 141 GB H200 (2,048 x 3) is predicted at 87%.
DYNAMIC_GC_VRAM_THRESHOLD = 0.92
# Per token and vocabulary entry without the fused head loss: the bf16 logits and their softcap plane, the fp32 copy
# the loss reads and the first gradient of the backward. Gemma 4 26B-A4B EP2 peaks at 225.0 GiB at 16,384 tokens.
UNFUSED_HEAD_BYTES = 12
# Extra activation headroom multiplier for dropless EP routing skew across ranks.
_EP_ACTIVATION_SKEW = 1.25


def dynamic_gc_layer_checkpointed(index: int, every_n_layers: int) -> bool:
    """``k > 0`` checkpoints ``index % k == 0``; ``k < 0`` checkpoints the complement (leaving every ``|k|``-th layer
    unchecked) so selective GC can step smoothly between 50% and 100% of layers."""
    if every_n_layers == CHECKPOINTING_OFF:
        return False
    if every_n_layers > 0:
        return index % every_n_layers == 0
    return index % -every_n_layers != 0


def dynamic_gc_checkpointed_count(num_layers: int, every_n_layers: int) -> int:
    return sum(dynamic_gc_layer_checkpointed(index, every_n_layers) for index in range(num_layers))


def dynamic_gc_policies(num_layers: int) -> list[int]:
    """From least to most recompute, strictly increasing in checkpointed layer count."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2, -3, -4, -5, -6, -8, -12, -16):
        count = dynamic_gc_checkpointed_count(num_layers, k)
        if abs(k) <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    if checkpointed < num_layers:
        policies.append(1)
    return policies


def estimate_layer_activation_bytes(
    model: nn.Module, rows: int, seq: int, *, ep_size: int = 1
) -> tuple[list[int], int]:
    """Saved activation bytes of each decoder layer, and of one layer-input boundary, for ``rows`` rows of ``seq``
    tokens in bf16. Measured on CUDA at Gemma 4 26B-A4B's layer widths, 1,024 tokens, the dense part of a sliding
    layer saves 97.9 kB a token and of a global layer 103 kB; this gives 99.7 and 122.2."""
    base = base_transformers_model(model)
    cfg = text_config(base.config)
    hidden = int(get_config_field(cfg, "hidden_size", 2048) or 2048)
    dense_inter = int(get_config_field(cfg, "intermediate_size", 0) or 0)
    moe_inter = int(get_config_field(cfg, "moe_intermediate_size", 0) or 0)
    top_k = int(
        get_config_field(cfg, "top_k_experts", None) or get_config_field(cfg, "num_experts_per_tok", None) or 0
    )
    layer_types = get_config_field(cfg, "layer_types", None)
    per_layer_config = getattr(cfg, "per_layer_config", None)
    num_layers = len(plan_layers(model))
    matmul_scores = effective_attn_implementation(base.config) == SDPA_FLEX_SLIDING

    elem_bytes = 2
    tokens = rows * seq
    # Norm outputs and residual sums of the stream, then the dense MLP's three projections with its input and output.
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
        head_dim = int(
            (None if windowed else getattr(cfg, "global_head_dim", None))
            or getattr(layer_cfg, "head_dim", None)
            or hidden // heads
        )
        # Query: projection, norm, rotary and the attention output. Key: projection, norm, rotary. Value: two.
        attn_per_tok = 4 * heads * head_dim + 5 * kv_heads * head_dim
        saved = tokens * (attn_per_tok + shared_per_tok + moe_per_tok) * elem_bytes
        scores = rows * heads * seq * seq * _SAVED_BYTES_PER_SCORE
        # A wide-head global layer within the budget runs matmul attention, which keeps its softmax plane.
        if matmul_scores and not windowed and head_dim > FLASH_MAX_HEAD_DIM and scores <= MATMUL_GLOBAL_BUDGET_BYTES:
            saved += scores
        layer_bytes.append(saved)
    return layer_bytes, tokens * hidden * elem_bytes


def _local_bytes(param: torch.Tensor) -> int:
    return local_numel(param) * param.element_size()


def estimate_pending_optimizer_bytes(model: nn.Module) -> int:
    """Two AdamW moment tensors per trainable local parameter before step 0 allocates them."""
    return 2 * sum(_local_bytes(p) for p in model.parameters() if p.requires_grad)


def estimate_pending_gradient_bytes(model: nn.Module) -> int:
    """The gradients a backward allocates: one per trainable local parameter that holds none now."""
    return sum(_local_bytes(p) for p in model.parameters() if p.requires_grad and p.grad is None)


def estimate_unsharded_bytes(model: nn.Module) -> int:
    """The whole copy FSDP2 gathers of every sharded parameter for the forward and backward, beside its shard."""
    return sum(p.numel() * p.element_size() for p in model.parameters() if local_numel(p) != p.numel())


def select_dynamic_gc_policy(
    *,
    layer_bytes: Sequence[int],
    live_used_bytes: int,
    pending_opt_bytes: int,
    layer_input_bytes: int,
    head_bytes: int,
    total_bytes: int,
    pending_grad_bytes: int = 0,
    unsharded_bytes: int = 0,
    threshold: float = DYNAMIC_GC_VRAM_THRESHOLD,
    policies: Sequence[int] | None = None,
) -> tuple[int, int]:
    """Return ``(every_n_layers, predicted_peak_bytes)`` for the lightest of ``policies`` (default: every one,
    lightest first) fitting inside ``threshold * total_bytes``, or every layer checkpointed and its peak when none fits.

    The backward frees a layer's activations and FSDP2's copy of its parameters as it writes that layer's gradients,
    so the two sides never stack in full and the peak holds the larger: Gemma 4 26B-A4B EP2 peaks at 101.7 GiB at
    1,024 tokens and 101.9 at 2,048."""
    budget = int(total_bytes * threshold)
    num_layers = len(layer_bytes)
    static_bytes = live_used_bytes + pending_opt_bytes
    predicted = static_bytes + pending_grad_bytes
    for k in policies or dynamic_gc_policies(num_layers):
        dropped = [dynamic_gc_layer_checkpointed(index, k) for index in range(num_layers)]
        kept_bytes = sum(saved for saved, drop in zip(layer_bytes, dropped, strict=True) if not drop)
        # A checkpointed layer keeps only its input boundary, and one of them is live during its recompute.
        recompute_peak = max((saved for saved, drop in zip(layer_bytes, dropped, strict=True) if drop), default=0)
        forward_bytes = unsharded_bytes + head_bytes + kept_bytes + sum(dropped) * layer_input_bytes
        predicted = static_bytes + max(pending_grad_bytes, forward_bytes) + recompute_peak
        if predicted <= budget:
            return k, predicted
    return 1, predicted


def predict_gc_policy(
    model: nn.Module,
    *,
    rows: int,
    seq: int,
    live_used: int,
    total: int,
    ep_size: int,
    first_step: bool,
    policies: Sequence[int] | None = None,
) -> tuple[int, int]:
    """:func:`select_dynamic_gc_policy` for ``rows`` rows of ``seq`` tokens on a device holding ``live_used`` of ``total``
    bytes, the head loss taken as chunked. Adam's state is still to come on the ``first_step``."""
    layer_bytes, layer_input = estimate_layer_activation_bytes(model, rows, seq, ep_size=ep_size)
    return select_dynamic_gc_policy(
        layer_bytes=layer_bytes,
        live_used_bytes=live_used,
        pending_opt_bytes=estimate_pending_optimizer_bytes(model) if first_step else 0,
        pending_grad_bytes=estimate_pending_gradient_bytes(model),
        unsharded_bytes=estimate_unsharded_bytes(model),
        layer_input_bytes=layer_input,
        head_bytes=FUSED_HEAD_LOGIT_BYTES,
        total_bytes=total,
        policies=policies,
    )
