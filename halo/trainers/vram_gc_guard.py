"""Predicted peak VRAM of a training step and the lightest selective gradient-checkpointing policy that fits under 92%
of device total memory; the sub-batch rescue sizes its row slices from it, and :class:`DynamicVRAMGCGuard` moves a
dense run's checkpointing to it."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.env import dynamic_grpo_gc_enabled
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
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Rows of the chunked head loss kept live at once, in bytes: the logits plane never exists whole.
FUSED_HEAD_LOGIT_BYTES = 128 * 1024 * 1024
# Share of device total VRAM above which selective gradient checkpointing engages. A reference sweep's largest batch
# is the largest the base tree fits, and checkpointing a point the base fits costs speed and rescues nothing. With the
# fused head loss the fullest such point of Gemma 4 26B-A4B EP2 on a 141 GB H200 (2,048 x 3) is predicted at 87%.
DYNAMIC_GC_VRAM_THRESHOLD = 0.92
# A dense offline-GRPO step recomputes a whole forward under full checkpointing, so the guard keeps it only where the
# prediction leaves 25% of the device free: the estimate's per-layer bytes come from a Gemma calibration and read up to
# 1 GiB under a Qwen3 LoRA step's actual peak, which at 0.75 stays near 83% on every tight tier; Qwen3-4B at 48 to 56
# GiB on 80 GiB and 141 GiB cards still clears it.
DENSE_GRPO_GC_THRESHOLD = 0.75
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
) -> tuple[int, int]:
    """Return ``(every_n_layers, predicted_peak_bytes)`` for the lightest policy fitting inside
    ``threshold * total_bytes``, or every layer checkpointed and its peak when none fits.

    The backward frees a layer's activations and FSDP2's copy of its parameters as it writes that layer's gradients,
    so the two sides never stack in full and the peak holds the larger: Gemma 4 26B-A4B EP2 peaks at 101.7 GiB at
    1,024 tokens and 101.9 at 2,048."""
    budget = int(total_bytes * threshold)
    num_layers = len(layer_bytes)
    static_bytes = live_used_bytes + pending_opt_bytes
    predicted = static_bytes + pending_grad_bytes
    for k in dynamic_gc_policies(num_layers):
        dropped = [dynamic_gc_layer_checkpointed(index, k) for index in range(num_layers)]
        kept_bytes = sum(saved for saved, drop in zip(layer_bytes, dropped, strict=True) if not drop)
        # A checkpointed layer keeps only its input boundary, and one of them is live during its recompute.
        recompute_peak = max((saved for saved, drop in zip(layer_bytes, dropped, strict=True) if drop), default=0)
        forward_bytes = unsharded_bytes + head_bytes + kept_bytes + sum(dropped) * layer_input_bytes
        predicted = static_bytes + max(pending_grad_bytes, forward_bytes) + recompute_peak
        if predicted <= budget:
            return k, predicted
    return 1, predicted


def is_dense_and_dropout_free(model: nn.Module) -> bool:
    """Whether a recompute replays the forward exactly and no expert routing skews the activation estimate: no experts
    in the config and no active dropout in the modules or the attention."""
    cfg = text_config(base_transformers_model(model).config)
    fields = ("num_experts", "num_local_experts", "n_routed_experts", "attention_dropout", "hidden_dropout", "dropout")
    return not (
        any(get_config_field(cfg, name, 0) for name in fields)
        or any(isinstance(module, nn.Dropout) and module.p > 0 for module in model.modules())
    )


def dense_grpo_guard(model: nn.Module, args, parallelism_config, *, pipelined: bool) -> DynamicVRAMGCGuard | None:
    """The guard for an offline GRPO run that checkpoints every layer of a dense, dropout-free decoder; none where
    another owner sets the policy (an explicit ``every_n_layers``, offload, the plan callback, PP, torch_compile), the
    estimate does not price the layout (EP, CP, TP) or recompute would not replay the forward."""
    config = parallelism_config
    if (
        not args.gradient_checkpointing
        or not dynamic_grpo_gc_enabled()
        or {"every_n_layers", "offload"} & (args.gradient_checkpointing_kwargs or {}).keys()
        or getattr(args, "gradient_checkpointing_plan", "off") != "off"
        or pipelined
        or config.pp_size > 1
        or config.ep_size > 1
        or config.is_cp_mode
        or config.is_tp_mode
        or args.torch_compile
        or not plan_layers(model)
        or not is_dense_and_dropout_free(model)
    ):
        return None
    return DynamicVRAMGCGuard(threshold=DENSE_GRPO_GC_THRESHOLD)


class DynamicVRAMGCGuard:
    """Moves the gradient checkpointing a trainer enabled on every decoder layer to the lightest
    ``dynamic_gc_policies`` policy predicted to fit under ``threshold`` of device memory, read with
    ``torch.cuda.mem_get_info`` before the forward of optimizer step 0 (state still to come) and step 1 (live), then
    again only for a larger batch. A prediction past the budget moves it back toward full checkpointing, so it runs
    both ways. Ranks apply the heaviest policy any asks for, as FSDP2 ranks must recompute the same layers; a
    variable-length run pays one all-reduce a forward."""

    def __init__(self, *, ep_size: int = 1, threshold: float = DYNAMIC_GC_VRAM_THRESHOLD):
        self._ep_size = ep_size
        self._threshold = threshold
        self.active_policy = 1  # every layer checkpointed, as the trainer enabled it
        self._step0_tokens: int | None = None
        self._max_checked_tokens = 0
        self._variable_length = False
        self._warned_no_fit = False

    def before_forward(self, model: nn.Module, input_ids: torch.Tensor, step: int) -> int:
        """COLLECTIVE on a world past one rank, while any rank may still check. Sets each layer's flag and returns the
        policy in force."""
        layers = plan_layers(model)
        if not layers or input_ids.device.type != "cuda":
            return self.active_policy
        rows, seq = input_ids.shape[:2]
        tokens = rows * seq
        distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if step >= 2 and (not self._variable_length if distributed else tokens <= self._max_checked_tokens):
            return self.active_policy

        device = input_ids.device
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        layer_bytes, layer_input = estimate_layer_activation_bytes(model, rows, seq, ep_size=self._ep_size)
        policy, predicted = select_dynamic_gc_policy(
            layer_bytes=layer_bytes,
            live_used_bytes=max(0, total_bytes - free_bytes - cached_free),
            pending_opt_bytes=estimate_pending_optimizer_bytes(model) if step == 0 else 0,
            pending_grad_bytes=estimate_pending_gradient_bytes(model),
            unsharded_bytes=estimate_unsharded_bytes(model),
            layer_input_bytes=layer_input,
            head_bytes=FUSED_HEAD_LOGIT_BYTES,
            total_bytes=total_bytes,
            threshold=self._threshold,
        )
        if predicted > total_bytes and not self._warned_no_fit:
            self._warned_no_fit = True
            if is_global_main_process():
                logger.warning(
                    f"Dynamic VRAM GC guard: {tokens} tokens need {predicted / 1024**3:.1f} GiB with every layer "
                    f"checkpointed, past the device's {total_bytes / 1024**3:.1f} GiB; weights, gradients and optimizer "
                    f"state are not activations, so no checkpointing policy frees them."
                )
        policies = dynamic_gc_policies(len(layers))
        index = policies.index(policy)
        shape_changed = int(step == 1 and self._step0_tokens not in (None, tokens))
        if distributed:
            agreed = torch.tensor([index, shape_changed], device=device, dtype=torch.int64)
            dist.all_reduce(agreed, op=dist.ReduceOp.MAX)
            index, shape_changed = (int(v) for v in agreed.tolist())
        self._variable_length |= bool(shape_changed)
        if step == 0:
            self._step0_tokens = tokens
        self._max_checked_tokens = max(self._max_checked_tokens, tokens)

        # Step 0 writes the flags even for the policy in force: a resumed run's trainer has just re-enabled them.
        if policies[index] != self.active_policy or step == 0:
            for layer_index, layer in enumerate(layers):
                layer.gradient_checkpointing = dynamic_gc_layer_checkpointed(layer_index, policies[index])
            self.active_policy = policies[index]
            if is_global_main_process():
                logger.info(
                    f"Dynamic VRAM GC guard set every_n_layers={self.active_policy} "
                    f"({dynamic_gc_checkpointed_count(len(layers), self.active_policy)}/{len(layers)} layers) for "
                    f"{tokens} tokens (predicted {predicted / 1024**3:.1f} GiB / {total_bytes / 1024**3:.1f} GiB)."
                )
        return self.active_policy
