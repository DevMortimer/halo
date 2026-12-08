"""Dynamic pre-step VRAM OOM-rescue selective gradient-checkpointing guard for SFT runs configured with
``gradient_checkpointing: false``. Keeps GC completely off whenever the predicted peak of a step fits under 92% of
device total memory (preserving full GC-off throughput) and activates the lightest ``every_n`` checkpointing policy
only when needed to fit."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.kernels.gemma4_softcap_flce import _FLCE_TARGET_LOGIT_BYTES
from halo.models.attention.sdpa_flex_sliding import (
    _SAVED_BYTES_PER_SCORE,
    MATMUL_GLOBAL_BUDGET_BYTES,
    SDPA_FLEX_SLIDING,
)
from halo.models.attention.selection import FLASH_MAX_HEAD_DIM, effective_attn_implementation
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, plan_layers
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.dtensor import local_numel
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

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


class DynamicVRAMGCGuard:
    """Pre-step ``mem_get_info`` selective GC guard for ``gradient_checkpointing: false`` SFT runs.

    Checks step 0 (including pending optimizer states) and step 1 (post-optimizer steady state), each with the
    gradients the backward is about to allocate and the copies FSDP2 gathers. On uniform-length /
    packed runs, steps >= 2 exit with zero CUDA calls and zero collectives. On variable-length runs, ranks agree on
    re-checking via a 1-int ``all_reduce(MAX)`` so FSDP2/EP checkpointing flags never diverge across ranks."""

    def __init__(
        self,
        model: nn.Module,
        *,
        ep_size: int = 1,
        threshold: float = DYNAMIC_GC_VRAM_THRESHOLD,
    ):
        self._model = model
        self._ep_size = ep_size
        self._threshold = threshold
        self._layers = plan_layers(model)
        self._num_layers = len(self._layers)
        self._policies = dynamic_gc_policies(self._num_layers) if self._num_layers > 0 else [CHECKPOINTING_OFF]
        self._gc_installed = False
        self._active_policy = CHECKPOINTING_OFF
        self._step_count = 0
        self._step0_tokens: int | None = None
        self._max_checked_tokens = 0
        self._variable_length = False
        self._pending_opt_bytes = estimate_pending_optimizer_bytes(model)
        self._unsharded_bytes = estimate_unsharded_bytes(model)
        self._warned_no_fit = False
        base = base_transformers_model(model)
        self._vocab_size = int(get_config_field(text_config(base.config), "vocab_size", 0) or 0)

    @property
    def active_policy(self) -> int:
        return self._active_policy

    @property
    def gc_installed(self) -> bool:
        return self._gc_installed

    def _batch_shape(self, inputs: dict) -> tuple[int, int, torch.device | None]:
        """``(rows, seq, device)`` of the batch, ``(0, 0, None)`` when it carries no token tensor."""
        tensor = inputs.get("input_ids")
        if tensor is None:
            tensor = inputs.get("inputs_embeds")
        if tensor is None:
            return 0, 0, None
        return int(tensor.shape[0]), int(tensor.shape[1]), tensor.device

    def _apply_policy(self, every_n: int, predicted: int, total_bytes: int, tokens: int) -> None:
        if every_n == self._active_policy:
            return
        base = base_transformers_model(self._model)
        if every_n != CHECKPOINTING_OFF and not self._gc_installed:
            enable_scoped_gradient_checkpointing(base, gradient_checkpointing_kwargs={"use_reentrant": False})
            self._layers = plan_layers(self._model)
            self._gc_installed = True
        for index, layer in enumerate(self._layers):
            layer.gradient_checkpointing = dynamic_gc_layer_checkpointed(index, every_n)
        self._active_policy = every_n
        if is_global_main_process():
            ckpt_count = dynamic_gc_checkpointed_count(self._num_layers, every_n)
            logger.info(
                f"Dynamic VRAM GC guard set every_n_layers={every_n} ({ckpt_count}/{self._num_layers} layers) "
                f"for {tokens} tokens (predicted {predicted / 1024**3:.1f} GiB / {total_bytes / 1024**3:.1f} GiB)."
            )

    def before_forward(self, inputs: dict, *, fused_head_loss: bool) -> int:
        if self._num_layers == 0:
            return CHECKPOINTING_OFF
        rows, seq, device = self._batch_shape(inputs)
        tokens = rows * seq
        if tokens <= 0 or device is None or device.type != "cuda":
            return self._active_policy

        distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        step = self._step_count
        self._step_count += 1

        if step >= 2:
            if not distributed and tokens <= self._max_checked_tokens:
                return self._active_policy
            if distributed and not self._variable_length:
                return self._active_policy

        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        live_used = max(0, (total_bytes - free_bytes) - cached_free)
        pending_opt = self._pending_opt_bytes if step == 0 else 0
        layer_bytes, layer_input = estimate_layer_activation_bytes(self._model, rows, seq, ep_size=self._ep_size)
        head_bytes = _FLCE_TARGET_LOGIT_BYTES if fused_head_loss else tokens * self._vocab_size * UNFUSED_HEAD_BYTES

        local_policy, predicted = select_dynamic_gc_policy(
            layer_bytes=layer_bytes,
            live_used_bytes=live_used,
            pending_opt_bytes=pending_opt,
            pending_grad_bytes=estimate_pending_gradient_bytes(self._model),
            unsharded_bytes=self._unsharded_bytes,
            layer_input_bytes=layer_input,
            head_bytes=head_bytes,
            total_bytes=total_bytes,
            threshold=self._threshold,
        )
        if predicted > total_bytes and not self._warned_no_fit:
            self._warned_no_fit = True
            if is_global_main_process():
                logger.warning(
                    f"Dynamic VRAM GC guard: {tokens} tokens need {predicted / 1024**3:.1f} GiB with every layer "
                    f"checkpointed, past the device's {total_bytes / 1024**3:.1f} GiB. Weights, gradients and optimizer "
                    f"state are not activations, so no checkpointing policy frees them."
                )
        policy_idx = self._policies.index(local_policy)
        shape_changed = int(step == 1 and self._step0_tokens is not None and tokens != self._step0_tokens)

        if distributed:
            sync = torch.tensor([policy_idx, shape_changed], device=device, dtype=torch.int64)
            dist.all_reduce(sync, op=dist.ReduceOp.MAX)
            policy_idx = int(sync[0].item())
            if step == 1 and int(sync[1].item()) > 0:
                self._variable_length = True
        elif step == 1 and shape_changed:
            self._variable_length = True

        if step == 0:
            self._step0_tokens = tokens
        if tokens > self._max_checked_tokens:
            self._max_checked_tokens = tokens

        chosen = self._policies[policy_idx]
        self._apply_policy(chosen, predicted, total_bytes, tokens)
        return chosen
