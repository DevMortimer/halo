"""Dynamic pre-step VRAM OOM-rescue selective gradient-checkpointing guard for SFT runs configured with
``gradient_checkpointing: false``. Keeps GC completely off whenever the predicted activation footprint fits under 88%
of device total memory (preserving full GC-off throughput) and activates the lightest ``every_n`` checkpointing policy
only when needed to fit on 80 GB H100 / 141 GB H200."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.kernels.gemma4_softcap_flce import _FLCE_TARGET_LOGIT_BYTES
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, plan_layers
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Share of device total VRAM above which selective gradient checkpointing engages.
DYNAMIC_GC_VRAM_THRESHOLD = 0.88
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


def estimate_layer_activation_bytes(model: nn.Module, num_tokens: int, *, ep_size: int = 1) -> tuple[int, int]:
    """Conservative per-layer saved activation bytes and layer input bytes for ``num_tokens`` tokens in bf16.
    Calibrated against Gemma 4 26B-A4B (dense + MoE routed MLP + wide-head SDPA) and general decoder models."""
    base = base_transformers_model(model)
    cfg = text_config(base.config)
    hidden = int(get_config_field(cfg, "hidden_size", 2048) or 2048)
    n_heads = int(get_config_field(cfg, "num_attention_heads", 16) or 16)
    head_dim = int(
        get_config_field(cfg, "global_head_dim", None)
        # Gemma 4 has 256 on sliding layers and 512 on global ones; the widest keeps this an upper bound.
        or get_config_field(cfg, "head_dim", None, per_layer_reduce=max)
        or (hidden // max(n_heads, 1))
    )
    dense_inter = int(get_config_field(cfg, "intermediate_size", 0) or 0)
    moe_inter = int(get_config_field(cfg, "moe_intermediate_size", 0) or 0)
    top_k = int(
        get_config_field(cfg, "top_k_experts", None)
        or get_config_field(cfg, "num_experts_per_tok", None)
        or 0
    )

    elem_bytes = 2
    attn_per_tok = (4 * hidden + 2 * n_heads * head_dim) * elem_bytes
    dense_per_tok = (3 * dense_inter + 2 * hidden) * elem_bytes if dense_inter > 0 else 0
    moe_per_tok = 0
    if moe_inter > 0 and top_k > 0:
        skew = _EP_ACTIVATION_SKEW if ep_size > 1 else 1.0
        moe_per_tok = int(top_k * (3 * moe_inter + hidden) * elem_bytes * skew)

    per_layer = num_tokens * (attn_per_tok + dense_per_tok + moe_per_tok)
    layer_input = num_tokens * hidden * elem_bytes
    return per_layer, layer_input


def estimate_pending_optimizer_bytes(model: nn.Module) -> int:
    """Two AdamW moment tensors per trainable local parameter before step 0 allocates them."""
    return 2 * sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)


def select_dynamic_gc_policy(
    *,
    num_layers: int,
    live_used_bytes: int,
    pending_opt_bytes: int,
    per_layer_bytes: int,
    layer_input_bytes: int,
    head_bytes: int,
    total_bytes: int,
    threshold: float = DYNAMIC_GC_VRAM_THRESHOLD,
) -> tuple[int, int]:
    """Return ``(every_n_layers, predicted_peak_bytes)`` for the lightest policy fitting inside ``threshold * total_bytes``."""
    budget = int(total_bytes * threshold)
    policies = dynamic_gc_policies(num_layers)
    base_bytes = live_used_bytes + pending_opt_bytes + head_bytes
    for k in policies:
        checkpointed = dynamic_gc_checkpointed_count(num_layers, k)
        uncheckpointed = num_layers - checkpointed
        # Checkpointed layers keep only their input boundary plus one live layer during recompute.
        recompute_peak = per_layer_bytes if checkpointed > 0 else 0
        predicted = base_bytes + uncheckpointed * per_layer_bytes + checkpointed * layer_input_bytes + recompute_peak
        if predicted <= budget or k == 1:
            return k, predicted
    return 1, base_bytes + num_layers * layer_input_bytes + per_layer_bytes


class DynamicVRAMGCGuard:
    """Pre-step ``mem_get_info`` selective GC guard for ``gradient_checkpointing: false`` SFT runs.

    Checks step 0 (including pending optimizer states) and step 1 (post-optimizer steady state). On uniform-length /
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
        base = base_transformers_model(model)
        self._vocab_size = int(get_config_field(text_config(base.config), "vocab_size", 0) or 0)

    @property
    def active_policy(self) -> int:
        return self._active_policy

    @property
    def gc_installed(self) -> bool:
        return self._gc_installed

    def _batch_tokens(self, inputs: dict) -> tuple[int, torch.device | None]:
        tensor = inputs.get("input_ids")
        if tensor is None:
            tensor = inputs.get("inputs_embeds")
            if tensor is None:
                return 0, None
            return int(tensor.shape[0] * tensor.shape[1]), tensor.device
        return int(tensor.numel()), tensor.device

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
        tokens, device = self._batch_tokens(inputs)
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
        per_layer, layer_input = estimate_layer_activation_bytes(self._model, tokens, ep_size=self._ep_size)
        head_bytes = _FLCE_TARGET_LOGIT_BYTES if fused_head_loss else tokens * self._vocab_size * 8

        local_policy, predicted = select_dynamic_gc_policy(
            num_layers=self._num_layers,
            live_used_bytes=live_used,
            pending_opt_bytes=pending_opt,
            per_layer_bytes=per_layer,
            layer_input_bytes=layer_input,
            head_bytes=head_bytes,
            total_bytes=total_bytes,
            threshold=self._threshold,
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
