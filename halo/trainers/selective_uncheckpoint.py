"""Worst-case-guarded selective activation uncheckpointing with a 20% VRAM reserve and OOM fallback.

Probes worst-case ``max_seq_len x micro_batch_size`` saved activations once before step 1, unlocks the largest safe
suffix of decoder layers under 80% of device memory with zero steady-state syncs, and reverts on OOM."""

from __future__ import annotations

import contextlib
import gc
import logging
from collections.abc import Sequence
from itertools import chain
from typing import Any

import torch
import torch.nn as nn

from halo.env import selective_uncheckpoint_enabled, selective_uncheckpoint_multirank_enabled
from halo.models.gradient_checkpointing import RecomputeScope
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.config_access import get_config_field, text_config
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run
from halo.trainers.vram_gc_guard import (
    estimate_layer_activation_bytes,
    estimate_pending_gradient_bytes,
    estimate_pending_optimizer_bytes,
    estimate_unsharded_bytes,
)

logger = logging.getLogger(__name__)

# Hard 20% free-VRAM safety reserve: uncheckpoint only layers whose worst-case peak fits inside 80% of total VRAM.
SELECTIVE_UNCHECKPOINT_THRESHOLD = 0.80
# Chunked fused head loss keeps a bounded logits tile live rather than the full [B, S, V] plane.
SELECTIVE_FUSED_HEAD_BYTES = 128 * 1024 * 1024
# Small multiplier on probed saved-tensor bytes to cover autograd graph metadata and allocator rounding.
_PROBED_BYTES_MARGIN = 1.05
# Conservative multiplier when falling back to pure analytical layer estimates without a live CUDA probe.
_ANALYTICAL_FALLBACK_MARGIN = 1.10
_DROPOUT_CONFIG_FIELDS = ("attention_dropout", "hidden_dropout", "dropout")


def has_active_dropout(model: nn.Module) -> bool:
    """Whether any config field or live module enables non-zero dropout (recompute RNG replay check)."""
    cfg = text_config(base_transformers_model(model).config)
    return bool(
        any(get_config_field(cfg, name, 0) for name in _DROPOUT_CONFIG_FIELDS)
        or any(isinstance(module, nn.Dropout) and module.p > 0 for module in model.modules())
    )


def _loop_multiplier(model: nn.Module) -> int:
    """Activation multiplier for looped-layer models (such as Inkling-2-Mini) that replay decoder layers per step."""
    raw_cfg = getattr(base_transformers_model(model), "config", None)
    if raw_cfg is None:
        return 1
    cfg = text_config(raw_cfg)
    for field in ("num_loops", "loop_count", "num_recurrent_steps"):
        val = int(get_config_field(cfg, field, 0) or 0)
        if val > 1:
            return val
    return 1


def resolve_worst_case_shape(
    model: nn.Module,
    args: Any,
    actual_rows: int,
    actual_seq: int,
) -> tuple[int, int]:
    """Return ``(worst_rows, worst_seq)`` combining configured upper bounds and the live micro-batch shape."""
    cfg_rows = int(getattr(args, "per_device_train_batch_size", 0) or 0)
    worst_rows = max(actual_rows, cfg_rows)

    max_prompt = int(getattr(args, "max_prompt_length", None) or 0)
    max_comp = int(getattr(args, "max_completion_length", None) or 0)
    if max_prompt > 0 and max_comp > 0:
        cfg_seq = max_prompt + max_comp
    else:
        cfg_seq = int(
            getattr(args, "max_length", None)
            or getattr(args, "max_seq_length", None)
            or max(max_prompt, max_comp, 0)
            or 0
        )

    cfg = text_config(base_transformers_model(model).config)
    max_pos = int(get_config_field(cfg, "max_position_embeddings", 0) or 0)
    if max_pos > 0 and cfg_seq > max_pos:
        cfg_seq = max_pos

    worst_seq = max(actual_seq, cfg_seq) if cfg_seq > 0 else actual_seq
    return worst_rows, worst_seq


def select_uncheckpointed_suffix(
    *,
    layer_bytes: Sequence[int],
    live_used_bytes: int,
    pending_opt_bytes: int,
    pending_grad_bytes: int,
    unsharded_bytes: int,
    layer_input_bytes: int,
    head_bytes: int,
    total_bytes: int,
    threshold: float = SELECTIVE_UNCHECKPOINT_THRESHOLD,
    transient_peak_bytes: int = 0,
) -> tuple[int, int]:
    """Choose the minimum checkpointed prefix ``c`` in ``0..len(layer_bytes)`` whose worst-case peak fits under
    ``threshold * total_bytes``.

    Checkpointing prefix ``0..c-1`` and leaving suffix ``c..L-1`` uncheckpointed lets backward free all saved suffix
    activations before reaching the first checkpointed layer ``c-1``, preventing recompute peaks from stacking on top
    of saved suffix activations."""
    num_layers = len(layer_bytes)
    budget = int(total_bytes * threshold)
    base_bytes = live_used_bytes + pending_opt_bytes + pending_grad_bytes
    predicted = base_bytes
    for checkpointed in range(num_layers + 1):
        kept_bytes = sum(layer_bytes[checkpointed:])
        boundary_bytes = checkpointed * layer_input_bytes
        recompute_peak = max(layer_bytes[:checkpointed], default=0)
        forward_phase = unsharded_bytes + head_bytes + kept_bytes + boundary_bytes + transient_peak_bytes
        recompute_phase = unsharded_bytes + boundary_bytes + recompute_peak
        predicted = base_bytes + max(forward_phase, recompute_phase)
        if predicted <= budget:
            return checkpointed, predicted
    return num_layers, predicted


def _layer_signature(model: nn.Module, layers: Sequence[nn.Module]) -> list[tuple[type, str]]:
    """Group layers by module class and declared attention/layer type so hybrid models probe each distinct kind."""
    cfg = text_config(base_transformers_model(model).config)
    layer_types = get_config_field(cfg, "layer_types", None)
    sigs: list[tuple[type, str]] = []
    for idx, layer in enumerate(layers):
        ltype = str(layer_types[idx]) if layer_types and idx < len(layer_types) else ""
        sigs.append((type(layer), ltype))
    return sigs


def _pick_autocast_dtype(module: nn.Module) -> torch.dtype | None:
    """Return bf16/fp16 when the module carries low-precision weights so PEFT fp32 adapters probe without mismatch."""
    for param in module.parameters():
        if param.dtype == torch.bfloat16:
            return torch.bfloat16
        if param.dtype == torch.float16:
            return torch.float16
    return None


def _probe_worst_case_layer_bytes(
    model: nn.Module,
    layers: Sequence[nn.Module],
    worst_rows: int,
    worst_seq: int,
    device: torch.device,
) -> tuple[str, list[int] | None, int]:
    """Run one synthetic ``(worst_rows, worst_seq)`` backbone forward under ``saved_tensors_hooks`` and ``fork_rng``
    with at most two representative layers uncheckpointed to measure true saved activation bytes on CUDA.

    Returns ``(status, per_layer_bytes, boundary_bytes)`` where ``status`` is ``"ok"``, ``"oom"``, or ``"fallback"``."""
    backbone = backbone_with_layers(model)
    if backbone is None:
        return "fallback", None, 0

    sigs = _layer_signature(model, layers)
    rep_by_sig: dict[tuple[type, str], int] = {}
    for idx, sig in enumerate(sigs):
        if sig not in rep_by_sig and len(rep_by_sig) < 2:
            rep_by_sig[sig] = idx
    probe_indices = set(rep_by_sig.values())

    param_ptrs = {
        tensor.untyped_storage().data_ptr()
        for tensor in chain(model.parameters(), model.buffers())
        if tensor.device.type == "cuda"
    }
    saved_flags = [bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers]
    active_idx = [-1]
    layer_storages: dict[int, dict[int, int]] = {idx: {} for idx in probe_indices}
    boundary_bytes = 0
    handles: list[Any] = []
    hit_oom = False

    def _pack(tensor: torch.Tensor) -> torch.Tensor:
        idx = active_idx[0]
        if idx in layer_storages and tensor.device.type == "cuda":
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr not in param_ptrs:
                layer_storages[idx][ptr] = storage.nbytes()
        return tensor

    def _unpack(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def _make_pre(layer_idx: int):
        def _pre(_mod, args):
            nonlocal boundary_bytes
            active_idx[0] = layer_idx
            if boundary_bytes == 0 and args and torch.is_tensor(args[0]):
                boundary_bytes = args[0].untyped_storage().nbytes()

        return _pre

    def _post(_mod, _args, _out):
        active_idx[0] = -1

    try:
        for idx, layer in enumerate(layers):
            layer.gradient_checkpointing = idx not in probe_indices
        for idx in probe_indices:
            handles.append(layers[idx].register_forward_pre_hook(_make_pre(idx)))
            handles.append(layers[idx].register_forward_hook(_post))

        autocast_dtype = _pick_autocast_dtype(backbone)
        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=autocast_dtype)
            if autocast_dtype is not None
            else contextlib.nullcontext()
        )
        synth_ids = torch.ones((worst_rows, worst_seq), dtype=torch.long, device=device)
        synth_mask = torch.ones((worst_rows, worst_seq), dtype=torch.long, device=device)
        scope = RecomputeScope()
        scope.grad_enabled = False
        with (
            torch.random.fork_rng(devices=[device]),
            scope,
            torch.enable_grad(),
            autocast_ctx,
            torch.autograd.graph.saved_tensors_hooks(_pack, _unpack),
        ):
            out = backbone(input_ids=synth_ids, attention_mask=synth_mask, use_cache=False)
        del out, synth_ids, synth_mask
    except torch.OutOfMemoryError:
        hit_oom = True
    except Exception:
        logger.debug("Selective uncheckpoint synthetic probe fell back to analytical estimate.", exc_info=True)
        return "fallback", None, 0
    finally:
        for handle in handles:
            handle.remove()
        for layer, flag in zip(layers, saved_flags, strict=True):
            layer.gradient_checkpointing = flag

    if hit_oom:
        gc.collect()
        torch.cuda.empty_cache()
        return "oom", None, 0

    measured_by_sig = {sig: sum(layer_storages[idx].values()) for sig, idx in rep_by_sig.items()}
    if not any(measured_by_sig.values()):
        return "fallback", None, boundary_bytes
    fallback_val = max(measured_by_sig.values())
    per_layer = [int(measured_by_sig.get(sig, fallback_val) * _PROBED_BYTES_MARGIN) for sig in sigs]
    return "ok", per_layer, boundary_bytes


def build_selective_uncheckpoint_guard(
    model: nn.Module,
    args: Any,
    parallelism_config: Any,
    *,
    pipelined: bool,
    callbacks: Sequence[Any] = (),
    ep_gradient_checkpointing: bool = False,
) -> SelectiveUncheckpointGuard | None:
    """Build the worst-case-guarded selective uncheckpoint guard when full checkpointing is active and no explicit
    policy owner (``every_n_layers``, offload, ``gradient_checkpointing_plan``, pipeline/CP/TP, ``torch_compile``,
    or active dropout) governs the layers."""
    if (
        not (getattr(args, "gradient_checkpointing", False) or ep_gradient_checkpointing)
        or not selective_uncheckpoint_enabled()
        or {"every_n_layers", "offload"} & (getattr(args, "gradient_checkpointing_kwargs", None) or {}).keys()
        or getattr(args, "gradient_checkpointing_plan", "off") == "auto"
        or any(type(cb).__name__ == "GradientCheckpointingPlanCallback" for cb in callbacks)
        or pipelined
        or getattr(parallelism_config, "pp_size", 1) > 1
        or getattr(parallelism_config, "is_cp_mode", False)
        or getattr(parallelism_config, "is_tp_mode", False)
        or getattr(args, "torch_compile", False)
        or not plan_layers(model)
        or has_active_dropout(model)
        or (is_multi_rank_run() and not selective_uncheckpoint_multirank_enabled())
    ):
        return None
    return SelectiveUncheckpointGuard(
        args=args,
        ep_size=int(getattr(parallelism_config, "ep_size", 1) or 1),
        threshold=SELECTIVE_UNCHECKPOINT_THRESHOLD,
    )


class SelectiveUncheckpointGuard:
    """Uncheckpoints the largest safe suffix of decoder layers for worst-case ``max_seq_len x micro_batch_size`` under
    80% of device VRAM, with zero steady-state CUDA host syncs (steps >= 2) and automatic OOM fallback."""

    def __init__(
        self,
        *,
        args: Any = None,
        ep_size: int = 1,
        threshold: float = SELECTIVE_UNCHECKPOINT_THRESHOLD,
        enable_synthetic_probe: bool = True,
    ):
        self._args = args
        self._ep_size = ep_size
        self._threshold = threshold
        self._enable_synthetic_probe = enable_synthetic_probe
        self.checkpointed_count: int | None = None
        self.num_layers: int = 0
        self.probe_source: str = "unprobed"
        self.reverted_on_oom: bool = False
        self._calibrated_steady: bool = False
        self._probed_shape: tuple[int, int] = (0, 0)
        self._probed_tokens: int = 0
        self._cached_layer_bytes: list[int] | None = None
        self._cached_layer_input: int = 0
        self._cached_head_bytes: int = SELECTIVE_FUSED_HEAD_BYTES

    @property
    def uncheckpointed_count(self) -> int:
        if self.checkpointed_count is None:
            return 0
        return max(0, self.num_layers - self.checkpointed_count)

    def can_revert_on_oom(self) -> bool:
        """True when at least one layer is currently uncheckpointed and OOM fallback has not yet triggered."""
        return (
            not self.reverted_on_oom
            and self.checkpointed_count is not None
            and self.checkpointed_count < self.num_layers
        )

    def revert_to_full_checkpointing(self, model: nn.Module, *, step: int = 0) -> None:
        """Permanently restore full gradient checkpointing on every decoder layer after an OOM."""
        layers = plan_layers(model)
        for layer in layers:
            layer.gradient_checkpointing = True
        self.num_layers = len(layers)
        self.checkpointed_count = self.num_layers
        self.reverted_on_oom = True
        self._calibrated_steady = True
        if is_global_main_process():
            logger.warning(
                f"Selective uncheckpoint guard caught OutOfMemoryError at step {step}; "
                f"reverted permanently to full checkpointing ({self.num_layers}/{self.num_layers} layers)."
            )

    @staticmethod
    def _extract_batch_shape(inputs: Any) -> tuple[int, int, torch.device | None]:
        if torch.is_tensor(inputs):
            if inputs.ndim >= 2:
                return int(inputs.shape[0]), int(inputs.shape[1]), inputs.device
            return 0, 0, None
        if isinstance(inputs, dict):
            tensor = inputs.get("input_ids")
            if tensor is None:
                tensor = inputs.get("inputs_embeds")
            if torch.is_tensor(tensor) and tensor.ndim >= 2:
                return int(tensor.shape[0]), int(tensor.shape[1]), tensor.device
        return 0, 0, None

    def _compute_worst_case_layer_bytes(
        self,
        model: nn.Module,
        layers: Sequence[nn.Module],
        worst_rows: int,
        worst_seq: int,
        *,
        device: torch.device,
        live_used: int,
        pending_opt: int,
        pending_grad: int,
        unsharded: int,
        head_bytes: int,
        total_bytes: int,
        distributed: bool,
    ) -> tuple[str, list[int], int]:
        anal_layers, anal_input = estimate_layer_activation_bytes(model, worst_rows, worst_seq, ep_size=self._ep_size)
        loop_mult = _loop_multiplier(model)
        if loop_mult > 1:
            anal_layers = [val * loop_mult for val in anal_layers]
        anal_safe = [int(val * _ANALYTICAL_FALLBACK_MARGIN) for val in anal_layers]

        min_needed = (
            live_used
            + pending_opt
            + pending_grad
            + head_bytes
            + len(layers) * anal_input
            + max(anal_layers, default=0)
        )
        if distributed:
            local_skip = int(not self._enable_synthetic_probe or min_needed > int(total_bytes * 0.90))
            if rank_max([local_skip])[0]:
                return "multirank_tight", [total_bytes] * len(layers), anal_input
            status, probed_layers, probed_input = _probe_worst_case_layer_bytes(
                model, layers, worst_rows, worst_seq, device
            )
            local_fail = (
                0 if (status == "ok" and probed_layers is not None and len(probed_layers) == len(layers)) else 1
            )
            payload = [local_fail, int(probed_input), *(probed_layers if local_fail == 0 else [0] * len(layers))]
            reduced = rank_max(payload)
            any_fail, global_input, global_layers = reduced[0], reduced[1], reduced[2:]
            if any_fail:
                return "multirank_probe_failed", [total_bytes] * len(layers), max(anal_input, global_input)
            merged = [max(a, p) for a, p in zip(anal_layers, global_layers, strict=True)]
            return "multirank_synthetic_probe", merged, max(anal_input, global_input)

        if not self._enable_synthetic_probe or unsharded > 0:
            return "analytical", anal_safe, anal_input

        # Avoid running a synthetic forward when analytical memory already nears full device capacity.
        if min_needed > int(total_bytes * 0.90):
            return "analytical_tight", anal_safe, anal_input

        status, probed_layers, probed_input = _probe_worst_case_layer_bytes(
            model, layers, worst_rows, worst_seq, device
        )
        if status == "oom":
            return "probe_oom", [total_bytes] * len(layers), max(anal_input, probed_input)
        if status == "ok" and probed_layers is not None and len(probed_layers) == len(layers):
            merged = [max(a, p) for a, p in zip(anal_layers, probed_layers, strict=True)]
            return "synthetic_probe", merged, max(anal_input, probed_input)
        return "analytical_fallback", anal_safe, max(anal_input, probed_input)

    def _apply_checkpointed_count(
        self,
        layers: Sequence[nn.Module],
        checkpointed: int,
        *,
        predicted: int,
        total_bytes: int,
        worst_rows: int,
        worst_seq: int,
        force_write: bool,
    ) -> None:
        if checkpointed != self.checkpointed_count or force_write:
            for idx, layer in enumerate(layers):
                layer.gradient_checkpointing = idx < checkpointed
            self.checkpointed_count = checkpointed
            if is_global_main_process():
                logger.info(
                    f"Selective uncheckpoint guard ({self.probe_source}) set {checkpointed}/{len(layers)} layers "
                    f"checkpointed ({len(layers) - checkpointed} uncheckpointed) for worst-case "
                    f"{worst_rows}x{worst_seq} (predicted {predicted / 1024**3:.2f} GiB / "
                    f"{total_bytes / 1024**3:.2f} GiB, reserve {int((1.0 - self._threshold) * 100)}%)."
                )

    def before_forward(self, model: nn.Module, inputs: Any, step: int) -> int:
        """Calibrate on worst-case shape at step 0, verify post-optimizer memory once at step 1, then exit in O(1)
        with zero CUDA calls on steady-state steps >= 2. Returns the number of checkpointed layers."""
        if self.reverted_on_oom:
            return self.checkpointed_count if self.checkpointed_count is not None else self.num_layers

        rows, seq, device = self._extract_batch_shape(inputs)
        tokens = rows * seq
        if tokens <= 0 or device is None or device.type != "cuda":
            return self.checkpointed_count if self.checkpointed_count is not None else self.num_layers

        # Steady-state fast path: zero CUDA calls, zero collectives, zero host syncs.
        if self._calibrated_steady and step >= 2 and tokens <= self._probed_tokens:
            return self.checkpointed_count if self.checkpointed_count is not None else self.num_layers

        layers = plan_layers(model)
        if not layers:
            return 0
        self.num_layers = len(layers)
        if self.checkpointed_count is None:
            self.checkpointed_count = self.num_layers

        distributed = is_multi_rank_run()
        if distributed and not selective_uncheckpoint_multirank_enabled():
            self.probe_source = "multirank_disabled"
            self._calibrated_steady = True
            for layer in layers:
                layer.gradient_checkpointing = True
            self.checkpointed_count = self.num_layers
            return self.num_layers

        if self._calibrated_steady and step >= 2 and distributed:
            return self.checkpointed_count

        worst_rows, worst_seq = resolve_worst_case_shape(model, self._args, rows, seq)
        if distributed:
            worst_rows, worst_seq = rank_max([worst_rows, worst_seq])
        worst_tokens = worst_rows * worst_seq

        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        live_used = max(0, total_bytes - free_bytes - cached_free)
        pending_opt = estimate_pending_optimizer_bytes(model) if step == 0 else 0
        pending_grad = estimate_pending_gradient_bytes(model)
        unsharded = estimate_unsharded_bytes(model)
        head_bytes = self._cached_head_bytes

        if self._cached_layer_bytes is None or worst_tokens > self._probed_tokens:
            source, layer_bytes, layer_input = self._compute_worst_case_layer_bytes(
                model,
                layers,
                worst_rows,
                worst_seq,
                device=device,
                live_used=live_used,
                pending_opt=pending_opt,
                pending_grad=pending_grad,
                unsharded=unsharded,
                head_bytes=head_bytes,
                total_bytes=total_bytes,
                distributed=distributed,
            )
            self.probe_source = source
            self._cached_layer_bytes = layer_bytes
            self._cached_layer_input = layer_input
            self._probed_shape = (worst_rows, worst_seq)
            self._probed_tokens = max(self._probed_tokens, worst_tokens)

        checkpointed, predicted = select_uncheckpointed_suffix(
            layer_bytes=self._cached_layer_bytes,
            live_used_bytes=live_used,
            pending_opt_bytes=pending_opt,
            pending_grad_bytes=pending_grad,
            unsharded_bytes=unsharded,
            layer_input_bytes=self._cached_layer_input,
            head_bytes=head_bytes,
            total_bytes=total_bytes,
            threshold=self._threshold,
        )
        # After step 0, only tighten monotonically if a later surprise batch or post-optimizer step needs more GC.
        if step >= 1 and self.checkpointed_count is not None:
            checkpointed = max(checkpointed, self.checkpointed_count)

        if distributed:
            checkpointed = int(rank_max([checkpointed])[0])

        if step >= 1:
            self._calibrated_steady = True

        self._apply_checkpointed_count(
            layers,
            checkpointed,
            predicted=predicted,
            total_bytes=total_bytes,
            worst_rows=self._probed_shape[0],
            worst_seq=self._probed_shape[1],
            force_write=(step == 0),
        )
        return checkpointed
