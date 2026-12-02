"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import importlib
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias - the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


# Target transient [chunk, V] logit buffer budget on CUDA: keeps cuBLAS GEMMs Tensor-Core-bound
# (chunk_size=1024 at V=131k, 512 at V=262k in bf16) while capping peak logits at <= 256 MiB.
_FLCE_TARGET_LOGIT_BYTES = 256 * 1024 * 1024


@functools.lru_cache(maxsize=1)
def _get_scale_fp32_kernel():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def _scale_fp32_kernel(x_ptr, s_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        s = tl.load(s_ptr).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, x * s, mask=mask)

    return _scale_fp32_kernel


def _scale_tensor_fp32(x: torch.Tensor, scale: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if not x.is_cuda or x.numel() == 0:
        return (x.float() * scale.float()).to(target_dtype)
    xc = x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    out = torch.empty(xc.shape, dtype=target_dtype, device=xc.device)
    n = xc.numel()
    block = 1024
    grid = ((n + block - 1) // block,)
    _get_scale_fp32_kernel()[grid](xc, sc, out, n, BLOCK=block)
    return out


def _is_plain_linear_head(head: nn.Module | None) -> bool:
    if not isinstance(head, nn.Linear):
        return False
    if getattr(head, "active_adapters", None) is not None or hasattr(head, "base_layer"):
        return False
    if getattr(head.weight, "_local_tensor", None) is not None:
        return False
    head_cls = type(head)
    if head_cls.forward is nn.Linear.forward:
        return True
    # FSDP2 fully_shard swaps __class__ in place to a dynamic (FSDPModule, orig_cls) subclass.
    is_fsdp = any(
        base.__name__ == "FSDPModule" or getattr(base, "__module__", "").startswith("torch.distributed.fsdp")
        for base in head_cls.__mro__
    )
    if not is_fsdp:
        return False
    for base in head_cls.__mro__[1:]:
        if base.__name__ == "FSDPModule" or getattr(base, "__module__", "").startswith("torch.distributed.fsdp"):
            continue
        return base.forward is nn.Linear.forward
    return False


class _ChunkedSoftcappedLinearCrossEntropy(torch.autograd.Function):
    """Chunked cuBLAS GEMM + Liger Triton softcapped cross-entropy avoiding full ``[N, V]`` logits."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: torch.Tensor | None,
        denom_tensor: torch.Tensor | None,
        ignore_index: int,
        softcap: float | None,
        return_token_accuracy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        liger_cross_entropy_kernel = importlib.import_module(
            "liger_kernel.ops.cross_entropy"
        ).liger_cross_entropy_kernel

        num_tokens, hidden_size = hidden.shape
        vocab_size = weight.shape[0]
        device = hidden.device
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[3]
        need_grad = need_dx or need_dw or need_db

        compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden.dtype
        h_work = hidden if hidden.dtype == compute_dtype else hidden.to(compute_dtype)
        w_work = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        b_work = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype))

        need_valid_count = denom_tensor is None or return_token_accuracy
        valid_count = (target != ignore_index).sum(dtype=torch.float32) if need_valid_count else None
        if denom_tensor is None:
            inv_scale = torch.where(valid_count > 0, valid_count.reciprocal(), valid_count.new_zeros(()))
        else:
            inv_scale = denom_tensor.reciprocal()

        elem_bytes = max(compute_dtype.itemsize, 1)
        max_rows = max(64, ((_FLCE_TARGET_LOGIT_BYTES // (vocab_size * elem_bytes)) // 64) * 64)
        chunk_size = min(num_tokens, max_rows)
        num_chunks = (num_tokens + chunk_size - 1) // chunk_size

        grad_input = torch.empty((num_tokens, hidden_size), dtype=compute_dtype, device=device) if need_dx else None
        use_fp32_accum = need_dw and (weight.dtype == torch.float32 or num_chunks > 1)
        use_fp32_addmm = (
            use_fp32_accum
            and compute_dtype in (torch.bfloat16, torch.float16)
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
        dw_dtype = torch.float32 if use_fp32_accum else weight.dtype
        grad_weight = torch.empty((vocab_size, hidden_size), dtype=dw_dtype, device=device) if need_dw else None
        grad_bias = torch.zeros((vocab_size,), dtype=torch.float32, device=device) if need_db else None

        loss_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        acc_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device) if return_token_accuracy else None
        logits_buf = torch.empty((chunk_size, vocab_size), dtype=compute_dtype, device=device)

        block_size = min(16384, 1 << (max(1, vocab_size) - 1).bit_length())
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        has_softcap = softcap is not None
        softcap_val = float(softcap) if has_softcap else 0.0

        for ci in range(num_chunks):
            start = ci * chunk_size
            end = min(start + chunk_size, num_tokens)
            rows = end - start
            hc = h_work[start:end]
            tc = target[start:end]
            lc = logits_buf[:rows]
            torch.mm(hc, w_work.t(), out=lc)
            if b_work is not None:
                lc.add_(b_work)

            liger_cross_entropy_kernel[(rows,)](
                X_ptr=lc,
                X_stride=lc.stride(-2),
                Y_ptr=tc,
                Y_stride=tc.stride(-1),
                weight_ptr=None,
                loss_ptr=loss_1d[start:end],
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=acc_1d[start:end] if acc_1d is not None else None,
                token_accuracy_stride=1 if acc_1d is not None else 0,
                predicted_tokens_ptr=None,
                predicted_tokens_stride=0,
                n_cols=vocab_size,
                n_non_ignore=1.0,
                sum_non_ignore_weight=1.0,
                weight_sum=0.0,
                ignore_index=ignore_index,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=softcap_val,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=return_token_accuracy,
                RETURN_PREDICTED_TOKENS=False,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=need_grad,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )

            if grad_input is not None:
                torch.mm(lc, w_work, out=grad_input[start:end])
            if grad_weight is not None:
                if grad_weight.dtype == compute_dtype:
                    if ci == 0:
                        torch.mm(lc.t(), hc, out=grad_weight)
                    else:
                        torch.addmm(grad_weight, lc.t(), hc, out=grad_weight)
                elif use_fp32_addmm:
                    torch.addmm(
                        grad_weight,
                        lc.t(),
                        hc,
                        beta=0.0 if ci == 0 else 1.0,
                        out_dtype=torch.float32,
                        out=grad_weight,
                    )
                else:
                    chunk_dw = torch.mm(lc.t(), hc).to(grad_weight.dtype)
                    if ci == 0:
                        grad_weight.copy_(chunk_dw)
                    else:
                        grad_weight.add_(chunk_dw)
                    del chunk_dw
            if grad_bias is not None:
                grad_bias.add_(lc.sum(dim=0, dtype=torch.float32))
            del lc

        del logits_buf
        if grad_input is not None and grad_input.dtype != hidden.dtype:
            grad_input = grad_input.to(hidden.dtype)
        dw_prescaled = False
        if grad_weight is not None and grad_weight.dtype != weight.dtype:
            grad_weight = _scale_tensor_fp32(grad_weight, inv_scale, out_dtype=weight.dtype)
            dw_prescaled = True
        if grad_bias is not None and grad_bias.dtype != bias.dtype:
            grad_bias = grad_bias.to(bias.dtype)

        loss = loss_1d.sum() * inv_scale
        token_accuracy = (
            torch.where(valid_count > 0, acc_1d.sum() / valid_count.clamp_min(1.0), acc_1d.new_zeros(()))
            if acc_1d is not None
            else None
        )
        if token_accuracy is not None:
            ctx.mark_non_differentiable(token_accuracy)
        ctx.dw_prescaled = dw_prescaled
        ctx.save_for_backward(grad_input, grad_weight, grad_bias, inv_scale)
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_input, grad_weight, grad_bias, inv_scale = ctx.saved_tensors
        gl_f32 = grad_loss.to(torch.float32)
        scale = gl_f32 * inv_scale
        dw_scale = gl_f32 if ctx.dw_prescaled else scale
        return (
            None if grad_input is None else _scale_tensor_fp32(grad_input, scale),
            None if grad_weight is None else _scale_tensor_fp32(grad_weight, dw_scale),
            None,
            None if grad_bias is None else _scale_tensor_fp32(grad_bias, scale),
            None,
            None,
            None,
            None,
        )


def _softcapped_fused_lm_loss(
    head: nn.Linear,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    softcap: float | None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Shifted causal-LM cross-entropy with optional tanh logit softcapping, never materializing full ``[N, V]`` logits.

    Uses chunked cuBLAS GEMMs + Liger's Triton softcapped cross-entropy kernel on CUDA (keeping transient logits under
    256 MiB while keeping cuBLAS Tensor Cores saturated) and an exact chunked fp32 reference on CPU, matching
    ``ForCausalLMLoss`` shift and ``num_items_in_batch`` scaling.
    """
    if shift_labels is None:
        if labels is None:
            raise ValueError("labels or shift_labels is required for fused causal LM loss")
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[..., 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.numel() == 0:
        zero = hidden_states.sum() * 0.0
        return zero.float(), None

    token_accuracy: torch.Tensor | None = None

    if shift_hidden.is_cuda:
        if num_items_in_batch is None:
            denom_tensor = None
        elif isinstance(num_items_in_batch, torch.Tensor):
            denom_tensor = num_items_in_batch.detach().to(device=shift_hidden.device, dtype=torch.float32)
        else:
            denom_tensor = shift_hidden.new_tensor(float(num_items_in_batch), dtype=torch.float32)
        return _ChunkedSoftcappedLinearCrossEntropy.apply(
            shift_hidden.contiguous(),
            head.weight,
            shift_targets.contiguous(),
            head.bias,
            denom_tensor,
            ignore_index,
            softcap,
            return_token_accuracy,
        )

    reduction = "sum" if num_items_in_batch is not None else "mean"
    chunk_rows = logit_chunk_rows(head.out_features)
    total_loss = shift_hidden.new_zeros((), dtype=torch.float32)
    total_correct = shift_hidden.new_zeros((), dtype=torch.long)
    total_valid = shift_hidden.new_zeros((), dtype=torch.long)
    for start in range(0, shift_hidden.shape[0], chunk_rows):
        h_chunk = shift_hidden[start : start + chunk_rows]
        t_chunk = shift_targets[start : start + chunk_rows]
        logits_chunk = head(h_chunk)
        if softcap is not None:
            logits_chunk = torch.tanh(logits_chunk / softcap) * softcap
        total_loss = total_loss + _TORCH_CROSS_ENTROPY(
            logits_chunk.float(), t_chunk, ignore_index=ignore_index, reduction="sum"
        )
        valid = t_chunk != ignore_index
        total_valid = total_valid + valid.sum()
        if return_token_accuracy:
            total_correct = total_correct + ((logits_chunk.argmax(dim=-1) == t_chunk) & valid).sum()
    if reduction == "mean":
        loss = total_loss / total_valid.clamp_min(1) if total_valid > 0 else total_loss
    else:
        loss = total_loss
    if return_token_accuracy and total_valid > 0:
        token_accuracy = total_correct.float() / total_valid

    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(device=loss.device, dtype=loss.dtype)
            if isinstance(num_items_in_batch, torch.Tensor)
            else float(num_items_in_batch)
        )
        loss = loss / denom
    return loss, token_accuracy


def build_wrapper_lce_forward(original_forward: Callable, output_cls: type | None = None) -> Callable:
    """Fused softcapped linear cross-entropy wrapper for multimodal ``*ForConditionalGeneration`` heads (e.g. Gemma 4).

    Eliminates materializing the ``[B, S, V]`` logits, tanh softcap, and fp32 cast during training while delegating
    non-training, unlabelled, PEFT-adapted-head, or DFT-scaled calls straight to ``original_forward``.
    """

    def wrapper_lce_forward(
        self,
        *args,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.pop("shift_labels", None)
        return_token_accuracy = bool(kwargs.pop("return_token_accuracy", False))
        use_token_scaling = bool(kwargs.pop("use_token_scaling", False))
        has_labels = labels is not None or shift_labels is not None
        use_fused = (self.training and has_labels) if skip_logits is None else bool(skip_logits)

        head = getattr(self, "lm_head", None)
        plain_head = _is_plain_linear_head(head)
        if not (use_fused and has_labels and plain_head and not use_token_scaling):
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            return original_forward(
                self,
                *args,
                labels=labels,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        backbone_kwargs = {k: v for k, v in kwargs.items() if k != "return_dict"}
        outputs = self.model(
            *args,
            labels=labels,
            logits_to_keep=logits_to_keep,
            return_dict=True,
            **backbone_kwargs,
        )
        hidden_states = outputs.last_hidden_state
        ref_input = args[0] if args else backbone_kwargs.get("input_ids")
        if ref_input is None:
            ref_input = backbone_kwargs.get("inputs_embeds")
        if ref_input is not None and hidden_states.shape[1] == ref_input.shape[1]:
            if isinstance(logits_to_keep, int):
                if logits_to_keep > 0:
                    hidden_states = hidden_states[:, -logits_to_keep:, :]
            else:
                hidden_states = hidden_states[:, logits_to_keep, :]

        softcap = get_config_field(self.config, "final_logit_softcapping")
        loss, token_accuracy = _softcapped_fused_lm_loss(
            head,
            hidden_states,
            labels,
            shift_labels,
            softcap=softcap,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
        )
        cls = output_cls or LigerMoeCausalLMOutputWithPast
        out_kwargs = {
            "loss": loss,
            "logits": None,
            "cache": getattr(outputs, "cache", getattr(outputs, "past_key_values", None)),
            "past_key_values": getattr(outputs, "past_key_values", getattr(outputs, "cache", None)),
            "hidden_states": getattr(outputs, "hidden_states", None),
            "attentions": getattr(outputs, "attentions", None),
            "router_logits": getattr(outputs, "router_logits", None),
        }
        for optional_field in ("image_outputs", "video_outputs", "audio_outputs", "shared_kv_states"):
            if hasattr(outputs, optional_field):
                out_kwargs[optional_field] = getattr(outputs, optional_field)
        result = cls(**{k: v for k, v in out_kwargs.items() if k in cls.__dataclass_fields__})
        if token_accuracy is not None:
            result.token_accuracy = token_accuracy
        return result

    wrapper_lce_forward.__name__ = original_forward.__name__
    wrapper_lce_forward.__doc__ = original_forward.__doc__
    wrapper_lce_forward._halo_wrapper_lce_patched = True
    return wrapper_lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
