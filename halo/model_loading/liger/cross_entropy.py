"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from liger_kernel.ops import fused_linear_cross_entropy as liger_flce_ops
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import CrossEntropyOutput, liger_fused_linear_cross_entropy
from liger_kernel.transformers.model import loss_utils as liger_loss_utils
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.env import env_flag, zero_sync_step_enabled
from halo.kernels.active_token_flce import resolve_active_token_slice, zero_loss_with_grad
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy

# Dynamic transient [chunk, V] logit budget: 256 MiB floor preserves OOM rescue on 8 GB GPUs;
# scales up to 2 GiB on <24 GiB GPUs and 4 GiB on >=24 GiB GPUs so 1k..12k active tokens run in 1 fast chunk.
_FLCE_TARGET_LOGIT_BYTES = 256 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_SMALL = 2 * 1024 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_LARGE = 4 * 1024 * 1024 * 1024
_LARGE_GPU_VRAM_BYTES = 24 * 1024 * 1024 * 1024
# 64 rows x 151936 x 2 B = 19 MiB of transient logits; 128 rows already lifted the 8 GB RTX 3060 Ti's peak step memory.
FLCE_CHUNK_ROWS = 64
FLCE_CHUNK_ROWS_LARGE_GPU = 128
_SMALL_GPU_BYTES = 16 * 2**30
# Liger's cross-entropy block: the widest it fuses (``liger_kernel.ops.fused_linear_cross_entropy.MAX_FUSED_SIZE``).
_CE_MAX_BLOCK = 65536 // 2
_UNSCORED_FLCE_KWARGS = ("use_token_scaling", "ce_weight", "label_smoothing", "lse_square_scale", "return_z_loss")
_UNSCORED_BY_FALLBACK = (*_UNSCORED_FLCE_KWARGS, "final_logit_softcapping", "return_predicted_tokens")
_LIGER_BWD_PATCHED_ATTR = "_halo_zero_sync_flce_bwd"


@triton.jit
def _scale_inplace_if_not_one_kernel(x_ptr, s_ptr, n_elements, BLOCK: tl.constexpr):
    s = tl.load(s_ptr).to(tl.float32)
    if s == 1.0:
        return
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(x_ptr + offs, x * s, mask=mask)


def _scale_inplace_if_not_one(tensor: torch.Tensor | None, grad_output: torch.Tensor) -> None:
    if tensor is None or tensor.numel() == 0:
        return
    if tensor.is_cuda and grad_output.is_cuda and tensor.is_contiguous():
        n = tensor.numel()
        block = 1024
        _scale_inplace_if_not_one_kernel[(triton.cdiv(n, block),)](tensor, grad_output.reshape(-1), n, BLOCK=block)
    else:
        tensor.mul_(grad_output)


def install_zero_sync_liger_flce_backward() -> None:
    """Replace Liger FLCE backward's 2-sync ``torch.equal(grad_output, torch.tensor(1.0, ...))`` check on CUDA."""
    orig_bwd = getattr(liger_flce_ops, "fused_linear_cross_entropy_backward", None)
    if orig_bwd is None or getattr(orig_bwd, _LIGER_BWD_PATCHED_ATTR, False):
        return

    @functools.wraps(orig_bwd)
    def _zero_sync_flce_backward(grad_output, grad_input, grad_weight, grad_bias):
        if (
            zero_sync_step_enabled()
            and torch.is_tensor(grad_output)
            and grad_output.is_cuda
            and grad_output.numel() == 1
        ):
            _scale_inplace_if_not_one(grad_input, grad_output)
            _scale_inplace_if_not_one(grad_weight, grad_output)
            _scale_inplace_if_not_one(grad_bias, grad_output)
            return grad_input, grad_weight, grad_bias
        return orig_bwd(grad_output, grad_input, grad_weight, grad_bias)

    setattr(_zero_sync_flce_backward, _LIGER_BWD_PATCHED_ATTR, True)
    liger_flce_ops.fused_linear_cross_entropy_backward = _zero_sync_flce_backward


@functools.lru_cache(maxsize=1)
def _flce_takes_chunk_mem_const() -> bool:
    return "chunk_mem_const" in inspect.signature(liger_fused_linear_cross_entropy).parameters


@functools.lru_cache(maxsize=1)
def flce_chunk_rows_cap() -> int:
    """The most rows a lifted chunk holds: logits in HBM scale with it, so a device of at most 16 GiB stops at
    ``FLCE_CHUNK_ROWS`` and a larger one takes twice that."""
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > _SMALL_GPU_BYTES:
        return FLCE_CHUNK_ROWS_LARGE_GPU
    return FLCE_CHUNK_ROWS


def _flce_chunk_rows(tokens: int, hidden: int, vocab: int, chunk_mem_const: int) -> int:
    """Liger's own sizing: ``next_pow2(ceil(tokens / ceil(vocab / (K * hidden))))`` rows, at most ``tokens``."""
    inc_factor = -(-vocab // (chunk_mem_const * hidden))
    return min(1 << (-(-tokens // inc_factor) - 1).bit_length(), tokens)


def flce_chunk_kwargs(tokens: int, hidden: int, vocab: int) -> dict:
    """Liger's fused linear cross-entropy re-reads the head weight from HBM once per row chunk, three times each (logits,
    input grad, weight grad), and sizes the chunk so the transient logits stay near one hidden-sized slab: 16 rows for a
    2k-token micro-batch of a 151936-vocab, 1024-hidden Qwen3, where that re-read is 67% of an SFT step on an RTX 3060 Ti.
    ``chunk_mem_const`` lifts the chunk to the largest one of at most ``flce_chunk_rows_cap()`` rows, never below
    Liger's own; each row's maths is unchanged. ``HALO_EXACT_STEP=0`` restores Liger's sizing; a Liger without the knob
    takes :class:`_ChunkedFusedLinearCrossEntropy` instead."""
    if not env_flag("HALO_EXACT_STEP", True) or not _flce_takes_chunk_mem_const():
        return {}
    # Past ceil(vocab / hidden) the chunk is already every token, so the search ends there.
    last = -(-vocab // hidden)
    cap = flce_chunk_rows_cap()
    chunk_mem_const = 1
    while chunk_mem_const < last and _flce_chunk_rows(tokens, hidden, vocab, chunk_mem_const + 1) <= cap:
        chunk_mem_const += 1
    return {"chunk_mem_const": chunk_mem_const} if chunk_mem_const > 1 else {}


def _flce_logit_budget_bytes(device: torch.device | None = None) -> int:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return _FLCE_TARGET_LOGIT_BYTES
    total = int(torch.cuda.get_device_properties(device).total_memory)
    # Allocator counters only (zero CUDA host syncs).
    avail = max(0, total - int(torch.cuda.memory_allocated(device)))
    if total >= _LARGE_GPU_VRAM_BYTES:
        reserve = max(2 * 1024**3, total // 8)
        cap = _FLCE_MAX_LOGIT_BYTES_LARGE
    else:
        reserve = max(1 * 1024**3, total // 4)
        cap = _FLCE_MAX_LOGIT_BYTES_SMALL
    return max(_FLCE_TARGET_LOGIT_BYTES, min(cap, (avail - reserve) // 2))


def _flce_vram_chunk_rows(
    num_tokens: int, vocab_size: int, elem_bytes: int, device: torch.device | None = None
) -> int:
    raw = _flce_logit_budget_bytes(device) // max(1, vocab_size * max(1, elem_bytes))
    aligned = (raw // 128) * 128
    max_rows = max(1, aligned if aligned >= 128 else max(64, (raw // 64) * 64))
    if num_tokens <= max_rows:
        return max(1, num_tokens)
    num_chunks = (num_tokens + max_rows - 1) // max_rows
    balanced = ((num_tokens + num_chunks - 1) // num_chunks + 127) // 128 * 128
    return min(num_tokens, max(1, min(max_rows, balanced)))


class _ChunkedFusedLinearCrossEntropy(torch.autograd.Function):
    """Liger's fused linear cross-entropy with a chunk size of our choosing, for a Liger that does not take
    ``chunk_mem_const``. Per chunk of rows a head GEMM, Liger's cross-entropy kernel (loss in fp32, the logit gradient
    written over the logits), and the two gradient GEMMs, so no ``[N, V]`` plane exists. Sum reduction, no bias, no
    softcap; ``weight.requires_grad`` False skips the weight gradient. ``reduction`` is the kernel's, so ``mean``
    scales the loss and its gradient per row as Liger does."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_rows, accum_dtype, reduction="sum", active_count=None):
        rows, vocab = hidden.shape[0], weight.shape[0]
        if rows == 0:
            grad_hidden = torch.zeros_like(hidden)
            grad_weight = torch.zeros_like(weight) if weight.requires_grad else None
            predicted = torch.empty((0,), dtype=torch.int64, device=hidden.device)
            ctx.save_for_backward(grad_hidden, grad_weight)
            ctx.mark_non_differentiable(predicted)
            return hidden.new_zeros((), dtype=torch.float32), predicted
        num_chunks = (rows + chunk_rows - 1) // chunk_rows
        # BF16 keeps FP32 exponent range and Tensor Core addmm accumulates each chunk in FP32, avoiding a 2+ GiB
        # FP32 grad_weight allocation and halved HBM bandwidth on multi-chunk runs.
        use_fp32_accum = weight.requires_grad and (
            weight.dtype == torch.float32
            or (weight.dtype == torch.float16 and (num_chunks > 1 or accum_dtype == torch.float32))
        )
        dw_dtype = torch.float32 if use_fp32_accum else weight.dtype
        grad_hidden = torch.empty_like(hidden)
        grad_weight = torch.empty(weight.shape, dtype=dw_dtype, device=weight.device) if weight.requires_grad else None
        loss_1d = torch.zeros(rows, dtype=torch.float32, device=hidden.device)
        predicted = torch.full((rows,), -1, dtype=torch.int64, device=hidden.device)
        kept = (
            1
            if (reduction == "sum" and (zero_sync_step_enabled() or active_count is not None))
            else (
                max(int(active_count), 1) if active_count is not None else int((targets != LABEL_IGNORE_INDEX).sum())
            )
        )
        logits_buf = torch.empty((min(chunk_rows, rows), vocab), dtype=hidden.dtype, device=hidden.device)
        w_t = weight.t()
        for ci, start in enumerate(range(0, rows, chunk_rows)):
            stop = min(start + chunk_rows, rows)
            chunk = hidden[start:stop]
            logits = logits_buf[: stop - start]
            torch.mm(chunk, w_t, out=logits)
            liger_cross_entropy_kernel[(stop - start,)](
                X_ptr=logits,
                X_stride=logits.stride(-2),
                Y_ptr=targets[start:stop],
                Y_stride=1,
                weight_ptr=None,
                loss_ptr=loss_1d[start:stop],
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=None,
                token_accuracy_stride=0,
                predicted_tokens_ptr=predicted[start:stop],
                predicted_tokens_stride=1,
                n_cols=vocab,
                n_non_ignore=kept,
                sum_non_ignore_weight=kept,
                weight_sum=0.0,
                ignore_index=LABEL_IGNORE_INDEX,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction=reduction,
                softcap=None,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=True,
                BLOCK_SIZE=min(_CE_MAX_BLOCK, triton.next_power_of_2(vocab)),
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=False,
                HAS_GRADIENTS=True,
                num_warps=32,
            )
            torch.mm(logits, weight, out=grad_hidden[start:stop])
            if grad_weight is not None:
                if grad_weight.dtype == logits.dtype:
                    if ci == 0:
                        torch.mm(logits.t(), chunk, out=grad_weight)
                    else:
                        torch.addmm(grad_weight, logits.t(), chunk, out=grad_weight)
                else:
                    torch.addmm(
                        grad_weight,
                        logits.t(),
                        chunk,
                        beta=0.0 if ci == 0 else 1.0,
                        out_dtype=grad_weight.dtype,
                        out=grad_weight,
                    )
        del logits_buf
        if grad_weight is not None and grad_weight.dtype != weight.dtype:
            grad_weight = grad_weight.to(weight.dtype)
        ctx.save_for_backward(grad_hidden, grad_weight)
        ctx.mark_non_differentiable(predicted)
        return loss_1d.sum(), predicted

    @staticmethod
    def backward(ctx, grad_loss, _grad_predicted):
        # Scaled where it stands: a copy of the weight-sized gradient would lift the step's peak memory.
        grad_hidden, grad_weight = ctx.saved_tensors
        if zero_sync_step_enabled() and grad_loss.is_cuda and grad_loss.numel() == 1:
            _scale_inplace_if_not_one(grad_hidden, grad_loss)
            _scale_inplace_if_not_one(grad_weight, grad_loss)
            return grad_hidden, grad_weight, None, None, None, None, None
        grad_weight = None if grad_weight is None else grad_weight.mul_(grad_loss)
        return grad_hidden.mul_(grad_loss), grad_weight, None, None, None, None, None


def _fallback_chunk_rows(hidden: torch.Tensor, weight: torch.Tensor, bias, softcap) -> int:
    """Rows per chunk for :class:`_ChunkedFusedLinearCrossEntropy`, 0 where Liger scores the head itself: a Liger that
    takes ``chunk_mem_const``, a batch whose Liger chunk already reaches the cap, or a head the fallback cannot."""
    if (
        not env_flag("HALO_EXACT_STEP", True)
        or _flce_takes_chunk_mem_const()
        or bias is not None
        or softcap is not None
        or not hidden.is_cuda
        or hidden.dtype != weight.dtype
    ):
        return 0
    width = hidden.shape[-1]
    tokens = hidden.numel() // width
    rows = min(flce_chunk_rows_cap(), tokens)
    return rows if rows > _flce_chunk_rows(tokens, width, weight.shape[0], 1) else 0


def _chunked_fused_linear_cross_entropy(input, weight, target, bias=None, **kwargs):
    """Liger's ``liger_fused_linear_cross_entropy`` with this module's chunk sizing, for ``LigerForCausalLMLoss``: the
    scoring every upstream Liger ``lce_forward`` (dense Qwen3 and Qwen3-MoE among them) runs. A caller's own
    ``chunk_mem_const`` and a head or option the fallback cannot score stay Liger's."""
    reduction = kwargs.get("reduction", "mean")
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    want_accuracy = kwargs.get("return_token_accuracy")
    want_tokens = kwargs.get("return_predicted_tokens")
    orig_n = target.numel()
    active_idx, active_count, is_empty = (
        resolve_active_token_slice(orig_n, target, ignore_index, device=input.device)
        if reduction in ("sum", "mean") and not input.is_meta and not target.is_meta
        else (None, None, False)
    )
    if is_empty:
        loss = zero_loss_with_grad(input, weight, bias)
        if not (want_accuracy or want_tokens):
            return loss
        acc = input.new_zeros((), dtype=torch.float32) if want_accuracy else None
        pred = torch.full((orig_n,), -1, dtype=torch.long, device=input.device) if want_tokens else None
        return CrossEntropyOutput(loss=loss, z_loss=None, token_accuracy=acc, predicted_tokens=pred)
    if active_idx is not None:
        input = input.index_select(0, active_idx)
        target = target.index_select(0, active_idx)
    if "chunk_mem_const" not in kwargs:
        unscored = any(kwargs.get(name) for name in _UNSCORED_FLCE_KWARGS)
        chunk_rows = (
            0
            if unscored or reduction not in ("sum", "mean") or ignore_index != LABEL_IGNORE_INDEX
            else _fallback_chunk_rows(input, weight, bias, kwargs.get("softcap"))
        )
        if (
            chunk_rows == 0
            and env_flag("HALO_EXACT_STEP", True)
            and (zero_sync_step_enabled() or active_count is not None)
            and reduction in ("sum", "mean")
            and not unscored
            and ignore_index == LABEL_IGNORE_INDEX
            and bias is None
            and kwargs.get("softcap") is None
            and input.is_cuda
            and not input.is_meta
            and input.dtype == weight.dtype
        ):
            # Scale chunk rows with live VRAM budget (256 MiB..4 GiB) and avoid upstream Liger host syncs.
            chunk_rows = _flce_vram_chunk_rows(
                input.size(0), weight.size(0), input.element_size(), device=input.device
            )
        if chunk_rows:
            loss, predicted = _ChunkedFusedLinearCrossEntropy.apply(
                input, weight, target, chunk_rows, kwargs.get("accum_dtype"), reduction, active_count
            )
            if not (want_accuracy or want_tokens):
                return loss
            kept = target != ignore_index
            accuracy = ((predicted == target) & kept).sum() / kept.sum().clamp(min=1) if want_accuracy else None
            if want_tokens and active_idx is not None:
                full_pred = torch.full((orig_n,), -1, dtype=predicted.dtype, device=predicted.device)
                full_pred.index_copy_(0, active_idx, predicted)
                predicted = full_pred
            return CrossEntropyOutput(
                loss=loss, z_loss=None, token_accuracy=accuracy, predicted_tokens=predicted if want_tokens else None
            )
        kwargs.update(flce_chunk_kwargs(input.size(0), input.size(-1), weight.size(0)))
    install_zero_sync_liger_flce_backward()
    result = liger_fused_linear_cross_entropy(input, weight, target, bias, **kwargs)
    if active_idx is not None and want_tokens and getattr(result, "predicted_tokens", None) is not None:
        pred = result.predicted_tokens
        full_pred = torch.full((orig_n,), -1, dtype=pred.dtype, device=pred.device)
        full_pred.index_copy_(0, active_idx, pred)
        return CrossEntropyOutput(
            loss=result.loss, z_loss=result.z_loss, token_accuracy=result.token_accuracy, predicted_tokens=full_pred
        )
    return result


functools.update_wrapper(_chunked_fused_linear_cross_entropy, liger_fused_linear_cross_entropy)


def _chunked_causal_lm_loss(
    hidden: torch.Tensor, weight: torch.Tensor, labels, shift_labels, chunk_rows: int, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``LigerForCausalLMLoss`` through the chunked fallback: the shift, the sum over ``num_items_in_batch`` (a mean
    otherwise) and the token accuracy."""
    ignore_index = kwargs.get("ignore_index", LABEL_IGNORE_INDEX)
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    targets = shift_labels.reshape(-1).to(hidden.device)
    loss, predicted = _ChunkedFusedLinearCrossEntropy.apply(
        hidden.reshape(-1, hidden.shape[-1]), weight, targets, chunk_rows, kwargs.get("accum_dtype")
    )
    kept = targets != ignore_index
    num_items = kwargs.get("num_items_in_batch")
    kept_count = kept.sum().clamp(min=1)
    loss = loss / (kept_count if num_items is None else num_items)
    token_accuracy = None
    if kwargs.get("return_token_accuracy"):
        token_accuracy = ((predicted == targets) & kept).sum() / kept_count
    return loss, token_accuracy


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


# ``loss_utils`` reaches the kernel only as ``F.liger_fused_linear_cross_entropy``, so overriding its ``F`` redirects
# that call alone and leaves ``liger_kernel.transformers.functional`` as upstream's other callers see it.
_LIGER_LOSS_UTILS_F = _AttributeOverride(
    liger_loss_utils.F, liger_fused_linear_cross_entropy=_chunked_fused_linear_cross_entropy
)


def patch_upstream_fused_linear_cross_entropy() -> None:
    """Route upstream Liger's ``LigerForCausalLMLoss`` through :func:`_chunked_fused_linear_cross_entropy`. Idempotent."""
    liger_loss_utils.F = _LIGER_LOSS_UTILS_F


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
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    hidden_size = model.lm_head.weight.shape[-1]
    chunk_rows = (
        0
        if any(kwargs.get(name) for name in _UNSCORED_BY_FALLBACK)
        else _fallback_chunk_rows(fused_hidden_states, model.lm_head.weight, None, None)
    )
    if chunk_rows:
        return _chunked_causal_lm_loss(
            fused_hidden_states, model.lm_head.weight, labels, shift_labels, chunk_rows, kwargs
        )
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=hidden_size,
        **flce_chunk_kwargs(fused_hidden_states.numel() // hidden_size, hidden_size, model.lm_head.weight.shape[0]),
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
    chunk_rows = _fallback_chunk_rows(fused_hidden, weight, bias, transform.softcap)
    if (
        chunk_rows == 0
        and env_flag("HALO_EXACT_STEP", True)
        and zero_sync_step_enabled()
        and bias is None
        and transform.softcap is None
        and fused_hidden.is_cuda
        and not fused_hidden.is_meta
        and fused_hidden.dtype == weight.dtype
    ):
        chunk_rows = _flce_vram_chunk_rows(
            fused_hidden.size(0), weight.size(0), fused_hidden.element_size(), device=fused_hidden.device
        )
    if chunk_rows:
        return _ChunkedFusedLinearCrossEntropy.apply(fused_hidden, weight, targets, chunk_rows, torch.float32)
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
        **flce_chunk_kwargs(fused_hidden.size(0), fused_hidden.size(-1), weight.size(0)),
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
