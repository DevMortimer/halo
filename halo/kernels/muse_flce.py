"""Chunked fused linear cross-entropy for Meta Muse Glimmer and Muse Spark (output_multiplier + softcap)."""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn as nn
import triton
import triton.language as tl
from transformers.utils import ModelOutput

from halo.env import muse_flce_enabled
from halo.kernels.active_token_flce import resolve_active_token_slice, zero_loss_with_grad
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_MUSE_FLCE_ENABLED = muse_flce_enabled()
# 256 MiB caps [chunk, V=202048] bf16 logits at 640 rows aligned to 128-row cuBLAS tiles.
_FLCE_TARGET_LOGIT_BYTES = 256 * 1024 * 1024
_MUSE_SFT_PATCHED_ATTR = "_halo_muse_sft_flce"


@dataclass
class _MuseCausalLMOutputWithPast(ModelOutput):
    loss: torch.FloatTensor | None = None
    aux_loss: torch.FloatTensor | None = None
    token_accuracy: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    cache: object = None
    past_key_values: object = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
    router_logits: tuple[torch.FloatTensor, ...] | None = None
    image_outputs: object = None
    video_outputs: object = None


@triton.jit
def _scale_fp32_kernel(x_ptr, s_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    s = tl.load(s_ptr).to(tl.float32)
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, x * s, mask=mask)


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


@triton.jit
def _muse_scaled_softcap_ce_kernel(
    x_ptr,
    x_stride,
    y_ptr,
    y_stride,
    loss_ptr,
    acc_ptr,
    pred_ptr,
    n_cols,
    ignore_index,
    logit_scale,
    softcap,
    inv_softcap,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAPPING: tl.constexpr,
    HAS_GRADIENTS: tl.constexpr,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
    RETURN_PREDICTED_TOKENS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(y_ptr + row * y_stride).to(tl.int64)
    row_base = x_ptr + row * x_stride

    if y == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        if RETURN_TOKEN_ACCURACY:
            tl.store(acc_ptr + row, 0.0)
        if RETURN_PREDICTED_TOKENS:
            tl.store(pred_ptr + row, -1)
        if HAS_GRADIENTS:
            zero = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
            for off in range(0, n_cols, BLOCK_SIZE):
                cols = off + tl.arange(0, BLOCK_SIZE)
                tl.store(row_base + cols, zero, mask=cols < n_cols)
        return

    m = -float("inf")
    d = 0.0
    target_logit = 0.0
    best_val = -float("inf")
    best_idx = tl.zeros((), dtype=tl.int64)

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        raw = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
        z = raw * logit_scale if HAS_LOGIT_SCALE else raw
        if HAS_SOFTCAPPING:
            t = 2.0 * tl.sigmoid(2.0 * (z * inv_softcap)) - 1.0
            s = softcap * t
        else:
            s = z

        s_masked = tl.where(mask, s, -float("inf"))
        block_max = tl.max(s_masked, axis=0)
        new_m = tl.maximum(m, block_max)
        d = d * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(s - new_m), 0.0), axis=0)
        m = new_m

        if y >= off and y < off + BLOCK_SIZE:
            target_logit = tl.sum(tl.where(cols == y, s, 0.0), axis=0)

        if RETURN_TOKEN_ACCURACY or RETURN_PREDICTED_TOKENS:  # noqa: SIM102
            if block_max > best_val:
                best_val = block_max
                best_idx = off + tl.argmax(s_masked, axis=0).to(tl.int64)

    lse = m + tl.log(d)
    tl.store(loss_ptr + row, lse - target_logit)
    if RETURN_TOKEN_ACCURACY:
        tl.store(acc_ptr + row, tl.where(best_idx == y, 1.0, 0.0))
    if RETURN_PREDICTED_TOKENS:
        tl.store(pred_ptr + row, best_idx)

    if HAS_GRADIENTS:
        for off in range(0, n_cols, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            raw = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            z = raw * logit_scale if HAS_LOGIT_SCALE else raw
            if HAS_SOFTCAPPING:
                t = 2.0 * tl.sigmoid(2.0 * (z * inv_softcap)) - 1.0
                s = softcap * t
                dsoft = 1.0 - t * t
            else:
                s = z
                dsoft = 1.0
            p = tl.exp(s - lse)
            ds = tl.where(cols == y, p - 1.0, p)
            dx = ds * dsoft * logit_scale if HAS_LOGIT_SCALE else ds * dsoft
            tl.store(row_base + cols, dx, mask=mask)


def _scale_tensor_fp32(
    x: torch.Tensor, scale: torch.Tensor, *, out_dtype: torch.dtype | None = None, inplace: bool = False
) -> torch.Tensor:
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if not x.is_cuda or x.numel() == 0:
        out = (x.float() * scale.float()).to(target_dtype)
        return x.copy_(out) if (inplace and target_dtype == x.dtype) else out
    xc = x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    out = xc if (inplace and target_dtype == xc.dtype) else torch.empty(xc.shape, dtype=target_dtype, device=xc.device)
    n = xc.numel()
    _scale_fp32_kernel[((n + 1023) // 1024,)](xc, sc, out, n, BLOCK=1024)
    return out


def _scale_inplace_if_not_one(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.numel() == 0:
        return (x.float() * scale.float()).to(x.dtype)
    xc = x if x.is_contiguous() else x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    n = xc.numel()
    _scale_inplace_if_not_one_kernel[((n + 1023) // 1024,)](xc, sc, n, BLOCK=1024)
    return xc


def is_plain_linear_head(head: nn.Module | None) -> bool:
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


_FLCE_MAX_LOGIT_BYTES_SMALL = 2 * 1024 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_LARGE = 4 * 1024 * 1024 * 1024
_LARGE_GPU_VRAM_BYTES = 24 * 1024 * 1024 * 1024


def _flce_logit_budget_bytes(device: torch.device | None = None) -> int:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return _FLCE_TARGET_LOGIT_BYTES
    total = int(torch.cuda.get_device_properties(device).total_memory)
    avail = max(0, total - int(torch.cuda.memory_allocated(device)))
    if total >= _LARGE_GPU_VRAM_BYTES:
        reserve = max(2 * 1024**3, total // 8)
        cap = _FLCE_MAX_LOGIT_BYTES_LARGE
    else:
        reserve = max(1 * 1024**3, total // 4)
        cap = _FLCE_MAX_LOGIT_BYTES_SMALL
    return max(_FLCE_TARGET_LOGIT_BYTES, min(cap, (avail - reserve) // 2))


def _flce_chunk_size(num_tokens: int, vocab_size: int, elem_bytes: int, device: torch.device | None = None) -> int:
    raw = _flce_logit_budget_bytes(device) // max(1, vocab_size * max(1, elem_bytes))
    aligned = (raw // 128) * 128
    max_rows = max(1, aligned if aligned >= 128 else max(64, (raw // 64) * 64))
    if num_tokens <= max_rows:
        return max(1, num_tokens)
    num_chunks = (num_tokens + max_rows - 1) // max_rows
    balanced = ((num_tokens + num_chunks - 1) // num_chunks + 127) // 128 * 128
    return min(num_tokens, max(1, min(max_rows, balanced)))


def _to_cuda_denom(ref: torch.Tensor, num_items_in_batch) -> torch.Tensor | None:
    if num_items_in_batch is None:
        return None
    if isinstance(num_items_in_batch, torch.Tensor):
        return num_items_in_batch.detach().to(device=ref.device, dtype=torch.float32)
    return ref.new_full((), float(num_items_in_batch), dtype=torch.float32)


class _MuseChunkedFLCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: torch.Tensor | None,
        denom_tensor: torch.Tensor | None,
        ignore_index: int,
        logit_scale: float | None,
        softcap: float | None,
        return_acc: bool,
        return_pred: bool,
        is_sum_reduction: bool,
    ):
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

        need_valid = (not is_sum_reduction and denom_tensor is None) or return_acc
        valid_count = (target != ignore_index).sum(dtype=torch.float32) if need_valid else None
        if is_sum_reduction:
            inv_scale = hidden.new_ones((), dtype=torch.float32)
        elif denom_tensor is None:
            inv_scale = torch.where(valid_count > 0, valid_count.reciprocal(), valid_count.new_zeros(()))
        else:
            inv_scale = torch.where(denom_tensor > 0, denom_tensor.reciprocal(), denom_tensor.new_zeros(()))

        chunk_size = _flce_chunk_size(num_tokens, vocab_size, compute_dtype.itemsize, device=device)
        num_chunks = (num_tokens + chunk_size - 1) // chunk_size

        grad_input = torch.empty((num_tokens, hidden_size), dtype=compute_dtype, device=device) if need_dx else None
        # bf16 and fp32 share the fp32 exponent range, so pre-scaling [N, H] avoids rescanning [V, H] in backward.
        prescale_h_for_dw = need_dw and not is_sum_reduction and compute_dtype != torch.float16
        h_for_dw = _scale_tensor_fp32(h_work, inv_scale, out_dtype=compute_dtype) if prescale_h_for_dw else h_work

        # BF16 keeps FP32 exponent range and Tensor Core addmm accumulates each chunk in FP32, avoiding a 2+ GiB
        # FP32 grad_weight allocation and halved HBM bandwidth on multi-chunk runs.
        use_fp32_accum = need_dw and (
            weight.dtype == torch.float32 or (weight.dtype == torch.float16 and num_chunks > 1)
        )
        use_fp32_addmm = (
            use_fp32_accum
            and compute_dtype in (torch.bfloat16, torch.float16)
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
        dw_dtype = torch.float32 if use_fp32_accum else weight.dtype
        grad_weight = torch.empty((vocab_size, hidden_size), dtype=dw_dtype, device=device) if need_dw else None
        grad_bias = torch.zeros((vocab_size,), dtype=torch.float32, device=device) if need_db else None

        loss_1d = torch.empty(num_tokens, dtype=torch.float32, device=device)
        acc_1d = torch.empty(num_tokens, dtype=torch.float32, device=device) if return_acc else None
        pred_1d = torch.empty(num_tokens, dtype=torch.long, device=device) if return_pred else None
        logits_buf = torch.empty((chunk_size, vocab_size), dtype=compute_dtype, device=device)

        block_size = min(4096, 1 << (max(1, vocab_size) - 1).bit_length())
        num_warps = 4 if block_size <= 1024 else 8
        has_logit_scale = logit_scale is not None and float(logit_scale) != 1.0
        scale_val = float(logit_scale) if has_logit_scale else 1.0
        has_softcap = softcap is not None
        softcap_val = float(softcap) if has_softcap else 1.0
        inv_softcap_val = 1.0 / softcap_val if has_softcap else 1.0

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

            _muse_scaled_softcap_ce_kernel[(rows,)](
                lc,
                lc.stride(0),
                tc,
                tc.stride(0),
                loss_1d[start:end],
                acc_1d[start:end] if acc_1d is not None else loss_1d,
                pred_1d[start:end] if pred_1d is not None else tc,
                vocab_size,
                ignore_index,
                scale_val,
                softcap_val,
                inv_softcap_val,
                HAS_LOGIT_SCALE=has_logit_scale,
                HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=need_grad,
                RETURN_TOKEN_ACCURACY=return_acc,
                RETURN_PREDICTED_TOKENS=return_pred,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )

            if grad_input is not None:
                torch.mm(lc, w_work, out=grad_input[start:end])
            if grad_weight is not None:
                hc_dw = h_for_dw[start:end]
                if grad_weight.dtype == compute_dtype:
                    if ci == 0:
                        torch.mm(lc.t(), hc_dw, out=grad_weight)
                    else:
                        torch.addmm(grad_weight, lc.t(), hc_dw, out=grad_weight)
                elif use_fp32_addmm:
                    torch.addmm(
                        grad_weight,
                        lc.t(),
                        hc_dw,
                        beta=0.0 if ci == 0 else 1.0,
                        out_dtype=torch.float32,
                        out=grad_weight,
                    )
                else:
                    chunk_dw = torch.mm(lc.t(), hc_dw).to(grad_weight.dtype)
                    if ci == 0:
                        grad_weight.copy_(chunk_dw)
                    else:
                        grad_weight.add_(chunk_dw)
                    del chunk_dw
            if grad_bias is not None:
                grad_bias.add_(lc.sum(dim=0, dtype=torch.float32))
            del lc

        del logits_buf
        if prescale_h_for_dw:
            del h_for_dw
        if grad_input is not None and grad_input.dtype != hidden.dtype:
            grad_input = grad_input.to(hidden.dtype)
        dw_prescaled = prescale_h_for_dw or is_sum_reduction
        if grad_weight is not None and grad_weight.dtype != weight.dtype:
            if dw_prescaled:
                grad_weight = grad_weight.to(weight.dtype)
            else:
                grad_weight = _scale_tensor_fp32(grad_weight, inv_scale, out_dtype=weight.dtype)
                dw_prescaled = True
        if grad_bias is not None and grad_bias.dtype != bias.dtype:
            grad_bias = grad_bias.to(bias.dtype)

        loss = loss_1d.sum() if is_sum_reduction else loss_1d.sum() * inv_scale
        acc = (
            torch.where(valid_count > 0, acc_1d.sum() / valid_count.clamp_min(1.0), acc_1d.new_zeros(()))
            if acc_1d is not None
            else None
        )
        if acc is not None:
            ctx.mark_non_differentiable(acc)
        if pred_1d is not None:
            ctx.mark_non_differentiable(pred_1d)
        ctx.dw_prescaled = dw_prescaled
        ctx.save_for_backward(grad_input, grad_weight, grad_bias, inv_scale)
        return loss, acc, pred_1d

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc, _grad_pred):
        grad_input, grad_weight, grad_bias, inv_scale = ctx.saved_tensors
        gl_f32 = grad_loss.to(torch.float32)
        scale = gl_f32 * inv_scale
        dw_scale = gl_f32 if ctx.dw_prescaled else scale
        return (
            None if grad_input is None else _scale_tensor_fp32(grad_input, scale, inplace=True),
            None if grad_weight is None else _scale_inplace_if_not_one(grad_weight, dw_scale),
            None,
            None if grad_bias is None else _scale_tensor_fp32(grad_bias, scale, inplace=True),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def muse_causal_lm_loss(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    num_items_in_batch=None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if shift_labels is None:
        if labels is None:
            raise ValueError("labels or shift_labels is required for Muse fused causal LM loss")
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[..., 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.numel() == 0:
        return (hidden_states.sum() * 0.0).float(), None

    active_idx, _active_count, is_empty = resolve_active_token_slice(
        shift_targets.numel(), shift_targets, ignore_index, device=shift_hidden.device
    )
    if is_empty:
        loss = zero_loss_with_grad(hidden_states, weight, bias)
        acc = hidden_states.new_zeros((), dtype=torch.float32) if return_token_accuracy else None
        return loss, acc
    if active_idx is not None:
        act_hidden = shift_hidden.index_select(0, active_idx)
        act_targets = shift_targets.index_select(0, active_idx)
    else:
        act_hidden = shift_hidden.contiguous()
        act_targets = shift_targets.contiguous()
    denom_tensor = _to_cuda_denom(act_hidden, num_items_in_batch)
    loss, acc, _ = _MuseChunkedFLCE.apply(
        act_hidden,
        weight,
        act_targets,
        bias,
        denom_tensor,
        ignore_index,
        logit_scale,
        softcap,
        return_token_accuracy,
        False,
        False,
    )
    return loss, acc


def muse_head_ce_sum(
    head: nn.Linear,
    transform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    orig_n = targets.numel()
    active_idx, _active_count, is_empty = resolve_active_token_slice(
        orig_n, targets, LABEL_IGNORE_INDEX, device=fused_hidden.device
    )
    if is_empty:
        loss = zero_loss_with_grad(fused_hidden, weight, bias)
        return loss, torch.full((orig_n,), -1, dtype=torch.long, device=fused_hidden.device)
    if active_idx is not None:
        act_hidden = fused_hidden.index_select(0, active_idx)
        act_targets = targets.index_select(0, active_idx)
    else:
        act_hidden = fused_hidden.contiguous()
        act_targets = targets.contiguous()
    loss, _, pred = _MuseChunkedFLCE.apply(
        act_hidden,
        weight,
        act_targets,
        bias,
        None,
        LABEL_IGNORE_INDEX,
        transform.logit_scale,
        transform.softcap,
        False,
        True,
        True,
    )
    if active_idx is not None and pred is not None:
        full_pred = torch.full((orig_n,), -1, dtype=pred.dtype, device=pred.device)
        full_pred.index_copy_(0, active_idx, pred)
        pred = full_pred
    return loss, pred


def _config_router_logits(config: object) -> bool:
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "output_router_logits"):
        return bool(text_cfg.output_router_logits)
    return bool(getattr(config, "output_router_logits", False))


def install_muse_sft_flce(model: nn.Module, *, base: nn.Module | None = None, transform: object | None = None) -> bool:
    """Bind chunked MuseHeadTransform FLCE onto a Muse Glimmer or Muse Spark SFT model instance."""
    if not _MUSE_FLCE_ENABLED or transform is None:
        return False
    base = model if base is None else base
    if getattr(base, _MUSE_SFT_PATCHED_ATTR, False):
        return False
    if not (hasattr(base, "model") and hasattr(base, "lm_head")):
        return False
    if not is_plain_linear_head(base.lm_head):
        return False
    try:
        if "skip_logits" in inspect.signature(base.forward).parameters:
            return False
    except (TypeError, ValueError):
        return False
    original_forward = base.forward

    @functools.wraps(original_forward)
    def muse_sft_flce_forward(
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
        router_on = bool(kwargs.get("output_router_logits") or _config_router_logits(self.config))
        head = self.lm_head
        if not (
            use_fused
            and has_labels
            and not use_token_scaling
            and not router_on
            and kwargs.get("return_dict", True) is not False
            and is_plain_linear_head(head)
            and head.weight.is_cuda
        ):
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            return original_forward(*args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        backbone_kwargs = {k: v for k, v in kwargs.items() if k != "return_dict"}
        outputs = self.model(*args, return_dict=True, **backbone_kwargs)
        hidden_states = outputs.last_hidden_state
        if isinstance(logits_to_keep, int):
            if logits_to_keep > 0:
                hidden_states = hidden_states[:, -logits_to_keep:, :]
        else:
            hidden_states = hidden_states[:, logits_to_keep, :]

        fused_hidden = transform.scale_hidden(hidden_states)
        weight, bias = transform.kept_rows(head.weight, head.bias)
        loss, token_accuracy = muse_causal_lm_loss(
            weight,
            bias,
            fused_hidden,
            labels,
            shift_labels,
            logit_scale=transform.logit_scale,
            softcap=transform.softcap,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
        )
        cache_val = getattr(outputs, "cache", getattr(outputs, "past_key_values", None))
        return _MuseCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=None,
            cache=cache_val,
            past_key_values=cache_val,
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            router_logits=getattr(outputs, "router_logits", None),
            image_outputs=getattr(outputs, "image_outputs", None),
            video_outputs=getattr(outputs, "video_outputs", None),
        )

    setattr(muse_sft_flce_forward, _MUSE_SFT_PATCHED_ATTR, True)
    module = base
    module.forward = MethodType(muse_sft_flce_forward, module)
    setattr(module, _MUSE_SFT_PATCHED_ATTR, True)
    return True
