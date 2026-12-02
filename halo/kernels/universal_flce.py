"""Universal byte-budget chunked linear cross-entropy for Liger FLCE and SFT CausalLM heads."""

from __future__ import annotations

import functools
import importlib
import inspect
import sys
from types import MethodType

import torch
import torch.nn as nn

from halo.env import universal_flce_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_UNIVERSAL_FLCE_ENABLED = universal_flce_enabled()
# 320 MiB keeps Qwen3 V=151936 S=1024 in 1 chunk (297 MiB) and Qwen3.5 V=248320 in 640-row chunks.
_FLCE_TARGET_LOGIT_BYTES = 320 * 1024 * 1024
_FP32_ACCUM_MIN_CHUNKS = 9
_PATCHED_ATTR = "_halo_universal_fast_flce"
_SFT_PATCHED_ATTR = "_halo_universal_sft_flce"


@functools.lru_cache(maxsize=1)
def _get_scale_kernels():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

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

    return _scale_fp32_kernel, _scale_inplace_if_not_one_kernel


def _scale_tensor_fp32(x: torch.Tensor, scale: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if not x.is_cuda or x.numel() == 0:
        return (x.float() * scale.float()).to(target_dtype)
    xc = x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    out = torch.empty(xc.shape, dtype=target_dtype, device=xc.device)
    n = xc.numel()
    kernel, _ = _get_scale_kernels()
    kernel[((n + 1023) // 1024,)](xc, sc, out, n, BLOCK=1024)
    return out


def _scale_inplace_if_not_one(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.numel() == 0:
        return (x.float() * scale.float()).to(x.dtype)
    xc = x if x.is_contiguous() else x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    n = xc.numel()
    _, kernel = _get_scale_kernels()
    kernel[((n + 1023) // 1024,)](xc, sc, n, BLOCK=1024)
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


def _flce_chunk_size(num_tokens: int, vocab_size: int, elem_bytes: int) -> int:
    raw = _FLCE_TARGET_LOGIT_BYTES // max(1, vocab_size * max(1, elem_bytes))
    aligned = (raw // 128) * 128
    max_rows = aligned if aligned >= 128 else max(64, (raw // 64) * 64)
    return min(num_tokens, max(1, max_rows))


class _UniversalChunkedFLCE(torch.autograd.Function):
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
        return_acc: bool,
        return_pred: bool,
        is_sum_reduction: bool,
    ):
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

        need_valid = (not is_sum_reduction and denom_tensor is None) or return_acc
        valid_count = (target != ignore_index).sum(dtype=torch.float32) if need_valid else None
        if is_sum_reduction:
            inv_scale = hidden.new_ones((), dtype=torch.float32)
        elif denom_tensor is None:
            inv_scale = torch.where(valid_count > 0, valid_count.reciprocal(), valid_count.new_zeros(()))
        else:
            inv_scale = torch.where(denom_tensor > 0, denom_tensor.reciprocal(), denom_tensor.new_zeros(()))

        chunk_size = _flce_chunk_size(num_tokens, vocab_size, compute_dtype.itemsize)
        num_chunks = (num_tokens + chunk_size - 1) // chunk_size

        grad_input = torch.empty((num_tokens, hidden_size), dtype=compute_dtype, device=device) if need_dx else None
        # bf16 and fp32 share the fp32 exponent range, so pre-scaling [N, H] avoids scanning [V, H].
        prescale_h_for_dw = need_dw and not is_sum_reduction and compute_dtype != torch.float16
        h_for_dw = _scale_tensor_fp32(h_work, inv_scale, out_dtype=compute_dtype) if prescale_h_for_dw else h_work

        use_fp32_accum = need_dw and (weight.dtype == torch.float32 or num_chunks >= _FP32_ACCUM_MIN_CHUNKS)
        use_fp32_addmm = (
            use_fp32_accum
            and compute_dtype in (torch.bfloat16, torch.float16)
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
        dw_dtype = torch.float32 if use_fp32_accum else weight.dtype
        grad_weight = torch.empty((vocab_size, hidden_size), dtype=dw_dtype, device=device) if need_dw else None
        grad_bias = torch.zeros((vocab_size,), dtype=torch.float32, device=device) if need_db else None

        loss_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        acc_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device) if return_acc else None
        pred_1d = torch.full((num_tokens,), -1, dtype=torch.long, device=device) if return_pred else None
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
                predicted_tokens_ptr=pred_1d[start:end] if pred_1d is not None else None,
                predicted_tokens_stride=1 if pred_1d is not None else 0,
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
                RETURN_TOKEN_ACCURACY=return_acc,
                RETURN_PREDICTED_TOKENS=return_pred,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=need_grad,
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
            None if grad_input is None else _scale_tensor_fp32(grad_input, scale),
            None if grad_weight is None else _scale_inplace_if_not_one(grad_weight, dw_scale),
            None,
            None if grad_bias is None else _scale_tensor_fp32(grad_bias, scale),
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _to_cuda_denom(ref: torch.Tensor, num_items_in_batch) -> torch.Tensor | None:
    if num_items_in_batch is None:
        return None
    if isinstance(num_items_in_batch, torch.Tensor):
        return num_items_in_batch.detach().to(device=ref.device, dtype=torch.float32)
    return ref.new_full((), float(num_items_in_batch), dtype=torch.float32)


def universal_causal_lm_loss(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    softcap: float | None = None,
    num_items_in_batch=None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if shift_labels is None:
        if labels is None:
            raise ValueError("labels or shift_labels is required for fused causal LM loss")
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[..., 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.numel() == 0:
        return (hidden_states.sum() * 0.0).float(), None

    denom_tensor = _to_cuda_denom(shift_hidden, num_items_in_batch)
    loss, acc, _ = _UniversalChunkedFLCE.apply(
        shift_hidden.contiguous(),
        weight,
        shift_targets.contiguous(),
        bias,
        denom_tensor,
        ignore_index,
        softcap,
        return_token_accuracy,
        False,
        False,
    )
    return loss, acc


def install_universal_fast_flce() -> None:
    """Replace Liger's chunk_mem_const=1 FLCE path with the 320 MiB zero-sync chunked kernel. Idempotent."""
    if not _UNIVERSAL_FLCE_ENABLED:
        return
    lf = importlib.import_module("liger_kernel.transformers.functional")
    llu = importlib.import_module("liger_kernel.transformers.model.loss_utils")
    ce_output_cls = getattr(lf, "CrossEntropyOutput", None) or llu.CrossEntropyOutput

    if not getattr(lf.liger_fused_linear_cross_entropy, _PATCHED_ATTR, False):
        orig_fn = lf.liger_fused_linear_cross_entropy

        @functools.wraps(orig_fn)
        def fast_liger_flce(
            input,
            weight,
            target,
            bias=None,
            ce_weight=None,
            ignore_index: int = -100,
            lse_square_scale: float = 0.0,
            label_smoothing: float = 0.0,
            reduction: str = "mean",
            softcap=None,
            return_z_loss: bool = False,
            accum_dtype=None,
            use_token_scaling: bool = False,
            return_token_accuracy: bool = False,
            return_predicted_tokens: bool = False,
            chunk_mem_const: int = 1,
        ):
            eligible = (
                input.is_cuda
                and input.numel() > 0
                and ce_weight is None
                and lse_square_scale == 0.0
                and label_smoothing == 0.0
                and not return_z_loss
                and not use_token_scaling
                and reduction in ("mean", "sum")
                and getattr(weight, "_local_tensor", None) is None
            )
            if not eligible:
                return orig_fn(
                    input,
                    weight,
                    target,
                    bias=bias,
                    ce_weight=ce_weight,
                    ignore_index=ignore_index,
                    lse_square_scale=lse_square_scale,
                    label_smoothing=label_smoothing,
                    reduction=reduction,
                    softcap=softcap,
                    return_z_loss=return_z_loss,
                    accum_dtype=accum_dtype,
                    use_token_scaling=use_token_scaling,
                    return_token_accuracy=return_token_accuracy,
                    return_predicted_tokens=return_predicted_tokens,
                    chunk_mem_const=chunk_mem_const,
                )
            loss, acc, pred = _UniversalChunkedFLCE.apply(
                input.contiguous(),
                weight,
                target.contiguous(),
                bias,
                None,
                ignore_index,
                softcap,
                return_token_accuracy,
                return_predicted_tokens,
                reduction == "sum",
            )
            if not return_token_accuracy and not return_predicted_tokens:
                return loss
            return ce_output_cls(loss=loss, z_loss=None, token_accuracy=acc, predicted_tokens=pred)

        setattr(fast_liger_flce, _PATCHED_ATTR, True)
        lf.liger_fused_linear_cross_entropy = fast_liger_flce
        halo_ce = sys.modules.get("halo.model_loading.liger.cross_entropy")
        if halo_ce is not None:
            halo_ce.liger_fused_linear_cross_entropy = fast_liger_flce

    if not getattr(llu.fixed_fused_linear_cross_entropy, _PATCHED_ATTR, False):
        orig_fixed = llu.fixed_fused_linear_cross_entropy

        @functools.wraps(orig_fixed)
        def fast_fixed_flce(
            hidden_states: torch.Tensor,
            lm_head_weight: torch.Tensor,
            target: torch.Tensor,
            num_items_in_batch=None,
            ignore_index: int = -100,
            final_logit_softcapping=None,
            accum_dtype=None,
            return_token_accuracy: bool = False,
            return_predicted_tokens: bool = False,
            **kwargs,
        ):
            eligible = (
                hidden_states.is_cuda
                and hidden_states.numel() > 0
                and kwargs.get("ce_weight") is None
                and kwargs.get("lse_square_scale", 0.0) == 0.0
                and kwargs.get("label_smoothing", 0.0) == 0.0
                and not kwargs.get("return_z_loss", False)
                and not kwargs.get("use_token_scaling", False)
                and getattr(lm_head_weight, "_local_tensor", None) is None
            )
            if not eligible:
                return orig_fixed(
                    hidden_states,
                    lm_head_weight,
                    target,
                    num_items_in_batch=num_items_in_batch,
                    ignore_index=ignore_index,
                    final_logit_softcapping=final_logit_softcapping,
                    accum_dtype=accum_dtype,
                    return_token_accuracy=return_token_accuracy,
                    return_predicted_tokens=return_predicted_tokens,
                    **kwargs,
                )
            denom = _to_cuda_denom(hidden_states, num_items_in_batch)
            loss, acc, pred = _UniversalChunkedFLCE.apply(
                hidden_states.contiguous(),
                lm_head_weight,
                target.contiguous(),
                kwargs.get("bias"),
                denom,
                ignore_index,
                final_logit_softcapping,
                return_token_accuracy,
                return_predicted_tokens,
                False,
            )
            if return_token_accuracy or return_predicted_tokens:
                return ce_output_cls(loss=loss, token_accuracy=acc, predicted_tokens=pred)
            return loss

        setattr(fast_fixed_flce, _PATCHED_ATTR, True)
        llu.fixed_fused_linear_cross_entropy = fast_fixed_flce


def _config_router_logits(config: object) -> bool:
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "output_router_logits"):
        return bool(text_cfg.output_router_logits)
    return bool(getattr(config, "output_router_logits", False))


def install_sft_universal_flce(
    model: nn.Module,
    *,
    base: nn.Module | None = None,
    transform: object | None = None,
) -> bool:
    """Bind fast chunked FLCE onto an SFT causal-LM instance without changing non-SFT or eval paths."""
    if not _UNIVERSAL_FLCE_ENABLED or transform is None:
        return False
    base = model if base is None else base
    if getattr(base, _SFT_PATCHED_ATTR, False) or getattr(base.forward, "_halo_wrapper_lce_patched", False):
        return False
    if not (hasattr(base, "model") and hasattr(base, "lm_head")):
        return False
    if getattr(base, "mtp", None) is not None or hasattr(base, "mtp_head"):
        return False
    if not is_plain_linear_head(base.lm_head):
        return False
    try:
        if "skip_logits" in inspect.signature(base.forward).parameters:
            return False
    except (TypeError, ValueError):
        return False
    if transform.logit_scale is not None and base.lm_head.bias is not None:
        return False

    try:
        backbone_params = inspect.signature(base.model.forward).parameters
    except (TypeError, ValueError):
        return False
    backbone_takes_labels = "labels" in backbone_params
    backbone_takes_keep = "logits_to_keep" in backbone_params
    output_cls = importlib.import_module(
        "liger_kernel.transformers.model.output_classes"
    ).LigerMoeCausalLMOutputWithPast
    original_forward = base.forward

    def sft_flce_forward(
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
        if backbone_takes_labels:
            backbone_kwargs["labels"] = labels
        if backbone_takes_keep:
            backbone_kwargs["logits_to_keep"] = logits_to_keep
        outputs = self.model(*args, return_dict=True, **backbone_kwargs)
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

        fused_hidden = transform.scale_hidden(hidden_states)
        if transform.logit_scale is not None:
            fused_hidden = fused_hidden * transform.logit_scale
        weight, bias = transform.kept_rows(head.weight, head.bias)
        loss, token_accuracy = universal_causal_lm_loss(
            weight,
            bias,
            fused_hidden,
            labels,
            shift_labels,
            softcap=transform.softcap,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=return_token_accuracy,
        )
        cache_val = getattr(outputs, "cache", getattr(outputs, "past_key_values", None))
        out_kwargs = {
            "loss": loss,
            "aux_loss": None,
            "token_accuracy": token_accuracy,
            "logits": None,
            "cache": cache_val,
            "past_key_values": cache_val,
            "hidden_states": getattr(outputs, "hidden_states", None),
            "attentions": getattr(outputs, "attentions", None),
            "router_logits": getattr(outputs, "router_logits", None),
        }
        fields = getattr(output_cls, "__dataclass_fields__", None)
        if fields is not None:
            out_kwargs = {k: v for k, v in out_kwargs.items() if k in fields}
        return output_cls(**out_kwargs)

    setattr(sft_flce_forward, _SFT_PATCHED_ATTR, True)
    base.forward = MethodType(sft_flce_forward, base)
    setattr(base, _SFT_PATCHED_ATTR, True)
    return True
