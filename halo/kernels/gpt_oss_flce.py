"""Byte-budget chunked linear cross-entropy for GPT-OSS (V=201088) replacing Liger 0.8.5's small-chunk loop."""

from __future__ import annotations

import functools
import importlib
import logging

import torch
import torch.nn as nn

from halo.env import gpt_oss_flce_enabled
from halo.kernels.active_token_flce import resolve_active_token_slice, zero_loss_with_grad
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

logger = logging.getLogger(__name__)

# Dynamic transient [chunk, V] logit budget: 256 MiB floor preserves OOM rescue on 8 GB GPUs and 16k/32k sweeps;
# scales up to 4 GiB on >=24 GiB GPUs (chunk<=10240 at V=201088 bf16) so 1k..12k active tokens run in 1 fast chunk.
_FLCE_TARGET_LOGIT_BYTES = 256 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_SMALL = 2 * 1024 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_LARGE = 4 * 1024 * 1024 * 1024
_LARGE_GPU_VRAM_BYTES = 24 * 1024 * 1024 * 1024
_PATCHED_ATTR = "_halo_gptoss_fast_flce"


def _flce_logit_budget_bytes(device: torch.device | None = None) -> int:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return _FLCE_TARGET_LOGIT_BYTES
    total = int(torch.cuda.get_device_properties(device).total_memory)
    # Allocator counters only (zero CUDA host syncs).
    used = int(torch.cuda.memory_allocated(device))
    avail = max(0, total - used)
    if total >= _LARGE_GPU_VRAM_BYTES:
        reserve = max(2 * 1024**3, total // 8)
        cap = _FLCE_MAX_LOGIT_BYTES_LARGE
    else:
        reserve = max(1 * 1024**3, total // 4)
        cap = _FLCE_MAX_LOGIT_BYTES_SMALL
    budget = (avail - reserve) // 2
    return max(_FLCE_TARGET_LOGIT_BYTES, min(cap, budget))


def _flce_chunk_size(
    num_tokens: int,
    vocab_size: int,
    elem_bytes: int,
    device: torch.device | None = None,
) -> int:
    budget = _flce_logit_budget_bytes(device)
    raw = budget // max(1, vocab_size * max(1, elem_bytes))
    aligned = (raw // 128) * 128
    max_rows = aligned if aligned >= 128 else max(64, (raw // 64) * 64)
    max_rows = max(1, max_rows)
    if num_tokens <= max_rows:
        return max(1, num_tokens)
    # Balance rows across the minimum chunk count so logits_buf never over-allocates on 2-chunk shapes.
    num_chunks = (num_tokens + max_rows - 1) // max_rows
    balanced = ((num_tokens + num_chunks - 1) // num_chunks + 127) // 128 * 128
    return min(num_tokens, max(1, min(max_rows, balanced)))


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


def _scale_tensor_fp32(
    x: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if not x.is_cuda or x.numel() == 0:
        out = (x.float() * scale.float()).to(target_dtype)
        if inplace and target_dtype == x.dtype:
            return x.copy_(out)
        return out
    xc = x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    out = xc if (inplace and target_dtype == xc.dtype) else torch.empty(xc.shape, dtype=target_dtype, device=xc.device)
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


class _ChunkedGptOssLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: torch.Tensor | None,
        denom_tensor: torch.Tensor | None,
        ignore_index: int,
        return_token_accuracy: bool,
        return_predicted_tokens: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        liger_ce = importlib.import_module("liger_kernel.ops.cross_entropy").liger_cross_entropy_kernel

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

        need_valid = denom_tensor is None or return_token_accuracy
        valid_count = (target != ignore_index).sum(dtype=torch.float32) if need_valid else None
        if denom_tensor is None:
            inv_scale = torch.where(valid_count > 0, valid_count.reciprocal(), valid_count.new_zeros(()))
        else:
            inv_scale = denom_tensor.reciprocal()

        chunk_size = _flce_chunk_size(num_tokens, vocab_size, compute_dtype.itemsize, device=device)
        num_chunks = (num_tokens + chunk_size - 1) // chunk_size

        grad_input = torch.empty((num_tokens, hidden_size), dtype=compute_dtype, device=device) if need_dx else None
        # BF16 keeps FP32 exponent range and Tensor Core addmm accumulates each chunk in FP32 (dw_rel 2.6e-4, 0.0000%
        # grad_norm diff at 4-8 chunks), avoiding a 2.32 GiB FP32 grad_weight allocation and halved HBM bandwidth.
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

        loss_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        acc_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device) if return_token_accuracy else None
        pred_1d = torch.full((num_tokens,), -1, dtype=torch.long, device=device) if return_predicted_tokens else None
        logits_buf = torch.empty((chunk_size, vocab_size), dtype=compute_dtype, device=device)

        block_size = min(16384, 1 << (max(1, vocab_size) - 1).bit_length())
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)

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

            liger_ce[(rows,)](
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
                softcap=0.0,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=return_token_accuracy,
                RETURN_PREDICTED_TOKENS=return_predicted_tokens,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=False,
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
        if pred_1d is not None:
            ctx.mark_non_differentiable(pred_1d)
        ctx.dw_prescaled = dw_prescaled
        ctx.save_for_backward(grad_input, grad_weight, grad_bias, inv_scale)
        return loss, token_accuracy, pred_1d

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc, _grad_pred):
        grad_input, grad_weight, grad_bias, inv_scale = ctx.saved_tensors
        gl_f32 = grad_loss.to(torch.float32)
        scale = gl_f32 * inv_scale
        dw_scale = gl_f32 if ctx.dw_prescaled else scale
        # Scale private forward-allocated gradients in place to avoid a duplicate 1.16 GiB grad_weight allocation.
        return (
            None if grad_input is None else _scale_tensor_fp32(grad_input, scale, inplace=True),
            None if grad_weight is None else _scale_tensor_fp32(grad_weight, dw_scale, inplace=True),
            None,
            None if grad_bias is None else _scale_tensor_fp32(grad_bias, scale, inplace=True),
            None,
            None,
            None,
            None,
        )


def gpt_oss_fused_lm_loss(
    head: nn.Linear,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None = None,
    *,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if shift_labels is None:
        if labels is None:
            raise ValueError("labels or shift_labels is required for fused causal LM loss")
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[..., 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.numel() == 0:
        zero = (hidden_states.sum() * 0.0).float()
        pred = shift_targets.new_empty((0,), dtype=torch.long) if return_predicted_tokens else None
        return zero, None, pred

    if num_items_in_batch is None:
        denom_tensor = None
    elif isinstance(num_items_in_batch, torch.Tensor):
        denom_tensor = num_items_in_batch.detach().to(device=shift_hidden.device, dtype=torch.float32)
    else:
        denom_tensor = shift_hidden.new_tensor(float(num_items_in_batch), dtype=torch.float32)

    orig_n = shift_targets.numel()
    out_shape = labels[..., 1:].shape if shift_labels is None else shift_labels.shape
    active_idx, _active_count, is_empty = resolve_active_token_slice(
        orig_n, shift_targets, ignore_index, device=shift_hidden.device
    )
    if is_empty:
        loss = zero_loss_with_grad(hidden_states, head.weight, head.bias)
        acc = hidden_states.new_zeros((), dtype=torch.float32) if return_token_accuracy else None
        pred = (
            torch.full(out_shape, -1, dtype=torch.long, device=shift_hidden.device)
            if return_predicted_tokens
            else None
        )
        return loss, acc, pred
    if active_idx is not None:
        act_hidden = shift_hidden.index_select(0, active_idx)
        act_targets = shift_targets.index_select(0, active_idx)
    else:
        act_hidden = shift_hidden.contiguous()
        act_targets = shift_targets.contiguous()
    loss, token_accuracy, predicted_tokens = _ChunkedGptOssLinearCrossEntropy.apply(
        act_hidden,
        head.weight,
        act_targets,
        head.bias,
        denom_tensor,
        ignore_index,
        return_token_accuracy,
        return_predicted_tokens,
    )
    if predicted_tokens is not None:
        if active_idx is not None:
            full_pred = torch.full((orig_n,), -1, dtype=predicted_tokens.dtype, device=predicted_tokens.device)
            full_pred.index_copy_(0, active_idx, predicted_tokens)
            predicted_tokens = full_pred
        predicted_tokens = predicted_tokens.view(out_shape)
    return loss, token_accuracy, predicted_tokens


def _can_use_fast_flce(hidden: torch.Tensor, head: nn.Module, kwargs: dict) -> bool:
    if not gpt_oss_flce_enabled() or not hidden.is_cuda or not _is_plain_linear_head(head):
        return False
    if kwargs.get("use_token_scaling", False):
        return False
    if kwargs.get("ce_weight") is not None or kwargs.get("weight") is not None:
        return False
    if float(kwargs.get("label_smoothing", 0.0) or 0.0) != 0.0:
        return False
    if float(kwargs.get("lse_square_scale", 0.0) or 0.0) != 0.0:
        return False
    return not kwargs.get("return_z_loss", False)


def install_gpt_oss_fast_flce(patch_forward=None) -> bool:
    """Replace upstream Liger's ``gpt_oss.lce_forward`` with the byte-budget chunked path. Idempotent."""
    try:
        liger_gpt = importlib.import_module("liger_kernel.transformers.model.gpt_oss")
        monkey_patch = importlib.import_module("liger_kernel.transformers.monkey_patch")
        loss_utils = importlib.import_module("liger_kernel.transformers.model.loss_utils")
        output_classes = importlib.import_module("liger_kernel.transformers.model.output_classes")
        gpt_modeling = importlib.import_module("transformers.models.gpt_oss.modeling_gpt_oss")
    except ImportError:
        return False

    orig_lce_forward = liger_gpt.lce_forward
    if getattr(orig_lce_forward, _PATCHED_ATTR, False):
        if hasattr(monkey_patch, "gpt_oss_lce_forward"):
            monkey_patch.gpt_oss_lce_forward = orig_lce_forward
        return True

    LigerForCausalLMLoss = loss_utils.LigerForCausalLMLoss
    unpack_cross_entropy_result = loss_utils.unpack_cross_entropy_result
    LigerMoeCausalLMOutputWithPast = output_classes.LigerMoeCausalLMOutputWithPast
    load_balancing_loss_func = gpt_modeling.load_balancing_loss_func

    def fast_gpt_oss_lce_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        output_router_logits=None,
        cache_position=None,
        logits_to_keep=0,
        skip_logits=None,
        **kwargs,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        kwargs.pop("chunk_mem_const", None)
        shift_labels = kwargs.pop("shift_labels", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = bool(kwargs.pop("return_token_accuracy", False))
        return_predicted_tokens = bool(kwargs.pop("return_predicted_tokens", False))
        ignore_index = kwargs.pop("ignore_index", LABEL_IGNORE_INDEX)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = hidden_states[:, slice_indices, :]

        logits = None
        loss = None
        token_accuracy = None
        predicted_tokens = None

        if skip_logits is None:
            skip_logits = self.training and (labels is not None or shift_labels is not None)

        if skip_logits:
            if _can_use_fast_flce(kept_hidden_states, self.lm_head, kwargs):
                loss, token_accuracy, predicted_tokens = gpt_oss_fused_lm_loss(
                    self.lm_head,
                    kept_hidden_states,
                    labels,
                    shift_labels,
                    num_items_in_batch=num_items_in_batch,
                    ignore_index=ignore_index,
                    return_token_accuracy=return_token_accuracy,
                    return_predicted_tokens=return_predicted_tokens,
                )
            else:
                result = LigerForCausalLMLoss(
                    hidden_states=kept_hidden_states,
                    lm_head_weight=self.lm_head.weight,
                    labels=labels,
                    shift_labels=shift_labels,
                    hidden_size=self.config.hidden_size,
                    num_items_in_batch=num_items_in_batch,
                    ignore_index=ignore_index,
                    return_token_accuracy=return_token_accuracy,
                    return_predicted_tokens=return_predicted_tokens,
                    **kwargs,
                )
                loss, _, token_accuracy, predicted_tokens = unpack_cross_entropy_result(result)
        else:
            logits = self.lm_head(kept_hidden_states)
            if labels is not None or shift_labels is not None:
                loss_kwargs = dict(kwargs)
                if num_items_in_batch is not None:
                    loss_kwargs["num_items_in_batch"] = num_items_in_batch
                loss = self.loss_function(
                    logits=logits,
                    labels=labels,
                    shift_labels=shift_labels,
                    vocab_size=self.vocab_size,
                    **loss_kwargs,
                )

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None or shift_labels is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            token_accuracy=token_accuracy,
            predicted_tokens=predicted_tokens,
        )

    setattr(fast_gpt_oss_lce_forward, _PATCHED_ATTR, True)
    liger_gpt.lce_forward = fast_gpt_oss_lce_forward
    # monkey_patch imports gpt_oss_lce_forward by value at module load time, so rebind it too.
    if hasattr(monkey_patch, "gpt_oss_lce_forward"):
        monkey_patch.gpt_oss_lce_forward = fast_gpt_oss_lce_forward
    if patch_forward is not None and getattr(gpt_modeling.GptOssForCausalLM, "forward", None) is orig_lce_forward:
        patch_forward(gpt_modeling.GptOssForCausalLM, fast_gpt_oss_lce_forward)
    return True


@functools.lru_cache(maxsize=1)
def _get_selective_log_softmax_kernels():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def _selective_logp_fwd_kernel(
        logits_ptr,
        targets_ptr,
        logp_ptr,
        lse_ptr,
        stride_row,
        n_cols,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        target = tl.load(targets_ptr + row).to(tl.int64)
        row_ptr = logits_ptr + row * stride_row

        m = tl.full((), float("-inf"), dtype=tl.float32)
        d = tl.zeros((), dtype=tl.float32)
        target_logit = tl.zeros((), dtype=tl.float32)

        for col_start in range(0, n_cols, BLOCK_V):
            cols = col_start + tl.arange(0, BLOCK_V)
            mask = cols < n_cols
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            z_masked = tl.where(mask, z, float("-inf"))
            block_max = tl.max(z_masked, axis=0)
            m_new = tl.maximum(m, block_max)
            d = d * tl.exp(m - m_new) + tl.sum(tl.where(mask, tl.exp(z_masked - m_new), 0.0), axis=0)
            m = m_new
            is_target = mask & (cols.to(tl.int64) == target)
            target_logit += tl.sum(tl.where(is_target, z, 0.0), axis=0)

        lse = m + tl.log(d)
        tl.store(lse_ptr + row, lse)
        tl.store(logp_ptr + row, target_logit - lse)

    @triton.jit
    def _selective_logp_bwd_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        grad_logp_ptr,
        grad_logits_ptr,
        stride_in,
        stride_out,
        n_cols,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        target = tl.load(targets_ptr + row).to(tl.int64)
        lse = tl.load(lse_ptr + row).to(tl.float32)
        g = tl.load(grad_logp_ptr + row).to(tl.float32)
        in_ptr = logits_ptr + row * stride_in
        out_ptr = grad_logits_ptr + row * stride_out
        out_dtype = grad_logits_ptr.dtype.element_ty

        for col_start in range(0, n_cols, BLOCK_V):
            cols = col_start + tl.arange(0, BLOCK_V)
            mask = cols < n_cols
            z = tl.load(in_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            p = tl.exp(z - lse)
            is_target = cols.to(tl.int64) == target
            dz = tl.where(is_target, g * (1.0 - p), -g * p)
            tl.store(out_ptr + cols, dz.to(out_dtype), mask=mask)

    return _selective_logp_fwd_kernel, _selective_logp_bwd_kernel


class _FusedSelectiveLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_logits: torch.Tensor, targets: torch.Tensor, inplace_bwd: bool) -> torch.Tensor:
        fwd_kernel, _ = _get_selective_log_softmax_kernels()
        logits = raw_logits if raw_logits.stride(-1) == 1 else raw_logits.contiguous()
        t = targets.contiguous()
        n_rows, n_cols = logits.shape
        logp = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
        lse = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
        block_v = 4096 if n_cols >= 4096 else max(256, 1 << (n_cols - 1).bit_length())
        if n_rows > 0:
            fwd_kernel[(n_rows,)](
                logits,
                t,
                logp,
                lse,
                logits.stride(0),
                n_cols,
                BLOCK_V=block_v,
                num_warps=8,
            )
        ctx.save_for_backward(logits, t, lse)
        ctx.block_v = block_v
        ctx.inplace_bwd = bool(inplace_bwd) and (logits is raw_logits)
        return logp

    @staticmethod
    def backward(ctx, grad_logp: torch.Tensor):
        _, bwd_kernel = _get_selective_log_softmax_kernels()
        logits, t, lse = ctx.saved_tensors
        n_rows, n_cols = logits.shape
        grad_out = logits if ctx.inplace_bwd else torch.empty_like(logits)
        if n_rows > 0:
            bwd_kernel[(n_rows,)](
                logits,
                t,
                lse,
                grad_logp.contiguous(),
                grad_out,
                logits.stride(0),
                grad_out.stride(0),
                n_cols,
                BLOCK_V=ctx.block_v,
                num_warps=8,
            )
        return grad_out, None, None


def fused_selective_log_softmax(
    raw_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    inplace_bwd: bool = False,
) -> torch.Tensor:
    """Single-pass Triton ``selective_log_softmax(logits, targets)`` returning fp32 log-probs with optional in-place
    backward over ``raw_logits`` so no second ``[N, V]`` plane is allocated."""
    return _FusedSelectiveLogSoftmax.apply(raw_logits, targets, inplace_bwd)
