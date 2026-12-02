"""Fused Triton kernels for Mistral 4 (Mistral Small 4 119B) and Ministral 3:
1. Chunked linear cross-entropy without materializing ``[B*S, V]`` logits (with frozen-head LoRA fast path).
2. Deterministic (no-atomic) MLA RoPE (interleaved or rotate-half) + Llama-4 log query scale + Q/K/V assembly.
3. Deterministic (no-atomic) GQA RoPE + Llama-4 log query scale + transpose for Ministral 3.
4. Deterministic (no-atomic) Llama-mode RMSNorm, fused Residual Add + RMSNorm, and fused MLA KV split + RMSNorm.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import mistral4_fused_head_enabled, mistral4_fused_mla_rope_enabled, mistral4_fused_norm_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_FUSED_HEAD_ENABLED = mistral4_fused_head_enabled()
_FUSED_MLA_ROPE_ENABLED = mistral4_fused_mla_rope_enabled()
_FUSED_NORM_ENABLED = mistral4_fused_norm_enabled()
_FLCE_TARGET_LOGIT_BYTES = 256 * 1024 * 1024


def fused_head_enabled() -> bool:
    return _FUSED_HEAD_ENABLED


def fused_mla_rope_enabled() -> bool:
    return _FUSED_MLA_ROPE_ENABLED


def fused_norm_enabled() -> bool:
    return _FUSED_NORM_ENABLED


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


@triton.jit
def _scale_fp32_kernel(x_ptr, s_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    s = tl.load(s_ptr).to(tl.float32)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, x * s, mask=mask)


def _scale_tensor_fp32(x: torch.Tensor, scale: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if not x.is_cuda or x.numel() == 0:
        return (x.float() * scale.float()).to(target_dtype)
    xc = x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    out = torch.empty(xc.shape, dtype=target_dtype, device=xc.device)
    n = xc.numel()
    block = 1024
    _scale_fp32_kernel[((n + block - 1) // block,)](xc, sc, out, n, BLOCK=block)
    return out


@triton.jit
def _mistral4_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    V,
    stride_r,
    ignore_index,
    COMPUTE_GRAD: tl.constexpr,
    RETURN_ACC: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_r

    if target == ignore_index:
        tl.store(loss_ptr + row, 0.0)
        if RETURN_ACC:
            tl.store(correct_ptr + row, 0)
        if COMPUTE_GRAD:
            zeros = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
            for v_start in range(0, V, BLOCK_V):
                v_offs = v_start + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + v_offs, zeros, mask=v_offs < V)
        return

    m = float("-inf")
    d = 0.0
    best_idx = 0

    for v_start in range(0, V, BLOCK_V):
        v_offs = v_start + tl.arange(0, BLOCK_V)
        mask = v_offs < V
        z = tl.load(row_ptr + v_offs, mask=mask, other=float("-inf")).to(tl.float32)
        z_masked = tl.where(mask, z, float("-inf"))
        tile_max = tl.max(z_masked, axis=0)
        if RETURN_ACC:
            tile_arg = tl.argmax(z_masked, axis=0).to(tl.int32) + v_start
            best_idx = tl.where(tile_max > m, tile_arg, best_idx)
        new_m = tl.maximum(m, tile_max)
        d = d * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(z_masked - new_m), 0.0), axis=0)
        m = new_m

    lse = m + tl.log(d)
    z_t = tl.load(row_ptr + target).to(tl.float32)
    tl.store(loss_ptr + row, lse - z_t)
    if RETURN_ACC:
        tl.store(correct_ptr + row, (best_idx == target).to(tl.int32))

    if COMPUTE_GRAD:
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            mask = v_offs < V
            z = tl.load(row_ptr + v_offs, mask=mask, other=0.0).to(tl.float32)
            p = tl.exp(z - lse)
            dz = tl.where(v_offs == target, p - 1.0, p)
            tl.store(row_ptr + v_offs, dz.to(logits_ptr.dtype.element_ty), mask=mask)


class _FusedChunkedMistral4CE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        inv_denom: torch.Tensor,
        ignore_index: int,
        return_token_accuracy: bool,
        chunk_rows: int,
    ):
        N, H = hidden.shape
        V = weight.shape[0]
        device = hidden.device
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]
        compute_grad = need_dh or need_dw or need_db

        compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else weight.dtype
        h_work = hidden if hidden.dtype == compute_dtype else hidden.to(compute_dtype)
        w_work = weight if weight.dtype == compute_dtype else weight.to(compute_dtype)
        if not h_work.is_contiguous():
            h_work = h_work.contiguous()
        if not w_work.is_contiguous():
            w_work = w_work.contiguous()
        b_work = (
            None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(compute_dtype)).contiguous()
        )

        block_v = min(4096, max(128, triton.next_power_of_2(V)))
        num_warps = 8 if block_v >= 2048 else 4

        num_chunks = (N + chunk_rows - 1) // chunk_rows
        use_fp32_accum = need_dw and (weight.dtype == torch.float32 or num_chunks > 1)
        use_fp32_addmm = (
            use_fp32_accum
            and compute_dtype in (torch.bfloat16, torch.float16)
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
        dw_dtype = torch.float32 if use_fp32_accum else weight.dtype

        d_hidden = torch.empty((N, H), device=device, dtype=compute_dtype) if need_dh else None
        d_weight = torch.empty((V, H), device=device, dtype=dw_dtype) if need_dw else None
        d_bias = torch.zeros((V,), device=device, dtype=torch.float32) if need_db else None

        max_c = min(chunk_rows, N)
        logits_buf = torch.empty((max_c, V), device=device, dtype=compute_dtype)
        loss_buf = torch.empty((max_c,), device=device, dtype=torch.float32)
        corr_buf = torch.empty((max_c,), device=device, dtype=torch.int32)

        total_loss = hidden.new_zeros((), dtype=torch.float32)
        total_correct = hidden.new_zeros((), dtype=torch.int64)
        w_t = w_work.t()

        for ci, start in enumerate(range(0, N, chunk_rows)):
            end = min(start + chunk_rows, N)
            c = end - start
            h_chunk = h_work[start:end]
            t_chunk = targets[start:end]
            logits_chunk = logits_buf[:c]
            torch.mm(h_chunk, w_t, out=logits_chunk)
            if b_work is not None:
                logits_chunk.add_(b_work)
            _mistral4_ce_fwd_bwd_kernel[(c,)](
                logits_chunk,
                t_chunk,
                loss_buf,
                corr_buf,
                V,
                logits_chunk.stride(0),
                ignore_index,
                COMPUTE_GRAD=compute_grad,
                RETURN_ACC=return_token_accuracy,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
            total_loss = total_loss + loss_buf[:c].sum()
            if return_token_accuracy:
                total_correct = total_correct + corr_buf[:c].sum(dtype=torch.int64)
            if d_hidden is not None:
                torch.mm(logits_chunk, w_work, out=d_hidden[start:end])
            if d_weight is not None:
                if d_weight.dtype == compute_dtype:
                    if ci == 0:
                        torch.mm(logits_chunk.t(), h_chunk, out=d_weight)
                    else:
                        torch.addmm(d_weight, logits_chunk.t(), h_chunk, out=d_weight)
                elif use_fp32_addmm:
                    torch.addmm(
                        d_weight,
                        logits_chunk.t(),
                        h_chunk,
                        beta=0.0 if ci == 0 else 1.0,
                        out_dtype=torch.float32,
                        out=d_weight,
                    )
                else:
                    chunk_dw = torch.mm(logits_chunk.t(), h_chunk).to(d_weight.dtype)
                    if ci == 0:
                        d_weight.copy_(chunk_dw)
                    else:
                        d_weight.add_(chunk_dw)
                    del chunk_dw
            if d_bias is not None:
                d_bias.add_(logits_chunk.sum(dim=0, dtype=torch.float32))

        del logits_buf
        dw_prescaled = False
        if d_weight is not None and d_weight.dtype != weight.dtype:
            d_weight = _scale_tensor_fp32(d_weight, inv_denom, out_dtype=weight.dtype)
            dw_prescaled = True

        loss = total_loss * inv_denom
        ctx.save_for_backward(d_hidden, d_weight, d_bias, inv_denom)
        ctx.dw_prescaled = dw_prescaled
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.mark_non_differentiable(total_correct)
        return loss, total_correct

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_correct):
        d_hidden, d_weight, d_bias, inv_denom = ctx.saved_tensors
        gl_f32 = grad_loss.to(torch.float32)
        scale = gl_f32 * inv_denom
        dw_scale = gl_f32 if ctx.dw_prescaled else scale
        dh = None if d_hidden is None else _scale_tensor_fp32(d_hidden, scale, out_dtype=ctx.hidden_dtype)
        dw = None if d_weight is None else _scale_tensor_fp32(d_weight, dw_scale, out_dtype=ctx.weight_dtype)
        db = None if d_bias is None else _scale_tensor_fp32(d_bias, scale, out_dtype=ctx.bias_dtype)
        return dh, dw, db, None, None, None, None, None


def _chunked_ce_cpu(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    inv_denom: torch.Tensor,
    ignore_index: int,
    return_token_accuracy: bool,
    chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    total_correct = hidden.new_zeros((), dtype=torch.int64)
    for start in range(0, hidden.shape[0], chunk_rows):
        end = min(start + chunk_rows, hidden.shape[0])
        logits_chunk = F.linear(hidden[start:end], weight, bias).float()
        t_chunk = targets[start:end]
        total_loss = total_loss + F.cross_entropy(logits_chunk, t_chunk, ignore_index=ignore_index, reduction="sum")
        if return_token_accuracy:
            valid = t_chunk != ignore_index
            total_correct = total_correct + ((logits_chunk.argmax(dim=-1) == t_chunk) & valid).sum(dtype=torch.int64)
    return total_loss * inv_denom, total_correct


def fused_chunked_mistral4_ce(
    head: nn.Linear,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked linear + fp32 cross-entropy without materializing ``[B*S, V]`` logits."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("labels or shift_labels is required for fused_chunked_mistral4_ce")
        if hidden_states.shape[-2] <= 1:
            zero = (hidden_states.sum() * 0.0).float()
            return zero, None
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[..., 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    if shift_targets.numel() == 0:
        zero = (hidden_states.sum() * 0.0).float()
        return zero, None

    shift_targets = shift_targets.to(device=hidden_states.device, dtype=torch.long).contiguous()
    weight = head.weight
    bias = head.bias

    valid_count = (shift_targets != ignore_index).sum().to(torch.float32)
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.detach().to(device=hidden_states.device, dtype=torch.float32)
            if isinstance(num_items_in_batch, torch.Tensor)
            else hidden_states.new_full((), float(num_items_in_batch), dtype=torch.float32)
        )
    else:
        denom = valid_count
    inv_denom = torch.where(denom > 0, 1.0 / denom.clamp_min(1.0), torch.zeros_like(denom))

    N = shift_hidden.shape[0]
    V = weight.shape[0]
    if chunk_rows is None:
        compute_dtype = (
            torch.get_autocast_dtype("cuda")
            if shift_hidden.is_cuda and torch.is_autocast_enabled("cuda")
            else weight.dtype
        )
        elem_bytes = max(compute_dtype.itemsize, 1)
        est = max(64, (_FLCE_TARGET_LOGIT_BYTES // max(V * elem_bytes, 1)) // 64 * 64)
        chunk_rows = min(est, N)
    else:
        chunk_rows = max(1, min(chunk_rows, N))

    if shift_hidden.is_cuda and weight.is_cuda and fused_head_enabled():
        loss, total_correct = _FusedChunkedMistral4CE.apply(
            shift_hidden,
            weight,
            bias,
            shift_targets,
            inv_denom,
            ignore_index,
            return_token_accuracy,
            chunk_rows,
        )
    else:
        loss, total_correct = _chunked_ce_cpu(
            shift_hidden,
            weight,
            bias,
            shift_targets,
            inv_denom,
            ignore_index,
            return_token_accuracy,
            chunk_rows,
        )

    token_accuracy: torch.Tensor | None = None
    if return_token_accuracy:
        token_accuracy = torch.where(
            valid_count > 0,
            total_correct.to(torch.float32) / valid_count.clamp_min(1.0),
            torch.zeros_like(valid_count),
        )
    return loss, token_accuracy


@triton.jit(do_not_specialize=["S"])
def _mla_rope_scale_fwd_kernel(
    q_ptr,
    k_nope_ptr,
    k_rot_ptr,
    v_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    S,
    H,
    D_NOPE,
    D_ROPE,
    D_V,
    sq_b,
    sq_s,
    sq_h,
    skn_b,
    skn_s,
    skn_h,
    skr_b,
    skr_s,
    skr_h,
    sv_b,
    sv_s,
    sv_h,
    scs_b,
    scs_s,
    sp_b,
    sp_s,
    soq_b,
    soq_h,
    soq_s,
    sok_b,
    sok_h,
    sok_s,
    sov_b,
    sov_h,
    sov_s,
    beta,
    orig_max,
    ROPE_INTERLEAVE: tl.constexpr,
    SHARED_K: tl.constexpr,
    FUSE_V: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
    H_BLK: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h0 = tl.program_id(1).to(tl.int64) * H_BLK
    b = bs // S
    s = bs - b * S

    out_dtype = out_q_ptr.dtype.element_ty
    pos_f = tl.load(pos_ptr + b * sp_b + s * sp_s).to(tl.float32)
    scale = (1.0 + beta * tl.log(1.0 + tl.floor(pos_f / orig_max))).to(out_dtype).to(tl.float32)

    half_rope = D_ROPE // 2
    j_offs = tl.arange(0, BLOCK_HALF)
    half_mask = j_offs < half_rope
    full_offs = tl.arange(0, 2 * BLOCK_HALF)
    full_mask = full_offs < D_ROPE

    cs_base = b * scs_b + s * scs_s
    c1 = tl.load(cos_ptr + cs_base + j_offs, mask=half_mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_base + j_offs, mask=half_mask, other=0.0).to(tl.float32)
    if ROPE_INTERLEAVE:
        c2 = c1
        s2 = s1
    else:
        c2 = tl.load(cos_ptr + cs_base + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_base + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)

    if SHARED_K:
        kr_base = b * skr_b + s * skr_s
        if ROPE_INTERLEAVE:
            kr_full = tl.load(k_rot_ptr + kr_base + full_offs, mask=full_mask, other=0.0).to(tl.float32)
            kr1, kr2 = tl.split(tl.reshape(kr_full, (BLOCK_HALF, 2)))
        else:
            kr1 = tl.load(k_rot_ptr + kr_base + j_offs, mask=half_mask, other=0.0).to(tl.float32)
            kr2 = tl.load(k_rot_ptr + kr_base + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
        k_out1_shared = (kr1 * c1 - kr2 * s1).to(out_dtype)
        k_out2_shared = (kr2 * c2 + kr1 * s2).to(out_dtype)

    nope_offs = tl.arange(0, BLOCK_NOPE)
    nope_mask = nope_offs < D_NOPE
    if FUSE_V:
        v_offs = tl.arange(0, BLOCK_V)
        v_mask = v_offs < D_V

    for hh in tl.static_range(H_BLK):
        h = h0 + hh
        if h < H:
            q_base = b * sq_b + s * sq_s + h * sq_h
            oq_base = b * soq_b + h * soq_h + s * soq_s
            q_nope = tl.load(q_ptr + q_base + nope_offs, mask=nope_mask, other=0.0).to(tl.float32)
            tl.store(out_q_ptr + oq_base + nope_offs, (q_nope * scale).to(out_dtype), mask=nope_mask)

            qp_base = q_base + D_NOPE
            if ROPE_INTERLEAVE:
                qp_full = tl.load(q_ptr + qp_base + full_offs, mask=full_mask, other=0.0).to(tl.float32)
                qp1, qp2 = tl.split(tl.reshape(qp_full, (BLOCK_HALF, 2)))
            else:
                qp1 = tl.load(q_ptr + qp_base + j_offs, mask=half_mask, other=0.0).to(tl.float32)
                qp2 = tl.load(q_ptr + qp_base + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
            q_out1 = ((qp1 * c1 - qp2 * s1).to(out_dtype).to(tl.float32) * scale).to(out_dtype)
            q_out2 = ((qp2 * c2 + qp1 * s2).to(out_dtype).to(tl.float32) * scale).to(out_dtype)
            tl.store(out_q_ptr + oq_base + D_NOPE + j_offs, q_out1, mask=half_mask)
            tl.store(out_q_ptr + oq_base + D_NOPE + half_rope + j_offs, q_out2, mask=half_mask)

            kn_base = b * skn_b + s * skn_s + h * skn_h
            ok_base = b * sok_b + h * sok_h + s * sok_s
            k_nope = tl.load(k_nope_ptr + kn_base + nope_offs, mask=nope_mask, other=0.0)
            tl.store(out_k_ptr + ok_base + nope_offs, k_nope, mask=nope_mask)

            if SHARED_K:
                tl.store(out_k_ptr + ok_base + D_NOPE + j_offs, k_out1_shared, mask=half_mask)
                tl.store(out_k_ptr + ok_base + D_NOPE + half_rope + j_offs, k_out2_shared, mask=half_mask)
            else:
                kr_base_h = b * skr_b + s * skr_s + h * skr_h
                if ROPE_INTERLEAVE:
                    kr_full = tl.load(k_rot_ptr + kr_base_h + full_offs, mask=full_mask, other=0.0).to(tl.float32)
                    kr1, kr2 = tl.split(tl.reshape(kr_full, (BLOCK_HALF, 2)))
                else:
                    kr1 = tl.load(k_rot_ptr + kr_base_h + j_offs, mask=half_mask, other=0.0).to(tl.float32)
                    kr2 = tl.load(k_rot_ptr + kr_base_h + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
                tl.store(out_k_ptr + ok_base + D_NOPE + j_offs, (kr1 * c1 - kr2 * s1).to(out_dtype), mask=half_mask)
                tl.store(
                    out_k_ptr + ok_base + D_NOPE + half_rope + j_offs,
                    (kr2 * c2 + kr1 * s2).to(out_dtype),
                    mask=half_mask,
                )

            if FUSE_V:
                v_base = b * sv_b + s * sv_s + h * sv_h
                ov_base = b * sov_b + h * sov_h + s * sov_s
                v_val = tl.load(v_ptr + v_base + v_offs, mask=v_mask, other=0.0)
                tl.store(out_v_ptr + ov_base + v_offs, v_val, mask=v_mask)


@triton.jit(do_not_specialize=["S"])
def _mla_rope_scale_bwd_shared_k_kernel(
    dq_ptr,
    dk_ptr,
    dv_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_dq_ptr,
    out_dkv_ptr,
    out_dkr_ptr,
    S,
    H,
    D_NOPE,
    D_ROPE,
    D_V,
    sdq_b,
    sdq_h,
    sdq_s,
    sdk_b,
    sdk_h,
    sdk_s,
    sdv_b,
    sdv_h,
    sdv_s,
    scs_b,
    scs_s,
    sp_b,
    sp_s,
    sodq_b,
    sodq_s,
    sodq_h,
    sodkv_b,
    sodkv_s,
    sodkv_h,
    sodkr_b,
    sodkr_s,
    beta,
    orig_max,
    ROPE_INTERLEAVE: tl.constexpr,
    FUSE_V: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DKV: tl.constexpr,
    NEED_DKR: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    b = bs // S
    s = bs - b * S

    out_dtype = dq_ptr.dtype.element_ty
    pos_f = tl.load(pos_ptr + b * sp_b + s * sp_s).to(tl.float32)
    scale = (1.0 + beta * tl.log(1.0 + tl.floor(pos_f / orig_max))).to(out_dtype).to(tl.float32)

    half_rope = D_ROPE // 2
    j_offs = tl.arange(0, BLOCK_HALF)
    half_mask = j_offs < half_rope
    full_offs = tl.arange(0, 2 * BLOCK_HALF)
    full_mask = full_offs < D_ROPE

    cs_base = b * scs_b + s * scs_s
    c1 = tl.load(cos_ptr + cs_base + j_offs, mask=half_mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_base + j_offs, mask=half_mask, other=0.0).to(tl.float32)
    if ROPE_INTERLEAVE:
        c2 = c1
        s2 = s1
    else:
        c2 = tl.load(cos_ptr + cs_base + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_base + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)

    nope_offs = tl.arange(0, BLOCK_NOPE)
    nope_mask = nope_offs < D_NOPE
    if FUSE_V:
        v_offs = tl.arange(0, BLOCK_V)
        v_mask = v_offs < D_V

    acc_dk1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    acc_dk2 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

    for h in range(0, H):
        if NEED_DQ:
            dq_base = b * sdq_b + h * sdq_h + s * sdq_s
            odq_base = b * sodq_b + s * sodq_s + h * sodq_h
            dq_nope = tl.load(dq_ptr + dq_base + nope_offs, mask=nope_mask, other=0.0).to(tl.float32)
            tl.store(out_dq_ptr + odq_base + nope_offs, (dq_nope * scale).to(out_dtype), mask=nope_mask)

            dq1 = tl.load(dq_ptr + dq_base + D_NOPE + j_offs, mask=half_mask, other=0.0).to(tl.float32) * scale
            dq2 = (
                tl.load(dq_ptr + dq_base + D_NOPE + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
                * scale
            )
            dx1 = dq1 * c1 + dq2 * s2
            dx2 = -dq1 * s1 + dq2 * c2
            if ROPE_INTERLEAVE:
                dx_full = tl.reshape(tl.join(dx1, dx2), (2 * BLOCK_HALF,))
                tl.store(out_dq_ptr + odq_base + D_NOPE + full_offs, dx_full.to(out_dtype), mask=full_mask)
            else:
                tl.store(out_dq_ptr + odq_base + D_NOPE + j_offs, dx1.to(out_dtype), mask=half_mask)
                tl.store(out_dq_ptr + odq_base + D_NOPE + half_rope + j_offs, dx2.to(out_dtype), mask=half_mask)

        dk_base = b * sdk_b + h * sdk_h + s * sdk_s
        if NEED_DKV:
            odkv_base = b * sodkv_b + s * sodkv_s + h * sodkv_h
            dk_nope = tl.load(dk_ptr + dk_base + nope_offs, mask=nope_mask, other=0.0)
            tl.store(out_dkv_ptr + odkv_base + nope_offs, dk_nope, mask=nope_mask)
            if FUSE_V:
                dv_base = b * sdv_b + h * sdv_h + s * sdv_s
                dv_val = tl.load(dv_ptr + dv_base + v_offs, mask=v_mask, other=0.0)
                tl.store(out_dkv_ptr + odkv_base + D_NOPE + v_offs, dv_val, mask=v_mask)

        if NEED_DKR:
            dk1 = tl.load(dk_ptr + dk_base + D_NOPE + j_offs, mask=half_mask, other=0.0).to(tl.float32)
            dk2 = tl.load(dk_ptr + dk_base + D_NOPE + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
            acc_dk1 += dk1
            acc_dk2 += dk2

    if NEED_DKR:
        odkr_base = b * sodkr_b + s * sodkr_s
        dkr1 = acc_dk1 * c1 + acc_dk2 * s2
        dkr2 = -acc_dk1 * s1 + acc_dk2 * c2
        if ROPE_INTERLEAVE:
            dkr_full = tl.reshape(tl.join(dkr1, dkr2), (2 * BLOCK_HALF,))
            tl.store(out_dkr_ptr + odkr_base + full_offs, dkr_full.to(out_dtype), mask=full_mask)
        else:
            tl.store(out_dkr_ptr + odkr_base + j_offs, dkr1.to(out_dtype), mask=half_mask)
            tl.store(out_dkr_ptr + odkr_base + half_rope + j_offs, dkr2.to(out_dtype), mask=half_mask)


@triton.jit(do_not_specialize=["S"])
def _mla_rope_scale_bwd_per_head_k_kernel(
    dq_ptr,
    dk_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_dq_ptr,
    out_dk_ptr,
    S,
    H,
    D_NOPE,
    D_ROPE,
    sdq_b,
    sdq_h,
    sdq_s,
    sdk_b,
    sdk_h,
    sdk_s,
    scs_b,
    scs_s,
    sp_b,
    sp_s,
    sodq_b,
    sodq_s,
    sodq_h,
    sodk_b,
    sodk_s,
    sodk_h,
    beta,
    orig_max,
    ROPE_INTERLEAVE: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DK: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    H_BLK: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h0 = tl.program_id(1).to(tl.int64) * H_BLK
    b = bs // S
    s = bs - b * S

    out_dtype = dq_ptr.dtype.element_ty
    pos_f = tl.load(pos_ptr + b * sp_b + s * sp_s).to(tl.float32)
    scale = (1.0 + beta * tl.log(1.0 + tl.floor(pos_f / orig_max))).to(out_dtype).to(tl.float32)

    half_rope = D_ROPE // 2
    j_offs = tl.arange(0, BLOCK_HALF)
    half_mask = j_offs < half_rope
    full_offs = tl.arange(0, 2 * BLOCK_HALF)
    full_mask = full_offs < D_ROPE

    cs_base = b * scs_b + s * scs_s
    c1 = tl.load(cos_ptr + cs_base + j_offs, mask=half_mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + cs_base + j_offs, mask=half_mask, other=0.0).to(tl.float32)
    if ROPE_INTERLEAVE:
        c2 = c1
        s2 = s1
    else:
        c2 = tl.load(cos_ptr + cs_base + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
        s2 = tl.load(sin_ptr + cs_base + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)

    nope_offs = tl.arange(0, BLOCK_NOPE)
    nope_mask = nope_offs < D_NOPE

    for hh in tl.static_range(H_BLK):
        h = h0 + hh
        if h < H:
            if NEED_DQ:
                dq_base = b * sdq_b + h * sdq_h + s * sdq_s
                odq_base = b * sodq_b + s * sodq_s + h * sodq_h
                dq_nope = tl.load(dq_ptr + dq_base + nope_offs, mask=nope_mask, other=0.0).to(tl.float32)
                tl.store(out_dq_ptr + odq_base + nope_offs, (dq_nope * scale).to(out_dtype), mask=nope_mask)

                dq1 = tl.load(dq_ptr + dq_base + D_NOPE + j_offs, mask=half_mask, other=0.0).to(tl.float32) * scale
                dq2 = (
                    tl.load(dq_ptr + dq_base + D_NOPE + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
                    * scale
                )
                dx1 = dq1 * c1 + dq2 * s2
                dx2 = -dq1 * s1 + dq2 * c2
                if ROPE_INTERLEAVE:
                    dx_full = tl.reshape(tl.join(dx1, dx2), (2 * BLOCK_HALF,))
                    tl.store(out_dq_ptr + odq_base + D_NOPE + full_offs, dx_full.to(out_dtype), mask=full_mask)
                else:
                    tl.store(out_dq_ptr + odq_base + D_NOPE + j_offs, dx1.to(out_dtype), mask=half_mask)
                    tl.store(out_dq_ptr + odq_base + D_NOPE + half_rope + j_offs, dx2.to(out_dtype), mask=half_mask)

            if NEED_DK:
                dk_base = b * sdk_b + h * sdk_h + s * sdk_s
                odk_base = b * sodk_b + s * sodk_s + h * sodk_h
                dk_nope = tl.load(dk_ptr + dk_base + nope_offs, mask=nope_mask, other=0.0)
                tl.store(out_dk_ptr + odk_base + nope_offs, dk_nope, mask=nope_mask)

                dk1 = tl.load(dk_ptr + dk_base + D_NOPE + j_offs, mask=half_mask, other=0.0).to(tl.float32)
                dk2 = tl.load(dk_ptr + dk_base + D_NOPE + half_rope + j_offs, mask=half_mask, other=0.0).to(tl.float32)
                dkr1 = dk1 * c1 + dk2 * s2
                dkr2 = -dk1 * s1 + dk2 * c2
                if ROPE_INTERLEAVE:
                    dkr_full = tl.reshape(tl.join(dkr1, dkr2), (2 * BLOCK_HALF,))
                    tl.store(out_dk_ptr + odk_base + D_NOPE + full_offs, dkr_full.to(out_dtype), mask=full_mask)
                else:
                    tl.store(out_dk_ptr + odk_base + D_NOPE + j_offs, dkr1.to(out_dtype), mask=half_mask)
                    tl.store(out_dk_ptr + odk_base + D_NOPE + half_rope + j_offs, dkr2.to(out_dtype), mask=half_mask)


def _norm_pos_and_cs(
    cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor, B: int, S: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Normalize ``cos``/``sin`` to 3-D ``[B_cs, S, D_rope]`` and ``position_ids`` to 2-D ``[B_pos, S]``."""
    if cos.dim() == 4:
        cos = cos.squeeze(1) if cos.shape[1] == 1 else cos.squeeze(2)
    if sin.dim() == 4:
        sin = sin.squeeze(1) if sin.shape[1] == 1 else sin.squeeze(2)
    if cos.stride(-1) != 1:
        cos = cos.contiguous()
    if sin.stride(-1) != 1:
        sin = sin.contiguous()
    if position_ids.dim() == 1:
        position_ids = position_ids.unsqueeze(0)
    if position_ids.stride(-1) != 1:
        position_ids = position_ids.contiguous()
    scs_b = 0 if cos.shape[0] == 1 else cos.stride(0)
    sp_b = 0 if position_ids.shape[0] == 1 else position_ids.stride(0)
    return cos, sin, position_ids, scs_b, sp_b


class _FusedMistral4MLARoPEScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        kv_raw: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        beta: float,
        orig_max: float,
        rope_interleave: bool,
    ):
        B, S, H, _ = q_raw.shape
        if q_raw.stride(-1) != 1:
            q_raw = q_raw.contiguous()
        if kv_raw.stride(-1) != 1:
            kv_raw = kv_raw.contiguous()
        if k_rot.stride(-1) != 1:
            k_rot = k_rot.contiguous()
        cos, sin, position_ids, scs_b, sp_b = _norm_pos_and_cs(cos, sin, position_ids, B, S)

        qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        out_q = torch.empty((B, H, S, qk_head_dim), device=q_raw.device, dtype=q_raw.dtype)
        out_k = torch.empty((B, H, S, qk_head_dim), device=q_raw.device, dtype=q_raw.dtype)
        out_v = torch.empty((B, H, S, v_head_dim), device=q_raw.device, dtype=kv_raw.dtype)

        block_nope = max(16, triton.next_power_of_2(qk_nope_head_dim))
        block_half = max(16, triton.next_power_of_2(qk_rope_head_dim // 2))
        block_v = max(16, triton.next_power_of_2(v_head_dim))
        h_blk = 4 if H >= 4 else 1

        v_slice = kv_raw[..., qk_nope_head_dim:]
        grid = (B * S, triton.cdiv(H, h_blk))
        _mla_rope_scale_fwd_kernel[grid](
            q_raw,
            kv_raw,
            k_rot,
            v_slice,
            cos,
            sin,
            position_ids,
            out_q,
            out_k,
            out_v,
            S,
            H,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            q_raw.stride(0),
            q_raw.stride(1),
            q_raw.stride(2),
            kv_raw.stride(0),
            kv_raw.stride(1),
            kv_raw.stride(2),
            k_rot.stride(0),
            k_rot.stride(1),
            0,
            v_slice.stride(0),
            v_slice.stride(1),
            v_slice.stride(2),
            scs_b,
            cos.stride(1),
            sp_b,
            position_ids.stride(1),
            out_q.stride(0),
            out_q.stride(1),
            out_q.stride(2),
            out_k.stride(0),
            out_k.stride(1),
            out_k.stride(2),
            out_v.stride(0),
            out_v.stride(1),
            out_v.stride(2),
            float(beta),
            float(orig_max),
            ROPE_INTERLEAVE=rope_interleave,
            SHARED_K=True,
            FUSE_V=True,
            BLOCK_NOPE=block_nope,
            BLOCK_HALF=block_half,
            BLOCK_V=block_v,
            H_BLK=h_blk,
            num_warps=4,
        )

        # Pure linear transform: backward needs only cos, sin, and position_ids (zero Q/K/V activation memory!).
        ctx.save_for_backward(cos, sin, position_ids)
        ctx.meta = (
            B,
            S,
            H,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            float(beta),
            float(orig_max),
            rope_interleave,
            q_raw.dtype,
            scs_b,
            sp_b,
        )
        return out_q, out_k, out_v

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        cos, sin, position_ids = ctx.saved_tensors
        B, S, H, d_nope, d_rope, d_v, beta, orig_max, rope_interleave, dtype, scs_b, sp_b = ctx.meta
        need_dq = ctx.needs_input_grad[0] and grad_q is not None
        need_dkv = ctx.needs_input_grad[1] and (grad_k is not None or grad_v is not None)
        need_dkr = ctx.needs_input_grad[2] and grad_k is not None

        device = cos.device
        if grad_q is None:
            grad_q = torch.zeros((B, H, S, d_nope + d_rope), device=device, dtype=dtype)
        elif grad_q.stride(-1) != 1:
            grad_q = grad_q.contiguous()
        if grad_k is None:
            grad_k = torch.zeros((B, H, S, d_nope + d_rope), device=device, dtype=dtype)
        elif grad_k.stride(-1) != 1:
            grad_k = grad_k.contiguous()
        if grad_v is None:
            grad_v = torch.zeros((B, H, S, d_v), device=device, dtype=dtype)
        elif grad_v.stride(-1) != 1:
            grad_v = grad_v.contiguous()

        d_q = torch.empty((B, S, H, d_nope + d_rope), device=device, dtype=dtype) if need_dq else grad_q
        d_kv = torch.empty((B, S, H, d_nope + d_v), device=device, dtype=dtype) if need_dkv else grad_k
        d_kr = torch.empty((B, S, d_rope), device=device, dtype=dtype) if need_dkr else grad_k

        block_nope = max(16, triton.next_power_of_2(d_nope))
        block_half = max(16, triton.next_power_of_2(d_rope // 2))
        block_v = max(16, triton.next_power_of_2(d_v))

        _mla_rope_scale_bwd_shared_k_kernel[(B * S,)](
            grad_q,
            grad_k,
            grad_v,
            cos,
            sin,
            position_ids,
            d_q,
            d_kv,
            d_kr,
            S,
            H,
            d_nope,
            d_rope,
            d_v,
            grad_q.stride(0),
            grad_q.stride(1),
            grad_q.stride(2),
            grad_k.stride(0),
            grad_k.stride(1),
            grad_k.stride(2),
            grad_v.stride(0),
            grad_v.stride(1),
            grad_v.stride(2),
            scs_b,
            cos.stride(1),
            sp_b,
            position_ids.stride(1),
            d_q.stride(0) if need_dq else 0,
            d_q.stride(1) if need_dq else 0,
            d_q.stride(2) if need_dq else 0,
            d_kv.stride(0) if need_dkv else 0,
            d_kv.stride(1) if need_dkv else 0,
            d_kv.stride(2) if need_dkv else 0,
            d_kr.stride(0) if need_dkr else 0,
            d_kr.stride(1) if need_dkr else 0,
            beta,
            orig_max,
            ROPE_INTERLEAVE=rope_interleave,
            FUSE_V=True,
            NEED_DQ=need_dq,
            NEED_DKV=need_dkv,
            NEED_DKR=need_dkr,
            BLOCK_NOPE=block_nope,
            BLOCK_HALF=block_half,
            BLOCK_V=block_v,
            num_warps=4,
        )
        return (
            d_q if need_dq else None,
            d_kv if need_dkv else None,
            d_kr if need_dkr else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedMistral4CPRoPEScale(torch.autograd.Function):
    """Fused MLA RoPE + Llama-4 log-scale for Ulysses CP (``[B, S, H, D_qk]`` Q and per-head K)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        beta: float,
        orig_max: float,
        rope_interleave: bool,
    ):
        B, S, H, D = q.shape
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        cos, sin, position_ids, scs_b, sp_b = _norm_pos_and_cs(cos, sin, position_ids, B, S)

        out_q = torch.empty((B, S, H, D), device=q.device, dtype=q.dtype)
        out_k = torch.empty((B, S, H, D), device=k.device, dtype=k.dtype)

        block_nope = max(16, triton.next_power_of_2(qk_nope_head_dim))
        block_half = max(16, triton.next_power_of_2(qk_rope_head_dim // 2))
        h_blk = 4 if H >= 4 else 1

        k_rot_view = k[..., qk_nope_head_dim:]
        grid = (B * S, triton.cdiv(H, h_blk))
        _mla_rope_scale_fwd_kernel[grid](
            q,
            k,
            k_rot_view,
            k,
            cos,
            sin,
            position_ids,
            out_q,
            out_k,
            out_k,
            S,
            H,
            qk_nope_head_dim,
            qk_rope_head_dim,
            1,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k_rot_view.stride(0),
            k_rot_view.stride(1),
            k_rot_view.stride(2),
            0,
            0,
            0,
            scs_b,
            cos.stride(1),
            sp_b,
            position_ids.stride(1),
            out_q.stride(0),
            out_q.stride(2),
            out_q.stride(1),
            out_k.stride(0),
            out_k.stride(2),
            out_k.stride(1),
            0,
            0,
            0,
            float(beta),
            float(orig_max),
            ROPE_INTERLEAVE=rope_interleave,
            SHARED_K=False,
            FUSE_V=False,
            BLOCK_NOPE=block_nope,
            BLOCK_HALF=block_half,
            BLOCK_V=16,
            H_BLK=h_blk,
            num_warps=4,
        )

        ctx.save_for_backward(cos, sin, position_ids)
        ctx.meta = (
            B,
            S,
            H,
            qk_nope_head_dim,
            qk_rope_head_dim,
            float(beta),
            float(orig_max),
            rope_interleave,
            scs_b,
            sp_b,
        )
        return out_q, out_k

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor | None, grad_k: torch.Tensor | None):
        cos, sin, position_ids = ctx.saved_tensors
        B, S, H, d_nope, d_rope, beta, orig_max, rope_interleave, scs_b, sp_b = ctx.meta
        need_dq = ctx.needs_input_grad[0] and grad_q is not None
        need_dk = ctx.needs_input_grad[1] and grad_k is not None

        device = cos.device
        dtype = grad_q.dtype if grad_q is not None else (grad_k.dtype if grad_k is not None else cos.dtype)
        if grad_q is None:
            grad_q = torch.zeros((B, S, H, d_nope + d_rope), device=device, dtype=dtype)
        elif grad_q.stride(-1) != 1:
            grad_q = grad_q.contiguous()
        if grad_k is None:
            grad_k = torch.zeros((B, S, H, d_nope + d_rope), device=device, dtype=dtype)
        elif grad_k.stride(-1) != 1:
            grad_k = grad_k.contiguous()

        d_q = torch.empty((B, S, H, d_nope + d_rope), device=device, dtype=grad_q.dtype) if need_dq else grad_q
        d_k = torch.empty((B, S, H, d_nope + d_rope), device=device, dtype=grad_k.dtype) if need_dk else grad_k

        block_nope = max(16, triton.next_power_of_2(d_nope))
        block_half = max(16, triton.next_power_of_2(d_rope // 2))
        h_blk = 4 if H >= 4 else 1

        grid = (B * S, triton.cdiv(H, h_blk))
        _mla_rope_scale_bwd_per_head_k_kernel[grid](
            grad_q,
            grad_k,
            cos,
            sin,
            position_ids,
            d_q,
            d_k,
            S,
            H,
            d_nope,
            d_rope,
            grad_q.stride(0),
            grad_q.stride(2),
            grad_q.stride(1),
            grad_k.stride(0),
            grad_k.stride(2),
            grad_k.stride(1),
            scs_b,
            cos.stride(1),
            sp_b,
            position_ids.stride(1),
            d_q.stride(0),
            d_q.stride(1),
            d_q.stride(2),
            d_k.stride(0),
            d_k.stride(1),
            d_k.stride(2),
            beta,
            orig_max,
            ROPE_INTERLEAVE=rope_interleave,
            NEED_DQ=need_dq,
            NEED_DK=need_dk,
            BLOCK_NOPE=block_nope,
            BLOCK_HALF=block_half,
            H_BLK=h_blk,
            num_warps=4,
        )
        return (
            d_q if need_dq else None,
            d_k if need_dk else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_mistral4_mla_rope_scale(
    q_raw: torch.Tensor,
    kv_raw: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    llama_4_scaling_beta: float,
    original_max_position_embeddings: int | float,
    rope_interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused MLA RoPE + Llama-4 log query scale + contiguous ``[B, H, S, D]`` Q/K/V assembly on CUDA."""
    if not (
        fused_mla_rope_enabled()
        and q_raw.is_cuda
        and kv_raw.is_cuda
        and k_rot.is_cuda
        and q_raw.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and qk_rope_head_dim > 0
        and qk_rope_head_dim % 2 == 0
        and q_raw.shape[0] * q_raw.shape[1] > 0
        and math.isfinite(float(llama_4_scaling_beta))
        and float(original_max_position_embeddings) > 0.0
    ):
        raise RuntimeError("fused_mistral4_mla_rope_scale called on unsupported inputs")
    return _FusedMistral4MLARoPEScale.apply(
        q_raw,
        kv_raw,
        k_rot,
        cos,
        sin,
        position_ids,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        float(llama_4_scaling_beta),
        float(original_max_position_embeddings),
        bool(rope_interleave),
    )


def fused_mistral4_cp_rope_scale(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    llama_4_scaling_beta: float,
    original_max_position_embeddings: int | float,
    rope_interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MLA RoPE + Llama-4 log query scale for ``Mistral4UlyssesAttention`` (``[B, S, H, D]`` layout)."""
    return _FusedMistral4CPRoPEScale.apply(
        q,
        k,
        cos,
        sin,
        position_ids,
        qk_nope_head_dim,
        qk_rope_head_dim,
        float(llama_4_scaling_beta),
        float(original_max_position_embeddings),
        bool(rope_interleave),
    )


# =============================================================================
# 3. Deterministic Llama-Mode RMSNorm, Add + RMSNorm, and MLA KV Split + Norm
# =============================================================================


@triton.jit(do_not_specialize=["n_rows"])
def _mistral_rms_fwd_kernel(x_ptr, w_ptr, out_ptr, rstd_ptr, n_rows, width, sx, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x_raw = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0)
    x_f32 = x_raw.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x_f32 * x_f32, axis=0) / width + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    y = (x_f32 * rstd).to(x_raw.dtype) * w
    tl.store(out_ptr + row * width + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _mistral_rms_bwd_dx_only_kernel(x_ptr, w_ptr, rstd_ptr, do_ptr, dx_ptr, n_rows, width, sx, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x_f32 = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(do_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    m = do * w_f32
    dot = tl.sum(m * x_f32, axis=0) / width
    dx = rstd * (m - x_f32 * (rstd * rstd * dot))
    tl.store(dx_ptr + row * width + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _mistral_rms_bwd_stage1_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    do_ptr,
    dx_ptr,
    dw_part_ptr,
    n_rows,
    width,
    sx,
    n_groups,
    NEED_DX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    gid = tl.program_id(0).to(tl.int64)
    rows_per = tl.cdiv(n_rows, n_groups)
    r_start = gid * rows_per
    r_end = tl.minimum(r_start + rows_per, n_rows)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(r_start, r_end):
        x_raw = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0)
        x_f32 = x_raw.to(tl.float32)
        do = tl.load(do_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_norm = (x_f32 * rstd).to(x_raw.dtype).to(tl.float32)
        dw_acc += do * x_norm
        if NEED_DX:
            m = do * w_f32
            dot = tl.sum(m * x_f32, axis=0) / width
            dx = rstd * (m - x_f32 * (rstd * rstd * dot))
            tl.store(dx_ptr + row * width + cols, dx, mask=mask)
    tl.store(dw_part_ptr + gid * width + cols, dw_acc, mask=mask)


class _FusedMistralRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        x2d = x.reshape(-1, shape[-1]) if x.stride(-1) == 1 else x.contiguous().reshape(-1, shape[-1])
        n_rows, width = x2d.shape
        block = triton.next_power_of_2(width)
        nw = 2 if block <= 256 else (4 if block <= 1024 else 8)
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            _mistral_rms_fwd_kernel[(n_rows,)](
                x2d, weight, out, rstd, n_rows, width, x2d.stride(0), eps, BLOCK=block, num_warps=nw
            )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        need_x, need_w, _ = ctx.needs_input_grad
        n_rows, width = x2d.shape
        if n_rows == 0:
            dx = torch.empty(ctx.shape, device=x2d.device, dtype=x2d.dtype) if need_x else None
            dw = torch.zeros_like(weight) if need_w else None
            return dx, dw, None
        block = triton.next_power_of_2(width)
        nw = 2 if block <= 256 else (4 if block <= 1024 else 8)
        do2d = grad_out.contiguous().view(n_rows, width)
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype) if need_x else None
        if need_w:
            n_groups = min(n_rows, 64)
            dw_part = torch.empty((n_groups, width), device=x2d.device, dtype=torch.float32)
            _mistral_rms_bwd_stage1_kernel[(n_groups,)](
                x2d,
                weight,
                rstd,
                do2d,
                dx if dx is not None else x2d,
                dw_part,
                n_rows,
                width,
                x2d.stride(0),
                n_groups,
                NEED_DX=need_x,
                BLOCK=block,
                num_warps=nw,
            )
            dw = dw_part.sum(dim=0).to(weight.dtype)
        else:
            dw = None
            if need_x:
                _mistral_rms_bwd_dx_only_kernel[(n_rows,)](
                    x2d, weight, rstd, do2d, dx, n_rows, width, x2d.stride(0), BLOCK=block, num_warps=nw
                )
        return dx.view(ctx.shape) if dx is not None else None, dw, None


@triton.jit(do_not_specialize=["n_rows"])
def _mistral_add_rms_fwd_kernel(
    r_ptr, x_ptr, w_ptr, res_out_ptr, norm_out_ptr, rstd_ptr, n_rows, width, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    r = tl.load(r_ptr + row * width + cols, mask=mask, other=0.0)
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0)
    s_raw = r + x
    tl.store(res_out_ptr + row * width + cols, s_raw, mask=mask)
    s_f32 = s_raw.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(s_f32 * s_f32, axis=0) / width + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    y = (s_f32 * rstd).to(s_raw.dtype) * w
    tl.store(norm_out_ptr + row * width + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _mistral_add_rms_bwd_dx_only_kernel(
    res_ptr, w_ptr, rstd_ptr, d_res_ptr, d_norm_ptr, d_in_ptr, n_rows, width, HAS_DR: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    s_f32 = tl.load(res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dn = tl.load(d_norm_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    m = dn * w_f32
    dot = tl.sum(m * s_f32, axis=0) / width
    dx = rstd * (m - s_f32 * (rstd * rstd * dot))
    if HAS_DR:
        dr = tl.load(d_res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        dx = dx + dr
    tl.store(d_in_ptr + row * width + cols, dx, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _mistral_add_rms_bwd_stage1_kernel(
    res_ptr,
    w_ptr,
    rstd_ptr,
    d_res_ptr,
    d_norm_ptr,
    d_in_ptr,
    dw_part_ptr,
    n_rows,
    width,
    n_groups,
    NEED_DX: tl.constexpr,
    HAS_DR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    gid = tl.program_id(0).to(tl.int64)
    rows_per = tl.cdiv(n_rows, n_groups)
    r_start = gid * rows_per
    r_end = tl.minimum(r_start + rows_per, n_rows)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    w_f32 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(r_start, r_end):
        s_raw = tl.load(res_ptr + row * width + cols, mask=mask, other=0.0)
        s_f32 = s_raw.to(tl.float32)
        dn = tl.load(d_norm_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        s_norm = (s_f32 * rstd).to(s_raw.dtype).to(tl.float32)
        dw_acc += dn * s_norm
        if NEED_DX:
            m = dn * w_f32
            dot = tl.sum(m * s_f32, axis=0) / width
            dx = rstd * (m - s_f32 * (rstd * rstd * dot))
            if HAS_DR:
                dr = tl.load(d_res_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
                dx = dx + dr
            tl.store(d_in_ptr + row * width + cols, dx, mask=mask)
    tl.store(dw_part_ptr + gid * width + cols, dw_acc, mask=mask)


class _FusedMistralAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float):
        shape = x.shape
        r2d = residual.contiguous().reshape(-1, shape[-1])
        x2d = x.contiguous().reshape(-1, shape[-1])
        n_rows, width = x2d.shape
        block = triton.next_power_of_2(width)
        nw = 2 if block <= 256 else (4 if block <= 1024 else 8)
        res_out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        norm_out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            _mistral_add_rms_fwd_kernel[(n_rows,)](
                r2d, x2d, weight, res_out, norm_out, rstd, n_rows, width, eps, BLOCK=block, num_warps=nw
            )
        ctx.save_for_backward(res_out, weight, rstd)
        ctx.shape = shape
        return res_out.view(shape), norm_out.view(shape)

    @staticmethod
    def backward(ctx, d_res: torch.Tensor | None, d_norm: torch.Tensor | None):
        res_out, weight, rstd = ctx.saved_tensors
        need_r, need_x, need_w, _ = ctx.needs_input_grad
        need_in = need_r or need_x
        n_rows, width = res_out.shape
        if n_rows == 0:
            d_in_v = torch.empty(ctx.shape, device=res_out.device, dtype=res_out.dtype) if need_in else None
            dw = torch.zeros_like(weight) if need_w else None
            return d_in_v if need_r else None, d_in_v if need_x else None, dw, None
        if d_norm is None:
            dw = torch.zeros_like(weight) if need_w else None
            d_in_v = d_res if (need_in and d_res is not None) else None
            return d_in_v if need_r else None, d_in_v if need_x else None, dw, None
        block = triton.next_power_of_2(width)
        nw = 2 if block <= 256 else (4 if block <= 1024 else 8)
        dn2d = d_norm.contiguous().view(n_rows, width)
        has_dr = d_res is not None
        dr2d = d_res.contiguous().view(n_rows, width) if has_dr else dn2d
        d_in = torch.empty((n_rows, width), device=res_out.device, dtype=res_out.dtype) if need_in else None
        if need_w:
            n_groups = min(n_rows, 64)
            dw_part = torch.empty((n_groups, width), device=res_out.device, dtype=torch.float32)
            _mistral_add_rms_bwd_stage1_kernel[(n_groups,)](
                res_out,
                weight,
                rstd,
                dr2d,
                dn2d,
                d_in if d_in is not None else res_out,
                dw_part,
                n_rows,
                width,
                n_groups,
                NEED_DX=need_in,
                HAS_DR=has_dr,
                BLOCK=block,
                num_warps=nw,
            )
            dw = dw_part.sum(dim=0).to(weight.dtype)
        else:
            dw = None
            if need_in:
                _mistral_add_rms_bwd_dx_only_kernel[(n_rows,)](
                    res_out, weight, rstd, dr2d, dn2d, d_in, n_rows, width, HAS_DR=has_dr, BLOCK=block, num_warps=nw
                )
        d_in_v = d_in.view(ctx.shape) if d_in is not None else None
        return d_in_v if need_r else None, d_in_v if need_x else None, dw, None


@triton.jit(do_not_specialize=["n_rows"])
def _mla_kv_split_norm_bwd_dx_only_kernel(
    ckv_ptr,
    w_ptr,
    rstd_ptr,
    dkp_ptr,
    dkr_ptr,
    dckv_ptr,
    n_rows,
    kv_rank,
    rope_dim,
    total_dim,
    HAS_DKP: tl.constexpr,
    HAS_DKR: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    base = row * total_dim
    kcols = tl.arange(0, BLOCK_KV)
    kmask = kcols < kv_rank
    if HAS_DKP:
        x_f32 = tl.load(ckv_ptr + base + kcols, mask=kmask, other=0.0).to(tl.float32)
        w_f32 = tl.load(w_ptr + kcols, mask=kmask, other=0.0).to(tl.float32)
        do = tl.load(dkp_ptr + row * kv_rank + kcols, mask=kmask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        m = do * w_f32
        dot = tl.sum(m * x_f32, axis=0) / kv_rank
        dx = rstd * (m - x_f32 * (rstd * rstd * dot))
    else:
        dx = tl.zeros((BLOCK_KV,), dtype=tl.float32)
    tl.store(dckv_ptr + base + kcols, dx, mask=kmask)
    rcols = tl.arange(0, BLOCK_ROPE)
    rmask = rcols < rope_dim
    if HAS_DKR:
        dkr = tl.load(dkr_ptr + row * rope_dim + rcols, mask=rmask, other=0.0)
    else:
        dkr = tl.zeros((BLOCK_ROPE,), dtype=tl.float32)
    tl.store(dckv_ptr + base + kv_rank + rcols, dkr, mask=rmask)


@triton.jit(do_not_specialize=["n_rows"])
def _mla_kv_split_norm_bwd_stage1_kernel(
    ckv_ptr,
    w_ptr,
    rstd_ptr,
    dkp_ptr,
    dkr_ptr,
    dckv_ptr,
    dw_part_ptr,
    n_rows,
    kv_rank,
    rope_dim,
    total_dim,
    n_groups,
    NEED_DX: tl.constexpr,
    HAS_DKP: tl.constexpr,
    HAS_DKR: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_ROPE: tl.constexpr,
):
    gid = tl.program_id(0).to(tl.int64)
    rows_per = tl.cdiv(n_rows, n_groups)
    r_start = gid * rows_per
    r_end = tl.minimum(r_start + rows_per, n_rows)
    kcols = tl.arange(0, BLOCK_KV)
    kmask = kcols < kv_rank
    rcols = tl.arange(0, BLOCK_ROPE)
    rmask = rcols < rope_dim
    w_f32 = tl.load(w_ptr + kcols, mask=kmask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_KV,), dtype=tl.float32)
    for row in range(r_start, r_end):
        base = row * total_dim
        if HAS_DKP:
            x_raw = tl.load(ckv_ptr + base + kcols, mask=kmask, other=0.0)
            x_f32 = x_raw.to(tl.float32)
            do = tl.load(dkp_ptr + row * kv_rank + kcols, mask=kmask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_norm = (x_f32 * rstd).to(x_raw.dtype).to(tl.float32)
            dw_acc += do * x_norm
            if NEED_DX:
                m = do * w_f32
                dot = tl.sum(m * x_f32, axis=0) / kv_rank
                dx = rstd * (m - x_f32 * (rstd * rstd * dot))
                tl.store(dckv_ptr + base + kcols, dx, mask=kmask)
        elif NEED_DX:
            tl.store(dckv_ptr + base + kcols, tl.zeros((BLOCK_KV,), dtype=tl.float32), mask=kmask)
        if NEED_DX:
            if HAS_DKR:
                dkr = tl.load(dkr_ptr + row * rope_dim + rcols, mask=rmask, other=0.0)
            else:
                dkr = tl.zeros((BLOCK_ROPE,), dtype=tl.float32)
            tl.store(dckv_ptr + base + kv_rank + rcols, dkr, mask=rmask)
    tl.store(dw_part_ptr + gid * kv_rank + kcols, dw_acc, mask=kmask)


class _FusedMLAKVSplitNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, compressed_kv: torch.Tensor, weight: torch.Tensor, eps: float, kv_lora_rank: int):
        shape = compressed_kv.shape
        total_dim = shape[-1]
        rope_dim = total_dim - kv_lora_rank
        ckv2d = compressed_kv.contiguous().reshape(-1, total_dim)
        n_rows = ckv2d.shape[0]
        block_kv = triton.next_power_of_2(kv_lora_rank)
        nw = 2 if block_kv <= 256 else 4
        k_pass = torch.empty((n_rows, kv_lora_rank), device=compressed_kv.device, dtype=compressed_kv.dtype)
        rstd = torch.empty((n_rows,), device=compressed_kv.device, dtype=torch.float32)
        if n_rows > 0:
            _mistral_rms_fwd_kernel[(n_rows,)](
                ckv2d, weight, k_pass, rstd, n_rows, kv_lora_rank, total_dim, eps, BLOCK=block_kv, num_warps=nw
            )
        k_rot = ckv2d[:, kv_lora_rank:]
        ctx.save_for_backward(ckv2d, weight, rstd)
        ctx.shape = shape
        ctx.kv_lora_rank = kv_lora_rank
        ctx.rope_dim = rope_dim
        return k_pass.view(*shape[:-1], kv_lora_rank), k_rot.view(*shape[:-1], rope_dim)

    @staticmethod
    def backward(ctx, d_k_pass: torch.Tensor | None, d_k_rot: torch.Tensor | None):
        ckv2d, weight, rstd = ctx.saved_tensors
        need_ckv, need_w, _, _ = ctx.needs_input_grad
        n_rows, total_dim = ckv2d.shape
        kv_rank = ctx.kv_lora_rank
        rope_dim = ctx.rope_dim
        if n_rows == 0:
            d_ckv = torch.empty(ctx.shape, device=ckv2d.device, dtype=ckv2d.dtype) if need_ckv else None
            dw = torch.zeros_like(weight) if need_w else None
            return d_ckv, dw, None, None
        block_kv = triton.next_power_of_2(kv_rank)
        block_rope = triton.next_power_of_2(rope_dim)
        nw = 2 if block_kv <= 256 else 4
        has_dkp = d_k_pass is not None
        has_dkr = d_k_rot is not None
        dkp2d = d_k_pass.contiguous().view(n_rows, kv_rank) if has_dkp else ckv2d
        dkr2d = d_k_rot.contiguous().view(n_rows, rope_dim) if has_dkr else ckv2d
        d_ckv = torch.empty((n_rows, total_dim), device=ckv2d.device, dtype=ckv2d.dtype) if need_ckv else None
        if need_w:
            n_groups = min(n_rows, 64)
            dw_part = torch.empty((n_groups, kv_rank), device=ckv2d.device, dtype=torch.float32)
            _mla_kv_split_norm_bwd_stage1_kernel[(n_groups,)](
                ckv2d,
                weight,
                rstd,
                dkp2d,
                dkr2d,
                d_ckv if d_ckv is not None else ckv2d,
                dw_part,
                n_rows,
                kv_rank,
                rope_dim,
                total_dim,
                n_groups,
                NEED_DX=need_ckv,
                HAS_DKP=has_dkp,
                HAS_DKR=has_dkr,
                BLOCK_KV=block_kv,
                BLOCK_ROPE=block_rope,
                num_warps=nw,
            )
            dw = dw_part.sum(dim=0).to(weight.dtype)
        else:
            dw = None
            if need_ckv:
                _mla_kv_split_norm_bwd_dx_only_kernel[(n_rows,)](
                    ckv2d,
                    weight,
                    rstd,
                    dkp2d,
                    dkr2d,
                    d_ckv,
                    n_rows,
                    kv_rank,
                    rope_dim,
                    total_dim,
                    HAS_DKP=has_dkp,
                    HAS_DKR=has_dkr,
                    BLOCK_KV=block_kv,
                    BLOCK_ROPE=block_rope,
                    num_warps=nw,
                )
        return d_ckv.view(ctx.shape) if d_ckv is not None else None, dw, None, None


def fused_mistral_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Deterministic Llama-mode Triton RMSNorm matching ``Mistral4RMSNorm`` and ``Ministral3RMSNorm``."""
    return _FusedMistralRMSNorm.apply(x, weight, float(eps))


def fused_mistral_add_rms_norm(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual addition ``residual + x`` followed by deterministic Llama-mode Triton RMSNorm."""
    return _FusedMistralAddRMSNorm.apply(residual, x, weight, float(eps))


def fused_mistral4_mla_kv_split_norm(
    compressed_kv: torch.Tensor, weight: torch.Tensor, eps: float, kv_lora_rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``torch.split(compressed_kv, [kv_lora_rank, rope_dim])`` + ``kv_a_layernorm`` with fused backward."""
    return _FusedMLAKVSplitNorm.apply(compressed_kv, weight, float(eps), int(kv_lora_rank))


# =============================================================================
# 4. Deterministic Ministral 3 GQA RoPE + Llama-4 Log Query Scale + Transpose
# =============================================================================


@triton.jit(do_not_specialize=["B", "S", "Hq", "Hkv"])
def _ministral3_rope_scale_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    qo_ptr,
    ko_ptr,
    B,
    S,
    Hq,
    Hkv,
    HALF,
    sq_b,
    sq_s,
    sq_h,
    sk_b,
    sk_s,
    sk_h,
    sc_b,
    sc_s,
    ss_b,
    ss_s,
    sp_b,
    sp_s,
    sqo_b,
    sqo_h,
    sqo_s,
    sko_b,
    sko_h,
    sko_s,
    beta,
    orig_max,
    APPLY_SCALE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tok // S
    s = tok - b * S
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF
    c0 = tl.load(cos_ptr + b * sc_b + s * sc_s + offs, mask=mask, other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + b * sc_b + s * sc_s + HALF + offs, mask=mask, other=0.0).to(tl.float32)
    s0 = tl.load(sin_ptr + b * ss_b + s * ss_s + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + b * ss_b + s * ss_s + HALF + offs, mask=mask, other=0.0).to(tl.float32)
    if h < Hq:
        qbase = q_ptr + b * sq_b + s * sq_s + h * sq_h
        q0_raw = tl.load(qbase + offs, mask=mask, other=0.0)
        q1_raw = tl.load(qbase + HALF + offs, mask=mask, other=0.0)
        q0 = q0_raw.to(tl.float32)
        q1 = q1_raw.to(tl.float32)
        rq0 = q0 * c0 - q1 * s0
        rq1 = q1 * c1 + q0 * s1
        if APPLY_SCALE:
            pos = tl.load(pos_ptr + b * sp_b + s * sp_s).to(tl.float32)
            sc = (1.0 + beta * tl.log(1.0 + tl.floor(pos / orig_max))).to(q0_raw.dtype).to(tl.float32)
            rq0 = rq0 * sc
            rq1 = rq1 * sc
        qobase = qo_ptr + b * sqo_b + h * sqo_h + s * sqo_s
        tl.store(qobase + offs, rq0, mask=mask)
        tl.store(qobase + HALF + offs, rq1, mask=mask)
    else:
        hk = h - Hq
        kbase = k_ptr + b * sk_b + s * sk_s + hk * sk_h
        k0 = tl.load(kbase + offs, mask=mask, other=0.0).to(tl.float32)
        k1 = tl.load(kbase + HALF + offs, mask=mask, other=0.0).to(tl.float32)
        rk0 = k0 * c0 - k1 * s0
        rk1 = k1 * c1 + k0 * s1
        kobase = ko_ptr + b * sko_b + hk * sko_h + s * sko_s
        tl.store(kobase + offs, rk0, mask=mask)
        tl.store(kobase + HALF + offs, rk1, mask=mask)


@triton.jit(do_not_specialize=["B", "S", "Hq", "Hkv"])
def _ministral3_rope_scale_bwd_kernel(
    dqo_ptr,
    dko_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_ptr,
    dk_ptr,
    B,
    S,
    Hq,
    Hkv,
    HALF,
    sdqo_b,
    sdqo_h,
    sdqo_s,
    sdko_b,
    sdko_h,
    sdko_s,
    sc_b,
    sc_s,
    ss_b,
    ss_s,
    sp_b,
    sp_s,
    sdq_b,
    sdq_s,
    sdq_h,
    sdk_b,
    sdk_s,
    sdk_h,
    beta,
    orig_max,
    APPLY_SCALE: tl.constexpr,
    NEED_DQ: tl.constexpr,
    NEED_DK: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tok // S
    s = tok - b * S
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF
    c0 = tl.load(cos_ptr + b * sc_b + s * sc_s + offs, mask=mask, other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + b * sc_b + s * sc_s + HALF + offs, mask=mask, other=0.0).to(tl.float32)
    s0 = tl.load(sin_ptr + b * ss_b + s * ss_s + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + b * ss_b + s * ss_s + HALF + offs, mask=mask, other=0.0).to(tl.float32)
    if h < Hq:
        if NEED_DQ:
            qobase = dqo_ptr + b * sdqo_b + h * sdqo_h + s * sdqo_s
            g0_raw = tl.load(qobase + offs, mask=mask, other=0.0)
            g1_raw = tl.load(qobase + HALF + offs, mask=mask, other=0.0)
            g0 = g0_raw.to(tl.float32)
            g1 = g1_raw.to(tl.float32)
            if APPLY_SCALE:
                pos = tl.load(pos_ptr + b * sp_b + s * sp_s).to(tl.float32)
                sc = (1.0 + beta * tl.log(1.0 + tl.floor(pos / orig_max))).to(g0_raw.dtype).to(tl.float32)
                g0 = g0 * sc
                g1 = g1 * sc
            dq0 = g0 * c0 + g1 * s1
            dq1 = g1 * c1 - g0 * s0
            qbase = dq_ptr + b * sdq_b + s * sdq_s + h * sdq_h
            tl.store(qbase + offs, dq0, mask=mask)
            tl.store(qbase + HALF + offs, dq1, mask=mask)
    else:
        if NEED_DK:
            hk = h - Hq
            kobase = dko_ptr + b * sdko_b + hk * sdko_h + s * sdko_s
            g0 = tl.load(kobase + offs, mask=mask, other=0.0).to(tl.float32)
            g1 = tl.load(kobase + HALF + offs, mask=mask, other=0.0).to(tl.float32)
            dk0 = g0 * c0 + g1 * s1
            dk1 = g1 * c1 - g0 * s0
            kbase = dk_ptr + b * sdk_b + s * sdk_s + hk * sdk_h
            tl.store(kbase + offs, dk0, mask=mask)
            tl.store(kbase + HALF + offs, dk1, mask=mask)


class _FusedMinistral3RoPEScale(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None,
        beta: float,
        orig_max: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq, hq, head_dim = q_raw.shape
        hkv = k_raw.shape[2]
        half = head_dim // 2
        if q_raw.stride(-1) != 1:
            q_raw = q_raw.contiguous()
        if k_raw.stride(-1) != 1:
            k_raw = k_raw.contiguous()
        if cos.stride(-1) != 1:
            cos = cos.contiguous()
        if sin.stride(-1) != 1:
            sin = sin.contiguous()
        qo = torch.empty((batch, hq, seq, head_dim), device=q_raw.device, dtype=q_raw.dtype)
        ko = torch.empty((batch, hkv, seq, head_dim), device=k_raw.device, dtype=k_raw.dtype)
        apply_scale = beta != 0.0 and position_ids is not None and orig_max > 0.0
        pos_saved = position_ids if apply_scale else torch.empty(0, device=q_raw.device, dtype=torch.long)
        if batch * seq > 0:
            sc_b = cos.stride(0) if cos.shape[0] > 1 else 0
            ss_b = sin.stride(0) if sin.shape[0] > 1 else 0
            sp_b = position_ids.stride(0) if (apply_scale and position_ids.shape[0] > 1) else 0
            sp_s = position_ids.stride(1) if apply_scale else 0
            pos_arg = position_ids if apply_scale else cos
            block_half = triton.next_power_of_2(half)
            nw = 2 if block_half <= 64 else 4
            _ministral3_rope_scale_fwd_kernel[(batch * seq, hq + hkv)](
                q_raw,
                k_raw,
                cos,
                sin,
                pos_arg,
                qo,
                ko,
                batch,
                seq,
                hq,
                hkv,
                half,
                q_raw.stride(0),
                q_raw.stride(1),
                q_raw.stride(2),
                k_raw.stride(0),
                k_raw.stride(1),
                k_raw.stride(2),
                sc_b,
                cos.stride(1),
                ss_b,
                sin.stride(1),
                sp_b,
                sp_s,
                qo.stride(0),
                qo.stride(1),
                qo.stride(2),
                ko.stride(0),
                ko.stride(1),
                ko.stride(2),
                beta,
                orig_max,
                APPLY_SCALE=apply_scale,
                BLOCK_HALF=block_half,
                num_warps=nw,
            )
        ctx.save_for_backward(cos, sin, pos_saved)
        ctx.meta = (batch, seq, hq, hkv, head_dim, beta, orig_max, apply_scale)
        return qo, ko

    @staticmethod
    def backward(ctx, dqo: torch.Tensor | None, dko: torch.Tensor | None):
        cos, sin, pos_saved = ctx.saved_tensors
        batch, seq, hq, hkv, head_dim, beta, orig_max, apply_scale = ctx.meta
        need_dq = ctx.needs_input_grad[0] and dqo is not None
        need_dk = ctx.needs_input_grad[1] and dko is not None
        if not (need_dq or need_dk):
            return None, None, None, None, None, None, None
        half = head_dim // 2
        dq = torch.empty((batch, seq, hq, head_dim), device=cos.device, dtype=dqo.dtype) if need_dq else None
        dk = torch.empty((batch, seq, hkv, head_dim), device=cos.device, dtype=dko.dtype) if need_dk else None
        if batch * seq > 0:
            dqo_c = dqo.contiguous() if need_dq else dko.contiguous()
            dko_c = dko.contiguous() if need_dk else dqo_c
            sc_b = cos.stride(0) if cos.shape[0] > 1 else 0
            ss_b = sin.stride(0) if sin.shape[0] > 1 else 0
            sp_b = pos_saved.stride(0) if (apply_scale and pos_saved.shape[0] > 1) else 0
            sp_s = pos_saved.stride(1) if apply_scale else 0
            pos_arg = pos_saved if apply_scale else cos
            block_half = triton.next_power_of_2(half)
            nw = 2 if block_half <= 64 else 4
            _ministral3_rope_scale_bwd_kernel[(batch * seq, hq + hkv)](
                dqo_c,
                dko_c,
                cos,
                sin,
                pos_arg,
                dq if dq is not None else dqo_c,
                dk if dk is not None else dko_c,
                batch,
                seq,
                hq,
                hkv,
                half,
                dqo_c.stride(0),
                dqo_c.stride(1),
                dqo_c.stride(2),
                dko_c.stride(0),
                dko_c.stride(1),
                dko_c.stride(2),
                sc_b,
                cos.stride(1),
                ss_b,
                sin.stride(1),
                sp_b,
                sp_s,
                dq.stride(0) if dq is not None else 0,
                dq.stride(1) if dq is not None else 0,
                dq.stride(2) if dq is not None else 0,
                dk.stride(0) if dk is not None else 0,
                dk.stride(1) if dk is not None else 0,
                dk.stride(2) if dk is not None else 0,
                beta,
                orig_max,
                APPLY_SCALE=apply_scale,
                NEED_DQ=need_dq,
                NEED_DK=need_dk,
                BLOCK_HALF=block_half,
                num_warps=nw,
            )
        return dq, dk, None, None, None, None, None


def fused_ministral3_rope_scale(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None,
    *,
    llama_4_scaling_beta: float | None,
    original_max_position_embeddings: int | float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GQA rotate-half RoPE + Llama-4 log query scale + ``[B, S, H, D] -> [B, H, S, D]`` transpose."""
    beta = 0.0 if llama_4_scaling_beta is None else float(llama_4_scaling_beta)
    orig_max = 0.0 if original_max_position_embeddings is None else float(original_max_position_embeddings)
    return _FusedMinistral3RoPEScale.apply(q_raw, k_raw, cos, sin, position_ids, beta, orig_max)
