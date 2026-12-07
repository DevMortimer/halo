"""Fused Triton kernels and PEFT LoRA fast path for Inkling 2 and Inkling-2-Mini:
block/message attention residuals, chunked softcapped FLCE, loop message gate,
causal short convolutions, and SAC-safe fused PEFT LoRA."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import (
    inkling2_fused_attn_res_enabled,
    inkling2_fused_head_enabled,
    inkling2_fused_message_gate_enabled,
    inkling2_fused_short_conv_enabled,
)
from halo.kernels.active_token_flce import resolve_active_token_slice, zero_loss_with_grad
from halo.kernels.fused_lora import install_fused_peft_lora as _unified_install_fused_peft_lora
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_FUSED_ATTN_RES_ENABLED = inkling2_fused_attn_res_enabled()
_FUSED_HEAD_ENABLED = inkling2_fused_head_enabled()
_FUSED_MESSAGE_GATE_ENABLED = inkling2_fused_message_gate_enabled()
_FUSED_SHORT_CONV_ENABLED = inkling2_fused_short_conv_enabled()
_FLCE_TARGET_LOGIT_BYTES = 256 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_SMALL = 2 * 1024 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_LARGE = 4 * 1024 * 1024 * 1024
_LARGE_GPU_VRAM_BYTES = 24 * 1024 * 1024 * 1024


def _flce_logit_budget_bytes(device: torch.device | None = None) -> int:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return _FLCE_TARGET_LOGIT_BYTES
    total = int(torch.cuda.get_device_properties(device).total_memory)
    avail = max(0, total - int(torch.cuda.memory_allocated(device)))
    reserve, cap = (
        (max(2 * 1024**3, total // 8), _FLCE_MAX_LOGIT_BYTES_LARGE)
        if total >= _LARGE_GPU_VRAM_BYTES
        else (max(1 * 1024**3, total // 4), _FLCE_MAX_LOGIT_BYTES_SMALL)
    )
    return max(_FLCE_TARGET_LOGIT_BYTES, min(cap, (avail - reserve) // 2))


def _flce_chunk_size(num_tokens: int, vocab_size: int, elem_bytes: int, device: torch.device | None = None) -> int:
    raw = _flce_logit_budget_bytes(device) // max(vocab_size * max(elem_bytes, 1), 1)
    aligned = (raw // 128) * 128
    max_rows = max(1, aligned if aligned >= 128 else max(64, (raw // 64) * 64))
    if num_tokens <= max_rows:
        return max(1, num_tokens)
    num_chunks = (num_tokens + max_rows - 1) // max_rows
    balanced = ((num_tokens + num_chunks - 1) // num_chunks + 127) // 128 * 128
    return min(num_tokens, max(1, min(max_rows, balanced)))


def fused_attn_res_enabled() -> bool:
    return _FUSED_ATTN_RES_ENABLED


def fused_head_enabled() -> bool:
    return _FUSED_HEAD_ENABLED


def fused_message_gate_enabled() -> bool:
    return _FUSED_MESSAGE_GATE_ENABLED


def fused_short_conv_enabled() -> bool:
    return _FUSED_SHORT_CONV_ENABLED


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
    block = 1024
    _scale_fp32_kernel[((n + block - 1) // block,)](xc, sc, out, n, BLOCK=block)
    return out


def attention_residual_eager(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden_size = stacked.shape[-1]
    q = queries.float().view(-1, hidden_size)
    weights = (stacked @ q.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


@triton.jit
def _store_softmax_row(dot, scale, m_mask, scores_ptr, weights_ptr, base, m_offs):
    s = dot * scale
    s_masked = tl.where(m_mask, s, float("-inf"))
    s_max = tl.max(s_masked, axis=0)
    exp_s = tl.where(m_mask, tl.exp(s - s_max), 0.0)
    w = exp_s / tl.sum(exp_s, axis=0)
    tl.store(scores_ptr + base + m_offs, s, mask=m_mask)
    tl.store(weights_ptr + base + m_offs, w, mask=m_mask)


@triton.jit
def _attn_res_stats_weights_fwd(
    block_ptr,
    partial_ptr,
    q_ptr,
    rstd_ptr,
    scores_ptr,
    weights_ptr,
    K,
    M,
    H,
    stride_bn,
    stride_bm,
    stride_pn,
    inv_h,
    inv_sqrt_h,
    eps,
    Q: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    is_blk = m_offs < K
    is_part = m_offs == K

    sum_sq = tl.zeros((M_PAD,), dtype=tl.float32)
    dot0 = tl.zeros((M_PAD,), dtype=tl.float32)
    dot1 = tl.zeros((M_PAD,), dtype=tl.float32)
    dot2 = tl.zeros((M_PAD,), dtype=tl.float32)
    dot3 = tl.zeros((M_PAD,), dtype=tl.float32)

    blk_row = block_ptr + n * stride_bn
    part_row = partial_ptr + n * stride_pn

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x_blk = tl.load(
            blk_row + m_offs[:, None] * stride_bm + h_offs[None, :],
            mask=is_blk[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(part_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)

        sum_sq += tl.sum(x * x, axis=1)
        q0 = tl.load(q_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dot0 += tl.sum(x * q0[None, :], axis=1)
        if Q > 1:
            q1 = tl.load(q_ptr + H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dot1 += tl.sum(x * q1[None, :], axis=1)
        if Q > 2:
            q2 = tl.load(q_ptr + 2 * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dot2 += tl.sum(x * q2[None, :], axis=1)
        if Q > 3:
            q3 = tl.load(q_ptr + 3 * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dot3 += tl.sum(x * q3[None, :], axis=1)

    # tl.rsqrt is rsqrt.approx.f32 (a few ULP); the error compounds over the 3 loop passes and flips top-8 routes.
    rstd = tl.div_rn(1.0, tl.sqrt_rn(sum_sq * inv_h + eps))
    tl.store(rstd_ptr + n * M + m_offs, rstd, mask=m_mask)
    scale = rstd * inv_sqrt_h

    row_base = n * Q * M
    _store_softmax_row(dot0, scale, m_mask, scores_ptr, weights_ptr, row_base, m_offs)
    if Q > 1:
        _store_softmax_row(dot1, scale, m_mask, scores_ptr, weights_ptr, row_base + M, m_offs)
    if Q > 2:
        _store_softmax_row(dot2, scale, m_mask, scores_ptr, weights_ptr, row_base + 2 * M, m_offs)
    if Q > 3:
        _store_softmax_row(dot3, scale, m_mask, scores_ptr, weights_ptr, row_base + 3 * M, m_offs)


@triton.jit
def _attn_res_out_fwd(
    block_ptr,
    partial_ptr,
    rstd_ptr,
    weights_ptr,
    out_ptr,
    K,
    M,
    H,
    stride_bn,
    stride_bm,
    stride_pn,
    Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    out0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    out1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    out2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    out3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    blk_row = block_ptr + n * stride_bn
    rstd_base = rstd_ptr + n * M
    w_base = weights_ptr + n * Q * M

    for m in range(0, K):
        r = tl.load(rstd_base + m)
        v = tl.load(blk_row + m * stride_bm + h_offs, mask=h_mask, other=0.0).to(tl.float32) * r
        out0 += tl.load(w_base + m) * v
        if Q > 1:
            out1 += tl.load(w_base + M + m) * v
        if Q > 2:
            out2 += tl.load(w_base + 2 * M + m) * v
        if Q > 3:
            out3 += tl.load(w_base + 3 * M + m) * v

    r_p = tl.load(rstd_base + K)
    v_p = tl.load(partial_ptr + n * stride_pn + h_offs, mask=h_mask, other=0.0).to(tl.float32) * r_p
    out0 += tl.load(w_base + K) * v_p
    if Q > 1:
        out1 += tl.load(w_base + M + K) * v_p
    if Q > 2:
        out2 += tl.load(w_base + 2 * M + K) * v_p
    if Q > 3:
        out3 += tl.load(w_base + 3 * M + K) * v_p

    out_base = out_ptr + n * Q * H
    tl.store(out_base + h_offs, out0, mask=h_mask)
    if Q > 1:
        tl.store(out_base + H + h_offs, out1, mask=h_mask)
    if Q > 2:
        tl.store(out_base + 2 * H + h_offs, out2, mask=h_mask)
    if Q > 3:
        tl.store(out_base + 3 * H + h_offs, out3, mask=h_mask)


@triton.jit
def _bwd_softmax_row(dw_raw, rstd, m_mask, scores_ptr, weights_ptr, alpha_ptr, beta_ptr, base, m_offs, inv_sqrt_h):
    dw = dw_raw * rstd
    w = tl.load(weights_ptr + base + m_offs, mask=m_mask, other=0.0)
    s = tl.load(scores_ptr + base + m_offs, mask=m_mask, other=0.0)
    dot_w = tl.sum(tl.where(m_mask, w * dw, 0.0), axis=0)
    ds = w * (dw - dot_w)
    alpha = ds * inv_sqrt_h
    beta = alpha * rstd
    tl.store(alpha_ptr + base + m_offs, alpha, mask=m_mask)
    tl.store(beta_ptr + base + m_offs, beta, mask=m_mask)
    return w * dw + ds * s


@triton.jit
def _attn_res_bwd_prep(
    block_ptr,
    partial_ptr,
    dy_ptr,
    rstd_ptr,
    scores_ptr,
    weights_ptr,
    alpha_ptr,
    beta_ptr,
    c_ptr,
    K,
    M,
    H,
    stride_bn,
    stride_bm,
    stride_pn,
    inv_h,
    inv_sqrt_h,
    Q: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    is_blk = m_offs < K
    is_part = m_offs == K

    dw0 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw1 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw2 = tl.zeros((M_PAD,), dtype=tl.float32)
    dw3 = tl.zeros((M_PAD,), dtype=tl.float32)

    blk_row = block_ptr + n * stride_bn
    part_row = partial_ptr + n * stride_pn
    dy_base = dy_ptr + n * Q * H

    for h_start in range(0, H, BLOCK_H):
        h_offs = h_start + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        x_blk = tl.load(
            blk_row + m_offs[:, None] * stride_bm + h_offs[None, :],
            mask=is_blk[:, None] & h_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x_part = tl.load(part_row + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)

        dy0 = tl.load(dy_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dw0 += tl.sum(x * dy0[None, :], axis=1)
        if Q > 1:
            dy1 = tl.load(dy_base + H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dw1 += tl.sum(x * dy1[None, :], axis=1)
        if Q > 2:
            dy2 = tl.load(dy_base + 2 * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dw2 += tl.sum(x * dy2[None, :], axis=1)
        if Q > 3:
            dy3 = tl.load(dy_base + 3 * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            dw3 += tl.sum(x * dy3[None, :], axis=1)

    rstd = tl.load(rstd_ptr + n * M + m_offs, mask=m_mask, other=0.0)
    row_base = n * Q * M
    c_num = _bwd_softmax_row(
        dw0, rstd, m_mask, scores_ptr, weights_ptr, alpha_ptr, beta_ptr, row_base, m_offs, inv_sqrt_h
    )
    if Q > 1:
        c_num += _bwd_softmax_row(
            dw1, rstd, m_mask, scores_ptr, weights_ptr, alpha_ptr, beta_ptr, row_base + M, m_offs, inv_sqrt_h
        )
    if Q > 2:
        c_num += _bwd_softmax_row(
            dw2, rstd, m_mask, scores_ptr, weights_ptr, alpha_ptr, beta_ptr, row_base + 2 * M, m_offs, inv_sqrt_h
        )
    if Q > 3:
        c_num += _bwd_softmax_row(
            dw3, rstd, m_mask, scores_ptr, weights_ptr, alpha_ptr, beta_ptr, row_base + 3 * M, m_offs, inv_sqrt_h
        )

    c = (rstd * rstd * inv_h) * c_num
    tl.store(c_ptr + n * M + m_offs, c, mask=m_mask)


@triton.jit
def _attn_res_bwd_dx_dq(
    block_ptr,
    partial_ptr,
    q_ptr,
    dy_ptr,
    rstd_ptr,
    weights_ptr,
    alpha_ptr,
    beta_ptr,
    c_ptr,
    db_ptr,
    dp_ptr,
    dq_partial_ptr,
    N,
    K,
    M,
    H,
    rows_per_group,
    stride_bn,
    stride_bm,
    stride_pn,
    stride_dbn,
    stride_dbm,
    stride_dpn,
    Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEED_DB: tl.constexpr,
    NEED_DP: tl.constexpr,
    NEED_DQ: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    h_offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    n_start = g * rows_per_group
    n_end = tl.minimum(n_start + rows_per_group, N)

    q0 = tl.load(q_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    q1 = tl.load(q_ptr + H + h_offs, mask=h_mask, other=0.0).to(tl.float32) if Q > 1 else q0
    q2 = tl.load(q_ptr + 2 * H + h_offs, mask=h_mask, other=0.0).to(tl.float32) if Q > 2 else q0
    q3 = tl.load(q_ptr + 3 * H + h_offs, mask=h_mask, other=0.0).to(tl.float32) if Q > 3 else q0

    dq0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for n in range(n_start, n_end):
        dy_base = dy_ptr + n * Q * H
        dy0 = tl.load(dy_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_base + H + h_offs, mask=h_mask, other=0.0).to(tl.float32) if Q > 1 else dy0
        dy2 = tl.load(dy_base + 2 * H + h_offs, mask=h_mask, other=0.0).to(tl.float32) if Q > 2 else dy0
        dy3 = tl.load(dy_base + 3 * H + h_offs, mask=h_mask, other=0.0).to(tl.float32) if Q > 3 else dy0

        blk_row = block_ptr + n * stride_bn
        db_row = db_ptr + n * stride_dbn
        rstd_base = rstd_ptr + n * M
        c_base = c_ptr + n * M
        w_base = weights_ptr + n * Q * M
        a_base = alpha_ptr + n * Q * M
        b_base = beta_ptr + n * Q * M

        for m in range(0, K):
            x = tl.load(blk_row + m * stride_bm + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            if NEED_DB:
                r = tl.load(rstd_base + m)
                cv = tl.load(c_base + m)
                dv = tl.load(w_base + m) * dy0 + tl.load(a_base + m) * q0
                if Q > 1:
                    dv += tl.load(w_base + M + m) * dy1 + tl.load(a_base + M + m) * q1
                if Q > 2:
                    dv += tl.load(w_base + 2 * M + m) * dy2 + tl.load(a_base + 2 * M + m) * q2
                if Q > 3:
                    dv += tl.load(w_base + 3 * M + m) * dy3 + tl.load(a_base + 3 * M + m) * q3
                dx = r * dv - cv * x
                tl.store(db_row + m * stride_dbm + h_offs, dx.to(db_ptr.dtype.element_ty), mask=h_mask)
            if NEED_DQ:
                dq0 += tl.load(b_base + m) * x
                if Q > 1:
                    dq1 += tl.load(b_base + M + m) * x
                if Q > 2:
                    dq2 += tl.load(b_base + 2 * M + m) * x
                if Q > 3:
                    dq3 += tl.load(b_base + 3 * M + m) * x

        x_p = tl.load(partial_ptr + n * stride_pn + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        if NEED_DP:
            r_p = tl.load(rstd_base + K)
            cv_p = tl.load(c_base + K)
            dv_p = tl.load(w_base + K) * dy0 + tl.load(a_base + K) * q0
            if Q > 1:
                dv_p += tl.load(w_base + M + K) * dy1 + tl.load(a_base + M + K) * q1
            if Q > 2:
                dv_p += tl.load(w_base + 2 * M + K) * dy2 + tl.load(a_base + 2 * M + K) * q2
            if Q > 3:
                dv_p += tl.load(w_base + 3 * M + K) * dy3 + tl.load(a_base + 3 * M + K) * q3
            dx_p = r_p * dv_p - cv_p * x_p
            tl.store(dp_ptr + n * stride_dpn + h_offs, dx_p.to(dp_ptr.dtype.element_ty), mask=h_mask)
        if NEED_DQ:
            dq0 += tl.load(b_base + K) * x_p
            if Q > 1:
                dq1 += tl.load(b_base + M + K) * x_p
            if Q > 2:
                dq2 += tl.load(b_base + 2 * M + K) * x_p
            if Q > 3:
                dq3 += tl.load(b_base + 3 * M + K) * x_p

    if NEED_DQ:
        dq_base = dq_partial_ptr + g * Q * H
        tl.store(dq_base + h_offs, dq0, mask=h_mask)
        if Q > 1:
            tl.store(dq_base + H + h_offs, dq1, mask=h_mask)
        if Q > 2:
            tl.store(dq_base + 2 * H + h_offs, dq2, mask=h_mask)
        if Q > 3:
            tl.store(dq_base + 3 * H + h_offs, dq3, mask=h_mask)


class _FusedAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
    ):
        prefix = partial_block_states.shape[:-1]
        H = partial_block_states.shape[-1]
        K = block_states.shape[-2]
        M = K + 1
        Q = queries.shape[0]
        N = partial_block_states.numel() // H

        b = block_states.reshape(N, K, H)
        if K > 0 and b.stride(-1) != 1:
            b = b.contiguous()
        p = partial_block_states.reshape(N, H)
        if p.stride(-1) != 1:
            p = p.contiguous()
        q = queries.float().contiguous()

        stride_bn, stride_bm = (b.stride(0), b.stride(1)) if K > 0 else (0, 0)
        stride_pn = p.stride(0)
        m_pad = max(2, triton.next_power_of_2(M))
        block_h_reduce = 256 if m_pad <= 16 else 128
        block_h_out = 256

        rstd = torch.empty((N, M), device=p.device, dtype=torch.float32)
        scores = torch.empty((N, Q, M), device=p.device, dtype=torch.float32)
        weights = torch.empty((N, Q, M), device=p.device, dtype=torch.float32)
        out = torch.empty((N, Q, H), device=p.device, dtype=torch.float32)

        inv_h = 1.0 / H
        inv_sqrt_h = 1.0 / math.sqrt(H)
        _attn_res_stats_weights_fwd[(N,)](
            b,
            p,
            q,
            rstd,
            scores,
            weights,
            K,
            M,
            H,
            stride_bn,
            stride_bm,
            stride_pn,
            inv_h,
            inv_sqrt_h,
            eps,
            Q=Q,
            M_PAD=m_pad,
            BLOCK_H=block_h_reduce,
            num_warps=4,
        )
        _attn_res_out_fwd[(N, triton.cdiv(H, block_h_out))](
            b,
            p,
            rstd,
            weights,
            out,
            K,
            M,
            H,
            stride_bn,
            stride_bm,
            stride_pn,
            Q=Q,
            BLOCK_H=block_h_out,
            num_warps=4,
        )

        ctx.save_for_backward(b, p, q, rstd, scores, weights)
        ctx.meta = (prefix, N, K, M, H, Q, block_states.shape, partial_block_states.shape, queries.dtype)
        return out.view(*prefix, Q, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        b, p, q, rstd, scores, weights = ctx.saved_tensors
        _, N, K, M, H, Q, b_shape, p_shape, q_dtype = ctx.meta
        need_db, need_dp, need_dq = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]

        dy = grad_out.float().contiguous().view(N, Q, H)
        stride_bn, stride_bm = (b.stride(0), b.stride(1)) if K > 0 else (0, 0)
        stride_pn = p.stride(0)
        m_pad = max(2, triton.next_power_of_2(M))
        block_h_reduce = 256 if m_pad <= 16 else 128
        block_h_bwd = 256

        alpha = torch.empty((N, Q, M), device=p.device, dtype=torch.float32)
        beta = torch.empty((N, Q, M), device=p.device, dtype=torch.float32)
        c = torch.empty((N, M), device=p.device, dtype=torch.float32)

        inv_h = 1.0 / H
        inv_sqrt_h = 1.0 / math.sqrt(H)
        _attn_res_bwd_prep[(N,)](
            b,
            p,
            dy,
            rstd,
            scores,
            weights,
            alpha,
            beta,
            c,
            K,
            M,
            H,
            stride_bn,
            stride_bm,
            stride_pn,
            inv_h,
            inv_sqrt_h,
            Q=Q,
            M_PAD=m_pad,
            BLOCK_H=block_h_reduce,
            num_warps=4,
        )

        db = torch.empty((N, K, H), device=b.device, dtype=b.dtype) if need_db else b
        dp = torch.empty((N, H), device=p.device, dtype=p.dtype) if need_dp else p
        num_groups = min(N, 256)
        rows_per_group = triton.cdiv(N, num_groups)
        dq_partial = torch.empty((num_groups, Q, H), device=p.device, dtype=torch.float32) if need_dq else q

        stride_dbn, stride_dbm = (db.stride(0), db.stride(1)) if (need_db and K > 0) else (0, 0)
        stride_dpn = dp.stride(0) if need_dp else 0

        _attn_res_bwd_dx_dq[(num_groups, triton.cdiv(H, block_h_bwd))](
            b,
            p,
            q,
            dy,
            rstd,
            weights,
            alpha,
            beta,
            c,
            db,
            dp,
            dq_partial,
            N,
            K,
            M,
            H,
            rows_per_group,
            stride_bn,
            stride_bm,
            stride_pn,
            stride_dbn,
            stride_dbm,
            stride_dpn,
            Q=Q,
            BLOCK_H=block_h_bwd,
            NEED_DB=need_db and K > 0,
            NEED_DP=need_dp,
            NEED_DQ=need_dq,
            num_warps=4,
        )

        grad_b = db.view(b_shape) if need_db else None
        grad_p = dp.view(p_shape) if need_dp else None
        grad_q = dq_partial.sum(dim=0).to(q_dtype) if need_dq else None
        return grad_b, grad_p, grad_q, None


def fused_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Fused Triton attention residual over ``[block_states, partial_block_states]`` returning fp32 ``[..., Q, H]``."""
    hidden_size = partial_block_states.shape[-1]
    q2d = queries.view(-1, hidden_size)
    num_blocks = block_states.shape[-2] + 1
    num_tokens = partial_block_states.numel() // hidden_size if hidden_size > 0 else 0
    if (
        fused_attn_res_enabled()
        and partial_block_states.is_cuda
        and block_states.is_cuda
        and queries.is_cuda
        and num_tokens > 0
        and hidden_size > 0
        and 1 <= q2d.shape[0] <= 4
        and num_blocks <= 32
        and block_states.dtype != torch.float64
        and partial_block_states.dtype != torch.float64
    ):
        return _FusedAttentionResidual.apply(block_states, partial_block_states, q2d, float(eps))
    return attention_residual_eager(block_states, partial_block_states, q2d, float(eps))


@triton.jit
def _softcap_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    correct_ptr,
    V,
    stride_r,
    softcap,
    inv_softcap,
    ignore_index,
    HAS_SOFTCAP: tl.constexpr,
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
        z = tl.load(row_ptr + v_offs, mask=mask, other=0.0).to(tl.float32)
        s = softcap * tanh(z * inv_softcap) if HAS_SOFTCAP else z
        s_masked = tl.where(mask, s, float("-inf"))
        tile_max = tl.max(s_masked, axis=0)
        if RETURN_ACC:
            tile_arg = tl.argmax(s_masked, axis=0).to(tl.int32) + v_start
            best_idx = tl.where(tile_max > m, tile_arg, best_idx)
        new_m = tl.maximum(m, tile_max)
        d = d * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(s_masked - new_m), 0.0), axis=0)
        m = new_m

    lse = m + tl.log(d)
    z_t = tl.load(row_ptr + target).to(tl.float32)
    s_t = softcap * tanh(z_t * inv_softcap) if HAS_SOFTCAP else z_t
    tl.store(loss_ptr + row, lse - s_t)
    if RETURN_ACC:
        tl.store(correct_ptr + row, (best_idx == target).to(tl.int32))

    if COMPUTE_GRAD:
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            mask = v_offs < V
            z = tl.load(row_ptr + v_offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                th = tanh(z * inv_softcap)
                s = softcap * th
                p = tl.exp(s - lse)
                ds = tl.where(v_offs == target, p - 1.0, p)
                dz = ds * (1.0 - th * th)
            else:
                p = tl.exp(z - lse)
                dz = tl.where(v_offs == target, p - 1.0, p)
            tl.store(row_ptr + v_offs, dz.to(logits_ptr.dtype.element_ty), mask=mask)


class _FusedChunkedSoftcappedCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        inv_denom: torch.Tensor,
        softcap: float | None,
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

        has_softcap = softcap is not None and softcap > 0.0
        softcap_f = float(softcap) if has_softcap else 1.0
        inv_softcap_f = 1.0 / softcap_f
        block_v = min(4096, max(128, triton.next_power_of_2(V)))
        num_warps = 8 if block_v >= 2048 else 4

        num_chunks = (N + chunk_rows - 1) // chunk_rows
        use_fp32_accum = need_dw and (
            weight.dtype == torch.float32 or (weight.dtype == torch.float16 and num_chunks > 1)
        )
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
            _softcap_ce_fwd_bwd_kernel[(c,)](
                logits_chunk,
                t_chunk,
                loss_buf,
                corr_buf,
                V,
                logits_chunk.stride(0),
                softcap_f,
                inv_softcap_f,
                ignore_index,
                HAS_SOFTCAP=has_softcap,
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
        dh = (
            None if d_hidden is None else _scale_tensor_fp32(d_hidden, scale, out_dtype=ctx.hidden_dtype, inplace=True)
        )
        dw = (
            None
            if d_weight is None
            else _scale_tensor_fp32(d_weight, dw_scale, out_dtype=ctx.weight_dtype, inplace=True)
        )
        db = None if d_bias is None else _scale_tensor_fp32(d_bias, scale, out_dtype=ctx.bias_dtype, inplace=True)
        return dh, dw, db, None, None, None, None, None, None


def _chunked_softcapped_ce_cpu(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    inv_denom: torch.Tensor,
    softcap: float | None,
    ignore_index: int,
    return_token_accuracy: bool,
    chunk_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    total_correct = hidden.new_zeros((), dtype=torch.int64)
    has_softcap = softcap is not None and softcap > 0.0
    for start in range(0, hidden.shape[0], chunk_rows):
        end = min(start + chunk_rows, hidden.shape[0])
        logits_chunk = F.linear(hidden[start:end], weight, bias).float()
        if has_softcap:
            assert softcap is not None
            logits_chunk = torch.tanh(logits_chunk / softcap) * softcap
        t_chunk = targets[start:end]
        total_loss = total_loss + F.cross_entropy(logits_chunk, t_chunk, ignore_index=ignore_index, reduction="sum")
        if return_token_accuracy:
            valid = t_chunk != ignore_index
            total_correct = total_correct + ((logits_chunk.argmax(dim=-1) == t_chunk) & valid).sum(dtype=torch.int64)
    return total_loss * inv_denom, total_correct


def fused_chunked_softcapped_ce(
    head: nn.Linear,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked linear + vocab slice + fp32 tanh softcap + cross-entropy without materializing ``[N, V]`` logits."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("labels or shift_labels is required for fused_chunked_softcapped_ce")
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
    weight = head.weight[:vocab_size] if vocab_size is not None and head.weight.shape[0] > vocab_size else head.weight
    bias = (
        None
        if head.bias is None
        else (head.bias[:vocab_size] if vocab_size is not None and head.bias.shape[0] > vocab_size else head.bias)
    )

    active_idx, active_count, is_empty = resolve_active_token_slice(
        shift_targets.numel(), shift_targets, ignore_index, device=shift_hidden.device
    )
    if is_empty:
        loss = zero_loss_with_grad(hidden_states, weight, bias)
        acc = hidden_states.new_zeros((), dtype=torch.float32) if return_token_accuracy else None
        return loss, acc
    if active_idx is not None:
        shift_hidden = shift_hidden.index_select(0, active_idx)
        shift_targets = shift_targets.index_select(0, active_idx)

    valid_count = (
        hidden_states.new_full((), float(active_count), dtype=torch.float32)
        if active_count is not None
        else (shift_targets != ignore_index).sum().to(torch.float32)
    )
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
        chunk_rows = _flce_chunk_size(N, V, elem_bytes, device=shift_hidden.device)
    else:
        chunk_rows = max(1, min(chunk_rows, N))

    if shift_hidden.is_cuda and weight.is_cuda and fused_head_enabled():
        loss, total_correct = _FusedChunkedSoftcappedCE.apply(
            shift_hidden,
            weight,
            bias,
            shift_targets,
            inv_denom,
            softcap,
            ignore_index,
            return_token_accuracy,
            chunk_rows,
        )
    else:
        loss, total_correct = _chunked_softcapped_ce_cpu(
            shift_hidden,
            weight,
            bias,
            shift_targets,
            inv_denom,
            softcap,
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


@triton.jit
def _dual_rmsnorm_concat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rstd_ptr,
    N,
    H,
    stride_hn,
    stride_mn,
    stride_on,
    inv_h,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    out_row = out_ptr + n * stride_on + which * H
    out_ty = out_ptr.dtype.element_ty

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        if which == 0:
            x = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(x * x, axis=0) * inv_h + eps))
        tl.store(rstd_ptr + which * N + n, rstd)
        tl.store(out_row + offs, (x * rstd).to(out_ty), mask=mask)
    else:
        sum_sq = 0.0
        for h_start in range(0, H, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < H
            if which == 0:
                x = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(sum_sq * inv_h + eps))
        tl.store(rstd_ptr + which * N + n, rstd)
        for h_start in range(0, H, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < H
            if which == 0:
                x = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_row + offs, (x * rstd).to(out_ty), mask=mask)


@triton.jit
def _dual_rmsnorm_concat_bwd_kernel(
    h_ptr,
    m_ptr,
    dout_ptr,
    rstd_ptr,
    dh_ptr,
    dm_ptr,
    N,
    H,
    stride_hn,
    stride_mn,
    stride_don,
    stride_dhn,
    stride_dmn,
    inv_h,
    NEED_DH: tl.constexpr,
    NEED_DM: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    if which == 0:
        if not NEED_DH:
            return
    else:
        if not NEED_DM:
            return

    rstd = tl.load(rstd_ptr + which * N + n)
    dout_row = dout_ptr + n * stride_don + which * H

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        dy = tl.load(dout_row + offs, mask=mask, other=0.0).to(tl.float32)
        if which == 0:
            x = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
        dot = tl.sum(dy * x, axis=0)
        c = (rstd * rstd * rstd) * inv_h * dot
        dx = rstd * dy - c * x
        if which == 0:
            tl.store(dh_ptr + n * stride_dhn + offs, dx.to(dh_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(dm_ptr + n * stride_dmn + offs, dx.to(dm_ptr.dtype.element_ty), mask=mask)
    else:
        dot = 0.0
        for h_start in range(0, H, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < H
            dy = tl.load(dout_row + offs, mask=mask, other=0.0).to(tl.float32)
            if which == 0:
                x = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
            dot += tl.sum(dy * x, axis=0)
        c = (rstd * rstd * rstd) * inv_h * dot
        for h_start in range(0, H, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < H
            dy = tl.load(dout_row + offs, mask=mask, other=0.0).to(tl.float32)
            if which == 0:
                x = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(dh_ptr + n * stride_dhn + offs, (rstd * dy - c * x).to(dh_ptr.dtype.element_ty), mask=mask)
            else:
                x = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(dm_ptr + n * stride_dmn + offs, (rstd * dy - c * x).to(dm_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _tanh_message_blend_fwd_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    out_ptr,
    H,
    stride_hn,
    stride_mn,
    stride_fn,
    stride_gn,
    stride_on,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + n * stride_fn + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(g_ptr + n * stride_gn + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + n * stride_on + offs, (1.0 - f) * h + g * m, mask=mask)


@triton.jit
def _tanh_message_blend_bwd_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    df_ptr,
    dg_ptr,
    H,
    stride_hn,
    stride_mn,
    stride_fn,
    stride_gn,
    stride_don,
    stride_dhn,
    stride_dmn,
    stride_dfn,
    stride_dgn,
    NEED_DH: tl.constexpr,
    NEED_DM: tl.constexpr,
    NEED_DF: tl.constexpr,
    NEED_DG: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    dout = tl.load(dout_ptr + n * stride_don + offs, mask=mask, other=0.0).to(tl.float32)
    if NEED_DH or NEED_DF:
        f = tanh(tl.load(f_ptr + n * stride_fn + offs, mask=mask, other=0.0).to(tl.float32))
        if NEED_DH:
            tl.store(dh_ptr + n * stride_dhn + offs, (dout * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
        if NEED_DF:
            h = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                df_ptr + n * stride_dfn + offs, (-dout * h * (1.0 - f * f)).to(df_ptr.dtype.element_ty), mask=mask
            )
    if NEED_DM or NEED_DG:
        g = tanh(tl.load(g_ptr + n * stride_gn + offs, mask=mask, other=0.0).to(tl.float32))
        if NEED_DM:
            tl.store(dm_ptr + n * stride_dmn + offs, (dout * g).to(dm_ptr.dtype.element_ty), mask=mask)
        if NEED_DG:
            m = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dg_ptr + n * stride_dgn + offs, (dout * m * (1.0 - g * g)).to(dg_ptr.dtype.element_ty), mask=mask)


def _as_2d_row_major(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1]
    x2 = x.reshape(-1, h)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    return x2


class _FusedDualRMSNormConcat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype):
        prefix = hidden_states.shape[:-1]
        H = hidden_states.shape[-1]
        h2 = _as_2d_row_major(hidden_states)
        m2 = _as_2d_row_major(message)
        N = h2.shape[0]

        out = torch.empty((N, 2 * H), device=h2.device, dtype=out_dtype)
        rstd = torch.empty((2, N), device=h2.device, dtype=torch.float32)

        single_pass = H <= 4096
        block_h = max(16, triton.next_power_of_2(H)) if single_pass else 1024
        num_warps = 8 if block_h >= 2048 else 4
        _dual_rmsnorm_concat_fwd_kernel[(N, 2)](
            h2,
            m2,
            out,
            rstd,
            N,
            H,
            h2.stride(0),
            m2.stride(0),
            out.stride(0),
            1.0 / H,
            float(eps),
            SINGLE_PASS=single_pass,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.save_for_backward(h2, m2, rstd)
        ctx.meta = (hidden_states.shape, message.shape, N, H, single_pass, block_h, num_warps)
        return out.view(*prefix, 2 * H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h2, m2, rstd = ctx.saved_tensors
        h_shape, m_shape, N, H, single_pass, block_h, num_warps = ctx.meta
        need_dh, need_dm = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dh or need_dm):
            return None, None, None, None
        do2 = _as_2d_row_major(grad_out)
        dh = torch.empty((N, H), device=h2.device, dtype=h2.dtype) if need_dh else h2
        dm = torch.empty((N, H), device=m2.device, dtype=m2.dtype) if need_dm else m2
        _dual_rmsnorm_concat_bwd_kernel[(N, 2)](
            h2,
            m2,
            do2,
            rstd,
            dh,
            dm,
            N,
            H,
            h2.stride(0),
            m2.stride(0),
            do2.stride(0),
            dh.stride(0) if need_dh else 0,
            dm.stride(0) if need_dm else 0,
            1.0 / H,
            NEED_DH=need_dh,
            NEED_DM=need_dm,
            SINGLE_PASS=single_pass,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        return (dh.view(h_shape) if need_dh else None), (dm.view(m_shape) if need_dm else None), None, None


class _FusedTanhMessageBlend(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        message_logits: torch.Tensor,
    ):
        prefix = hidden_states.shape[:-1]
        H = hidden_states.shape[-1]
        h2 = _as_2d_row_major(hidden_states)
        m2 = _as_2d_row_major(message)
        f2 = _as_2d_row_major(forget_logits)
        g2 = _as_2d_row_major(message_logits)
        N = h2.shape[0]
        out = torch.empty((N, H), device=h2.device, dtype=torch.float32)
        block_h = 256
        _tanh_message_blend_fwd_kernel[(N, triton.cdiv(H, block_h))](
            h2,
            m2,
            f2,
            g2,
            out,
            H,
            h2.stride(0),
            m2.stride(0),
            f2.stride(0),
            g2.stride(0),
            out.stride(0),
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(h2, m2, f2, g2)
        ctx.meta = (hidden_states.shape, message.shape, forget_logits.shape, message_logits.shape, N, H, block_h)
        return out.view(*prefix, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h2, m2, f2, g2 = ctx.saved_tensors
        h_shape, m_shape, f_shape, g_shape, N, H, block_h = ctx.meta
        need_dh, need_dm, need_df, need_dg = ctx.needs_input_grad
        if not (need_dh or need_dm or need_df or need_dg):
            return None, None, None, None
        do2 = _as_2d_row_major(grad_out)
        dh = torch.empty((N, H), device=h2.device, dtype=h2.dtype) if need_dh else h2
        dm = torch.empty((N, H), device=m2.device, dtype=m2.dtype) if need_dm else m2
        df = torch.empty((N, H), device=f2.device, dtype=f2.dtype) if need_df else f2
        dg = torch.empty((N, H), device=g2.device, dtype=g2.dtype) if need_dg else g2
        _tanh_message_blend_bwd_kernel[(N, triton.cdiv(H, block_h))](
            h2,
            m2,
            f2,
            g2,
            do2,
            dh,
            dm,
            df,
            dg,
            H,
            h2.stride(0),
            m2.stride(0),
            f2.stride(0),
            g2.stride(0),
            do2.stride(0),
            dh.stride(0) if need_dh else 0,
            dm.stride(0) if need_dm else 0,
            df.stride(0) if need_df else 0,
            dg.stride(0) if need_dg else 0,
            NEED_DH=need_dh,
            NEED_DM=need_dm,
            NEED_DF=need_df,
            NEED_DG=need_dg,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return (
            dh.view(h_shape) if need_dh else None,
            dm.view(m_shape) if need_dm else None,
            df.view(f_shape) if need_df else None,
            dg.view(g_shape) if need_dg else None,
        )


def fused_dual_rmsnorm_concat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """Fused unweighted fp32 RMSNorm of ``hidden_states`` and ``message`` concatenated into ``out_dtype``."""
    if (
        fused_message_gate_enabled()
        and hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.numel() > 0
        and hidden_states.shape == message.shape
        and hidden_states.shape[-1] > 0
        and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and message.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and out_dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _FusedDualRMSNormConcat.apply(hidden_states, message, float(eps), out_dtype)
    hf, mf = hidden_states.float(), message.float()
    nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + float(eps))
    nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + float(eps))
    return torch.cat([nh, nm], dim=-1).to(out_dtype)


def fused_tanh_message_blend(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor:
    """Fused ``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message`` in fp32."""
    if (
        fused_message_gate_enabled()
        and hidden_states.is_cuda
        and message.is_cuda
        and forget_logits.is_cuda
        and message_logits.is_cuda
        and hidden_states.numel() > 0
        and hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape
        and hidden_states.shape[-1] > 0
        and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and message.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and forget_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and message_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _FusedTanhMessageBlend.apply(hidden_states, message, forget_logits, message_logits)
    return (1.0 - torch.tanh(forget_logits.float())) * hidden_states.float() + torch.tanh(
        message_logits.float()
    ) * message.float()


@triton.jit
def _static_sconv_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    pos_ptr,
    mask_ptr,
    y_ptr,
    B,
    S,
    C,
    stride_xb,
    stride_xs,
    stride_posb,
    stride_maskb,
    inv_scale,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_c = tl.program_id(1)
    n_t = tl.cdiv(S, BLOCK_T)
    b = pid_bt // n_t
    t_block = pid_bt - b * n_t

    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_in = t_offs < S
    c_in = c_offs < C
    tc_in = t_in[:, None] & c_in[None, :]

    x_b_ptr = x_ptr + b.to(tl.int64) * stride_xb
    y_b_ptr = y_ptr + b.to(tl.int64) * stride_xb

    x_cur = tl.load(x_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], mask=tc_in, other=0.0).to(
        tl.float32
    )
    acc = x_cur
    if HAS_BIAS:
        bias_v = tl.load(b_ptr + c_offs, mask=c_in, other=0.0).to(tl.float32)
        acc = acc + bias_v[None, :]

    if HAS_POS:
        pos_b = b if stride_posb != 0 else 0
        pos_t = tl.load(pos_ptr + pos_b.to(tl.int64) * stride_posb + t_offs, mask=t_in, other=0)

    if HAS_MASK:
        mask_b_ptr = mask_ptr + b.to(tl.int64) * stride_maskb
        m0 = tl.load(mask_b_ptr + t_offs, mask=t_in, other=0).to(tl.float32)
        x_cur_m = x_cur * m0[:, None]
    else:
        x_cur_m = x_cur

    w0 = tl.load(w_ptr + c_offs.to(tl.int64) * K + (K - 1), mask=c_in, other=0.0).to(tl.float32)
    acc = acc + x_cur_m * w0[None, :]

    for lag in tl.static_range(1, K):
        src_t = t_offs - lag
        src_ok = t_in & (src_t >= 0)
        if HAS_POS:
            src_ok = src_ok & (pos_t >= lag)
        x_src = tl.load(
            x_b_ptr + src_t[:, None].to(tl.int64) * stride_xs + c_offs[None, :],
            mask=src_ok[:, None] & c_in[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_MASK:
            m_src = tl.load(mask_b_ptr + src_t, mask=src_ok, other=0).to(tl.float32)
            x_src = x_src * m_src[:, None]
        wl = tl.load(w_ptr + c_offs.to(tl.int64) * K + (K - 1 - lag), mask=c_in, other=0.0).to(tl.float32)
        acc = acc + x_src * wl[None, :]

    tl.store(
        y_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :],
        acc * inv_scale,
        mask=tc_in,
    )


@triton.jit
def _static_sconv_bwd_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    pos_ptr,
    mask_ptr,
    dx_ptr,
    dw_part_ptr,
    db_part_ptr,
    B,
    S,
    C,
    stride_xb,
    stride_xs,
    stride_posb,
    stride_maskb,
    inv_scale,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    NEED_DB: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_c = tl.program_id(1)
    n_t = tl.cdiv(S, BLOCK_T)
    b = pid_bt // n_t
    t_block = pid_bt - b * n_t

    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_in = t_offs < S
    c_in = c_offs < C
    tc_in = t_in[:, None] & c_in[None, :]

    dy_b_ptr = dy_ptr + b.to(tl.int64) * stride_xb
    dy_cur = (
        tl.load(dy_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], mask=tc_in, other=0.0).to(
            tl.float32
        )
        * inv_scale
    )

    if HAS_POS:
        pos_b = b if stride_posb != 0 else 0
        pos_b_ptr = pos_ptr + pos_b.to(tl.int64) * stride_posb
    if HAS_MASK:
        mask_b_ptr = mask_ptr + b.to(tl.int64) * stride_maskb

    if NEED_DB:
        db_val = tl.sum(dy_cur, axis=0)
        tl.store(db_part_ptr + pid_bt.to(tl.int64) * C + c_offs, db_val, mask=c_in)

    if NEED_DX:
        dx_acc = dy_cur
        if HAS_MASK:
            m_t = tl.load(mask_b_ptr + t_offs, mask=t_in, other=0).to(tl.float32)
        w0 = tl.load(w_ptr + c_offs.to(tl.int64) * K + (K - 1), mask=c_in, other=0.0).to(tl.float32)
        conv_dx = dy_cur * w0[None, :]
        for lag in tl.static_range(1, K):
            fut_t = t_offs + lag
            fut_ok = t_in & (fut_t < S)
            if HAS_POS:
                pos_f = tl.load(pos_b_ptr + fut_t, mask=fut_ok, other=0)
                fut_ok = fut_ok & (pos_f >= lag)
            dy_f = (
                tl.load(
                    dy_b_ptr + fut_t[:, None].to(tl.int64) * stride_xs + c_offs[None, :],
                    mask=fut_ok[:, None] & c_in[None, :],
                    other=0.0,
                ).to(tl.float32)
                * inv_scale
            )
            wl = tl.load(w_ptr + c_offs.to(tl.int64) * K + (K - 1 - lag), mask=c_in, other=0.0).to(tl.float32)
            conv_dx = conv_dx + dy_f * wl[None, :]
        if HAS_MASK:
            conv_dx = conv_dx * m_t[:, None]
        dx_acc = dx_acc + conv_dx
        dx_b_ptr = dx_ptr + b.to(tl.int64) * stride_xb
        tl.store(dx_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], dx_acc, mask=tc_in)

    if NEED_DW:
        x_b_ptr = x_ptr + b.to(tl.int64) * stride_xb
        if HAS_POS:
            pos_t = tl.load(pos_b_ptr + t_offs, mask=t_in, other=0)
        dw_base = dw_part_ptr + pid_bt.to(tl.int64) * (C * K)
        x0 = tl.load(x_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], mask=tc_in, other=0.0).to(
            tl.float32
        )
        if HAS_MASK:
            m0 = tl.load(mask_b_ptr + t_offs, mask=t_in, other=0).to(tl.float32)
            x0 = x0 * m0[:, None]
        dw0 = tl.sum(dy_cur * x0, axis=0)
        tl.store(dw_base + c_offs.to(tl.int64) * K + (K - 1), dw0, mask=c_in)
        for lag in tl.static_range(1, K):
            src_t = t_offs - lag
            src_ok = t_in & (src_t >= 0)
            if HAS_POS:
                src_ok = src_ok & (pos_t >= lag)
            x_src = tl.load(
                x_b_ptr + src_t[:, None].to(tl.int64) * stride_xs + c_offs[None, :],
                mask=src_ok[:, None] & c_in[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                m_src = tl.load(mask_b_ptr + src_t, mask=src_ok, other=0).to(tl.float32)
                x_src = x_src * m_src[:, None]
            dwl = tl.sum(dy_cur * x_src, axis=0)
            tl.store(dw_base + c_offs.to(tl.int64) * K + (K - 1 - lag), dwl, mask=c_in)


class _FusedStaticShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        positions: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        xc = x.contiguous()
        wc = weight.contiguous()
        bc = bias.contiguous() if bias is not None else None
        B, S, C = xc.shape
        K = wc.shape[-1]
        inv_scale = 1.0 / math.sqrt(K + 1)

        pos_c = positions.contiguous() if positions is not None else None
        mask_c = conv_mask.contiguous() if conv_mask is not None else None

        y = torch.empty_like(xc)
        block_t = 32
        block_c = 128 if C >= 128 else triton.next_power_of_2(max(16, C))
        n_t = triton.cdiv(S, block_t)
        grid = (B * n_t, triton.cdiv(C, block_c))
        _static_sconv_fwd_kernel[grid](
            xc,
            wc,
            bc if bc is not None else wc,
            pos_c if pos_c is not None else xc,
            mask_c if mask_c is not None else xc,
            y,
            B,
            S,
            C,
            xc.stride(0),
            xc.stride(1),
            pos_c.stride(0) if (pos_c is not None and pos_c.shape[0] > 1) else 0,
            mask_c.stride(0) if mask_c is not None else 0,
            inv_scale,
            K=K,
            HAS_BIAS=bc is not None,
            HAS_POS=pos_c is not None,
            HAS_MASK=mask_c is not None,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=4,
        )
        ctx.save_for_backward(xc, wc, pos_c, mask_c)
        ctx.inv_scale = inv_scale
        ctx.has_bias = bc is not None
        ctx.bias_dtype = bc.dtype if bc is not None else None
        ctx.weight_dtype = weight.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, wc, pos_c, mask_c = ctx.saved_tensors
        need_dx, need_dw, need_db, _, _ = ctx.needs_input_grad
        need_db = need_db and ctx.has_bias
        if not (need_dx or need_dw or need_db):
            return None, None, None, None, None
        dy = grad_out.contiguous()
        B, S, C = xc.shape
        K = wc.shape[-1]
        block_t = 64 if need_dw else 32
        block_c = 128 if C >= 128 else triton.next_power_of_2(max(16, C))
        n_t = triton.cdiv(S, block_t)
        n_bt = B * n_t

        dx = torch.empty_like(xc) if need_dx else xc
        dw_part = torch.empty((n_bt, C, K), device=xc.device, dtype=torch.float32) if need_dw else wc
        db_part = torch.empty((n_bt, C), device=xc.device, dtype=torch.float32) if need_db else wc

        grid = (n_bt, triton.cdiv(C, block_c))
        _static_sconv_bwd_kernel[grid](
            dy,
            xc,
            wc,
            pos_c if pos_c is not None else xc,
            mask_c if mask_c is not None else xc,
            dx,
            dw_part,
            db_part,
            B,
            S,
            C,
            xc.stride(0),
            xc.stride(1),
            pos_c.stride(0) if (pos_c is not None and pos_c.shape[0] > 1) else 0,
            mask_c.stride(0) if mask_c is not None else 0,
            ctx.inv_scale,
            K=K,
            HAS_POS=pos_c is not None,
            HAS_MASK=mask_c is not None,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            NEED_DB=need_db,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(ctx.weight_dtype) if need_dw else None
        db = db_part.sum(dim=0).to(ctx.bias_dtype) if need_db else None
        return (dx if need_dx else None), dw, db, None, None


def fused_short_convolution(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    positions: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused deterministic Triton depthwise causal short convolution + residual + scale in [B, S, C] layout."""
    return _FusedStaticShortConv.apply(hidden_states, weight, bias, positions, conv_mask)


@triton.jit
def _dyn_sconv_fwd_kernel(
    x_ptr,
    sw_ptr,
    dw_ptr,
    pos_ptr,
    mask_ptr,
    y_ptr,
    B,
    S,
    C,
    num_heads,
    head_dim,
    stride_xb,
    stride_xs,
    stride_dwb,
    stride_dws,
    stride_posb,
    stride_maskb,
    inv_scale,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_hd = tl.program_id(1)
    n_t = tl.cdiv(S, BLOCK_T)
    n_d = tl.cdiv(head_dim, BLOCK_D)
    b = pid_bt // n_t
    t_block = pid_bt - b * n_t
    h = pid_hd // n_d
    d_block = pid_hd - h * n_d

    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    c_offs = h * head_dim + d_offs
    t_in = t_offs < S
    d_in = d_offs < head_dim
    td_in = t_in[:, None] & d_in[None, :]

    x_b_ptr = x_ptr + b.to(tl.int64) * stride_xb
    y_b_ptr = y_ptr + b.to(tl.int64) * stride_xb
    dw_bh_ptr = dw_ptr + b.to(tl.int64) * stride_dwb + h.to(tl.int64) * K

    x_cur = tl.load(x_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], mask=td_in, other=0.0).to(
        tl.float32
    )
    acc = x_cur

    if HAS_POS:
        pos_b = b if stride_posb != 0 else 0
        pos_t = tl.load(pos_ptr + pos_b.to(tl.int64) * stride_posb + t_offs, mask=t_in, other=0)
    if HAS_MASK:
        mask_b_ptr = mask_ptr + b.to(tl.int64) * stride_maskb
        m0 = tl.load(mask_b_ptr + t_offs, mask=t_in, other=0).to(tl.float32)
        x_cur_m = x_cur * m0[:, None]
    else:
        x_cur_m = x_cur

    sw0 = tl.load(sw_ptr + c_offs, mask=d_in, other=0.0).to(tl.float32)
    dw0 = tl.load(dw_bh_ptr + t_offs.to(tl.int64) * stride_dws + 0, mask=t_in, other=0.0).to(tl.float32)
    acc = acc + x_cur_m * (sw0[None, :] + dw0[:, None])

    for lag in tl.static_range(1, K):
        src_t = t_offs - lag
        src_ok = t_in & (src_t >= 0)
        if HAS_POS:
            src_ok = src_ok & (pos_t >= lag)
        x_src = tl.load(
            x_b_ptr + src_t[:, None].to(tl.int64) * stride_xs + c_offs[None, :],
            mask=src_ok[:, None] & d_in[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_MASK:
            m_src = tl.load(mask_b_ptr + src_t, mask=src_ok, other=0).to(tl.float32)
            x_src = x_src * m_src[:, None]
        swl = tl.load(sw_ptr + lag * C + c_offs, mask=d_in, other=0.0).to(tl.float32)
        dwl = tl.load(dw_bh_ptr + t_offs.to(tl.int64) * stride_dws + lag, mask=src_ok, other=0.0).to(tl.float32)
        acc = acc + x_src * (swl[None, :] + dwl[:, None])

    tl.store(y_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], acc * inv_scale, mask=td_in)


@triton.jit
def _dyn_sconv_bwd_kernel(
    dy_ptr,
    x_ptr,
    sw_ptr,
    dw_ptr,
    pos_ptr,
    mask_ptr,
    dx_ptr,
    dsw_part_ptr,
    ddw_ptr,
    B,
    S,
    C,
    num_heads,
    head_dim,
    stride_xb,
    stride_xs,
    stride_dwb,
    stride_dws,
    stride_ddwb,
    stride_ddws,
    stride_ddwh,
    stride_ddwk,
    stride_posb,
    stride_maskb,
    inv_scale,
    K: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DSW: tl.constexpr,
    NEED_DDW: tl.constexpr,
    MULTI_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_hd = tl.program_id(1)
    n_t = tl.cdiv(S, BLOCK_T)
    n_d = tl.cdiv(head_dim, BLOCK_D)
    b = pid_bt // n_t
    t_block = pid_bt - b * n_t
    h = pid_hd // n_d
    d_block = pid_hd - h * n_d

    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    d_offs = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    c_offs = h * head_dim + d_offs
    t_in = t_offs < S
    d_in = d_offs < head_dim
    td_in = t_in[:, None] & d_in[None, :]

    dy_b_ptr = dy_ptr + b.to(tl.int64) * stride_xb
    dw_bh_ptr = dw_ptr + b.to(tl.int64) * stride_dwb + h.to(tl.int64) * K

    dy_cur = (
        tl.load(dy_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], mask=td_in, other=0.0).to(
            tl.float32
        )
        * inv_scale
    )

    if HAS_POS:
        pos_b = b if stride_posb != 0 else 0
        pos_b_ptr = pos_ptr + pos_b.to(tl.int64) * stride_posb
    if HAS_MASK:
        mask_b_ptr = mask_ptr + b.to(tl.int64) * stride_maskb

    if NEED_DX:
        dx_acc = dy_cur
        if HAS_MASK:
            m_t = tl.load(mask_b_ptr + t_offs, mask=t_in, other=0).to(tl.float32)
        sw0 = tl.load(sw_ptr + c_offs, mask=d_in, other=0.0).to(tl.float32)
        dw0 = tl.load(dw_bh_ptr + t_offs.to(tl.int64) * stride_dws + 0, mask=t_in, other=0.0).to(tl.float32)
        conv_dx = dy_cur * (sw0[None, :] + dw0[:, None])
        for lag in tl.static_range(1, K):
            fut_t = t_offs + lag
            fut_ok = t_in & (fut_t < S)
            if HAS_POS:
                pos_f = tl.load(pos_b_ptr + fut_t, mask=fut_ok, other=0)
                fut_ok = fut_ok & (pos_f >= lag)
            dy_f = (
                tl.load(
                    dy_b_ptr + fut_t[:, None].to(tl.int64) * stride_xs + c_offs[None, :],
                    mask=fut_ok[:, None] & d_in[None, :],
                    other=0.0,
                ).to(tl.float32)
                * inv_scale
            )
            swl = tl.load(sw_ptr + lag * C + c_offs, mask=d_in, other=0.0).to(tl.float32)
            dwl = tl.load(dw_bh_ptr + fut_t.to(tl.int64) * stride_dws + lag, mask=fut_ok, other=0.0).to(tl.float32)
            conv_dx = conv_dx + dy_f * (swl[None, :] + dwl[:, None])
        if HAS_MASK:
            conv_dx = conv_dx * m_t[:, None]
        dx_acc = dx_acc + conv_dx
        dx_b_ptr = dx_ptr + b.to(tl.int64) * stride_xb
        tl.store(dx_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], dx_acc, mask=td_in)

    if NEED_DSW or NEED_DDW:
        x_b_ptr = x_ptr + b.to(tl.int64) * stride_xb
        if HAS_POS:
            pos_t = tl.load(pos_b_ptr + t_offs, mask=t_in, other=0)
        dsw_base = dsw_part_ptr + pid_bt.to(tl.int64) * (K * C)
        ddw_base = ddw_ptr + b.to(tl.int64) * stride_ddwb + h.to(tl.int64) * stride_ddwh
        if MULTI_D:
            ddw_base = ddw_base + d_block

        x0 = tl.load(x_b_ptr + t_offs[:, None].to(tl.int64) * stride_xs + c_offs[None, :], mask=td_in, other=0.0).to(
            tl.float32
        )
        if HAS_MASK:
            m0 = tl.load(mask_b_ptr + t_offs, mask=t_in, other=0).to(tl.float32)
            x0 = x0 * m0[:, None]
        p0 = dy_cur * x0
        if NEED_DSW:
            tl.store(dsw_base + c_offs, tl.sum(p0, axis=0), mask=d_in)
        if NEED_DDW:
            tl.store(ddw_base + t_offs.to(tl.int64) * stride_ddws, tl.sum(p0, axis=1), mask=t_in)

        for lag in tl.static_range(1, K):
            src_t = t_offs - lag
            src_ok = t_in & (src_t >= 0)
            if HAS_POS:
                src_ok = src_ok & (pos_t >= lag)
            x_src = tl.load(
                x_b_ptr + src_t[:, None].to(tl.int64) * stride_xs + c_offs[None, :],
                mask=src_ok[:, None] & d_in[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                m_src = tl.load(mask_b_ptr + src_t, mask=src_ok, other=0).to(tl.float32)
                x_src = x_src * m_src[:, None]
            pl = dy_cur * x_src
            if NEED_DSW:
                tl.store(dsw_base + lag * C + c_offs, tl.sum(pl, axis=0), mask=d_in)
            if NEED_DDW:
                tl.store(
                    ddw_base + t_offs.to(tl.int64) * stride_ddws + lag * stride_ddwk,
                    tl.where(src_ok, tl.sum(pl, axis=1), 0.0),
                    mask=t_in,
                )


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        static_weight: torch.Tensor,
        dynamic_weights: torch.Tensor,
        positions: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        xc = x.contiguous()
        swc = static_weight.contiguous()
        dwc = dynamic_weights.contiguous()
        B, S, C = xc.shape
        K = swc.shape[0]
        num_heads = dwc.shape[2]
        head_dim = C // num_heads
        inv_scale = 1.0 / math.sqrt(2 * K + 1)

        pos_c = positions.contiguous() if positions is not None else None
        mask_c = conv_mask.contiguous() if conv_mask is not None else None

        y = torch.empty_like(xc)
        block_t = 32
        block_d = 128 if head_dim >= 128 else triton.next_power_of_2(max(16, head_dim))
        n_t = triton.cdiv(S, block_t)
        n_d = triton.cdiv(head_dim, block_d)
        grid = (B * n_t, num_heads * n_d)
        _dyn_sconv_fwd_kernel[grid](
            xc,
            swc,
            dwc,
            pos_c if pos_c is not None else xc,
            mask_c if mask_c is not None else xc,
            y,
            B,
            S,
            C,
            num_heads,
            head_dim,
            xc.stride(0),
            xc.stride(1),
            dwc.stride(0),
            dwc.stride(1),
            pos_c.stride(0) if (pos_c is not None and pos_c.shape[0] > 1) else 0,
            mask_c.stride(0) if mask_c is not None else 0,
            inv_scale,
            K=K,
            HAS_POS=pos_c is not None,
            HAS_MASK=mask_c is not None,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(xc, swc, dwc, pos_c, mask_c)
        ctx.meta = (num_heads, head_dim, inv_scale, static_weight.dtype, dynamic_weights.dtype)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, swc, dwc, pos_c, mask_c = ctx.saved_tensors
        num_heads, head_dim, inv_scale, sw_dtype, dw_dtype = ctx.meta
        need_dx, need_dsw, need_ddw, _, _ = ctx.needs_input_grad
        if not (need_dx or need_dsw or need_ddw):
            return None, None, None, None, None
        dy = grad_out.contiguous()
        B, S, C = xc.shape
        K = swc.shape[0]
        block_t = 32
        block_d = 128 if head_dim >= 128 else triton.next_power_of_2(max(16, head_dim))
        n_t = triton.cdiv(S, block_t)
        n_bt = B * n_t
        n_d = triton.cdiv(head_dim, block_d)
        multi_d = n_d > 1

        dx = torch.empty_like(xc) if need_dx else xc
        dsw_part = torch.empty((n_bt, K, C), device=xc.device, dtype=torch.float32) if need_dsw else swc
        if need_ddw:
            if multi_d:
                ddw_buf = torch.empty((B, S, num_heads, K, n_d), device=xc.device, dtype=torch.float32)
            else:
                ddw_buf = torch.empty((B, S, num_heads, K), device=xc.device, dtype=dw_dtype)
        else:
            ddw_buf = dwc

        grid = (n_bt, num_heads * n_d)
        _dyn_sconv_bwd_kernel[grid](
            dy,
            xc,
            swc,
            dwc,
            pos_c if pos_c is not None else xc,
            mask_c if mask_c is not None else xc,
            dx,
            dsw_part,
            ddw_buf,
            B,
            S,
            C,
            num_heads,
            head_dim,
            xc.stride(0),
            xc.stride(1),
            dwc.stride(0),
            dwc.stride(1),
            ddw_buf.stride(0) if need_ddw else 0,
            ddw_buf.stride(1) if need_ddw else 0,
            ddw_buf.stride(2) if need_ddw else 0,
            ddw_buf.stride(3) if need_ddw else 0,
            pos_c.stride(0) if (pos_c is not None and pos_c.shape[0] > 1) else 0,
            mask_c.stride(0) if mask_c is not None else 0,
            inv_scale,
            K=K,
            HAS_POS=pos_c is not None,
            HAS_MASK=mask_c is not None,
            NEED_DX=need_dx,
            NEED_DSW=need_dsw,
            NEED_DDW=need_ddw,
            MULTI_D=multi_d,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=4,
        )
        dsw = dsw_part.sum(dim=0).to(sw_dtype) if need_dsw else None
        ddw = (ddw_buf.sum(dim=-1).to(dw_dtype) if multi_d else ddw_buf) if need_ddw else None
        return (dx if need_dx else None), dsw, ddw, None, None


def fused_dynamic_short_convolution(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    positions: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused deterministic Triton dynamic causal short convolution + residual + scale in [B, S, C] layout."""
    return _FusedDynamicShortConv.apply(hidden_states, static_weight, dynamic_weights, positions, conv_mask)


def install_fused_peft_lora(patch_forward: Callable[[type, Callable], None]) -> None:
    """Delegate to the unified SAC-safe PEFT LoRA wrapper."""
    _unified_install_fused_peft_lora(patch_forward)
