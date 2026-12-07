"""Q-tiled causal TensorCore attention with fused Triton softmax for wide heads (``head_dim > 256``).

Replaces PyTorch's slow mem-efficient SDPA fallback when a wide-head global attention layer exceeds the full-score
budget, keeping temporary score memory bounded while preserving fp32 score accumulation and causal masking."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype

# Target cap on one tile's fp32 score matrix [B * KV, G * tile_q, seq] so peak workspace stays bounded even at 16k-32k.
_TILE_SCORE_BUDGET_BYTES = 128 * 1024 * 1024
_MIN_TILE_Q = 64
_MAX_TILE_Q = 256
_BLOCK_K = 1024


@triton.jit
def _causal_tile_softmax_fwd_kernel(
    scores_ptr,
    probs_ptr,
    lse_ptr,
    q_lo,
    tlen,
    q_hi,
    scale,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    local_q = row % tlen
    max_k = q_lo + local_q
    base = row * q_hi

    m_i = -float("inf")
    l_i = 0.0
    for k_start in range(0, q_hi, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        mask = k_offs <= max_k
        s = tl.load(scores_ptr + base + k_offs, mask=mask, other=-float("inf"))
        s = tl.where(mask, s * scale, -float("inf"))
        block_m = tl.max(s, axis=0)
        new_m = tl.maximum(m_i, block_m)
        l_i = l_i * tl.exp(m_i - new_m) + tl.sum(tl.where(mask, tl.exp(s - new_m), 0.0), axis=0)
        m_i = new_m

    lse = m_i + tl.log(l_i)
    tl.store(lse_ptr + row, lse)

    for k_start in range(0, q_hi, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        in_row = k_offs < q_hi
        mask = k_offs <= max_k
        s = tl.load(scores_ptr + base + k_offs, mask=mask, other=-float("inf"))
        p = tl.where(mask, tl.exp(s * scale - lse), 0.0)
        tl.store(probs_ptr + base + k_offs, p.to(probs_ptr.dtype.element_ty), mask=in_row)


@triton.jit
def _causal_tile_softmax_bwd_kernel(
    scores_ptr,
    dp_ptr,
    lse_ptr,
    delta_ptr,
    probs_ptr,
    ds_ptr,
    q_lo,
    tlen,
    q_hi,
    scale,
    WRITE_PROBS: tl.constexpr,
    WRITE_DS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    local_q = row % tlen
    max_k = q_lo + local_q
    base = row * q_hi
    lse = tl.load(lse_ptr + row)
    delta = tl.load(delta_ptr + row) if WRITE_DS else 0.0

    for k_start in range(0, q_hi, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        in_row = k_offs < q_hi
        mask = k_offs <= max_k
        s = tl.load(scores_ptr + base + k_offs, mask=mask, other=-float("inf"))
        p = tl.where(mask, tl.exp(s * scale - lse), 0.0)
        if WRITE_PROBS:
            tl.store(probs_ptr + base + k_offs, p.to(probs_ptr.dtype.element_ty), mask=in_row)
        if WRITE_DS:
            dp = tl.load(dp_ptr + base + k_offs, mask=mask, other=0.0)
            ds = tl.where(mask, p * (dp - delta) * scale, 0.0)
            tl.store(ds_ptr + base + k_offs, ds.to(ds_ptr.dtype.element_ty), mask=in_row)


def _choose_tile_q(batch: int, heads: int, seq: int) -> int:
    row_bytes = max(1, batch * heads * seq * 4)
    raw = _TILE_SCORE_BUDGET_BYTES // row_bytes
    aligned = (raw // _MIN_TILE_Q) * _MIN_TILE_Q
    return max(_MIN_TILE_Q, min(_MAX_TILE_Q, aligned, seq))


class _TiledCausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        tile_q = _choose_tile_q(batch, heads, seq)
        q = query.contiguous().reshape(batch * kv_heads, group, seq, dim)
        k = key.contiguous().reshape(batch * kv_heads, seq, dim)
        v = value.contiguous().reshape(batch * kv_heads, seq, dim)
        out = torch.empty_like(q)
        lse = torch.empty((batch * kv_heads, group, seq), dtype=torch.float32, device=q.device)
        for q_lo in range(0, seq, tile_q):
            q_hi = min(q_lo + tile_q, seq)
            tlen = q_hi - q_lo
            q_tile = q[:, :, q_lo:q_hi, :].reshape(batch * kv_heads, group * tlen, dim)
            scores = bmm_fp32(q_tile, k[:, :q_hi, :].transpose(1, 2))
            probs = torch.empty(scores.shape, dtype=q.dtype, device=q.device)
            lse_tile = torch.empty((batch * kv_heads * group * tlen,), dtype=torch.float32, device=q.device)
            _causal_tile_softmax_fwd_kernel[(lse_tile.numel(),)](
                scores, probs, lse_tile, q_lo, tlen, q_hi, scale, BLOCK_K=_BLOCK_K, num_warps=4
            )
            lse[:, :, q_lo:q_hi] = lse_tile.view(batch * kv_heads, group, tlen)
            out[:, :, q_lo:q_hi, :] = torch.bmm(probs, v[:, :q_hi, :]).view(batch * kv_heads, group, tlen, dim)
        out_4d = out.view(batch, heads, seq, dim)
        ctx.save_for_backward(query, key, value, out_4d, lse)
        ctx.scale = scale
        ctx.tile_q = tile_q
        return out_4d

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out_4d, lse = ctx.saved_tensors
        scale, tile_q = ctx.scale, ctx.tile_q
        batch, heads, seq, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        q = query.contiguous().reshape(batch * kv_heads, group, seq, dim)
        k = key.contiguous().reshape(batch * kv_heads, seq, dim)
        v = value.contiguous().reshape(batch * kv_heads, seq, dim)
        do = grad_out.contiguous().reshape(batch * kv_heads, group, seq, dim)
        out = out_4d.reshape(batch * kv_heads, group, seq, dim)
        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        dk = torch.zeros_like(k, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        dv = torch.zeros_like(v, dtype=torch.float32) if ctx.needs_input_grad[2] else None
        want_ds = dq is not None or dk is not None
        want_probs = dv is not None
        for q_lo in range(0, seq, tile_q):
            q_hi = min(q_lo + tile_q, seq)
            tlen = q_hi - q_lo
            q_tile = q[:, :, q_lo:q_hi, :].reshape(batch * kv_heads, group * tlen, dim)
            k_pre = k[:, :q_hi, :]
            v_pre = v[:, :q_hi, :]
            do_tile = do[:, :, q_lo:q_hi, :].reshape(batch * kv_heads, group * tlen, dim)
            scores = bmm_fp32(q_tile, k_pre.transpose(1, 2))
            dp = bmm_fp32(do_tile, v_pre.transpose(1, 2)) if want_ds else scores
            probs = torch.empty(scores.shape, dtype=q.dtype, device=q.device) if want_probs else scores
            ds = torch.empty(scores.shape, dtype=q.dtype, device=q.device) if want_ds else scores
            lse_slice = lse[:, :, q_lo:q_hi].contiguous()
            delta_slice = delta[:, :, q_lo:q_hi].contiguous()
            _causal_tile_softmax_bwd_kernel[(lse_slice.numel(),)](
                scores,
                dp,
                lse_slice,
                delta_slice,
                probs,
                ds,
                q_lo,
                tlen,
                q_hi,
                scale,
                WRITE_PROBS=want_probs,
                WRITE_DS=want_ds,
                BLOCK_K=_BLOCK_K,
                num_warps=4,
            )
            del scores
            if want_ds:
                del dp
            if dv is not None:
                dv[:, :q_hi, :].add_(bmm_fp32(probs.transpose(1, 2), do_tile))
            if dq is not None:
                dq[:, :, q_lo:q_hi, :] = torch.bmm(ds, k_pre).view(batch * kv_heads, group, tlen, dim)
            if dk is not None:
                dk[:, :q_hi, :].add_(bmm_fp32(ds.transpose(1, 2), q_tile))
        return (
            None if dq is None else dq.view(batch, heads, seq, dim),
            None if dk is None else dk.view(batch, kv_heads, seq, dim).to(key.dtype),
            None if dv is None else dv.view(batch, kv_heads, seq, dim).to(value.dtype),
            None,
        )


def tiled_causal_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Q-tiled causal attention returning ``[B, S, H, D]`` matching ``_matmul_global_attention``."""
    q, k, v = to_autocast_dtype(query, key, value)
    with torch.autocast(q.device.type, enabled=False):
        out = _TiledCausalAttention.apply(q, k, v, float(scaling))
    return out.transpose(1, 2).contiguous()


def warm_tiled_causal_attention_kernels(*, dtype: torch.dtype, device: torch.device) -> None:
    """Pre-compile the forward and backward tile softmax Triton kernels at load so no rank compiles mid-step."""
    if not torch.cuda.is_available() or dtype not in (torch.bfloat16, torch.float16):
        return
    scores = torch.zeros((4, 64), dtype=torch.float32, device=device)
    lse = torch.zeros((4,), dtype=torch.float32, device=device)
    probs = torch.empty((4, 64), dtype=dtype, device=device)
    ds = torch.empty((4, 64), dtype=dtype, device=device)
    _causal_tile_softmax_fwd_kernel[(4,)](scores, probs, lse, 0, 4, 64, 1.0, BLOCK_K=_BLOCK_K, num_warps=4)
    for write_probs, write_ds in ((True, True), (False, True), (True, False)):
        _causal_tile_softmax_bwd_kernel[(4,)](
            scores,
            scores,
            lse,
            lse,
            probs,
            ds,
            0,
            4,
            64,
            1.0,
            WRITE_PROBS=write_probs,
            WRITE_DS=write_ds,
            BLOCK_K=_BLOCK_K,
            num_warps=4,
        )
