"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import moe_post_router_fusion_enabled
from halo.kernels.fast_launch import _fast_launch
from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 1024
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


@triton.jit(do_not_specialize=["src_stride"])
def _row_gather_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    hidden,
    src_stride,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    src_row = tl.load(idx_ptr + row).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    vals = tl.load(src_ptr + src_row * src_stride + cols, mask=mask)
    tl.store(out_ptr + row * hidden + cols, vals, mask=mask)


@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_bias_kernel(
    src_ptr,
    bias_ptr,
    weight_ptr,
    eids_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
        w = tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        b = tl.load(bias_ptr + eid * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        acc += vals + w * b
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _unpermute_bias_bwd_kernel(
    grad_out_ptr,
    bias_ptr,
    token_idx_ptr,
    eids_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    eid = tl.load(eids_ptr + row).to(tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0)
        tl.store(grad_expert_ptr + row * hidden + cols, grad, mask=mask)
        if weight_grad:
            b = tl.load(bias_ptr + eid * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad.to(tl.float32) * b
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


@triton.jit(do_not_specialize=["grad_out_stride"])
def _weighted_segment_bias_grad_kernel(
    grad_out_ptr,
    token_idx_ptr,
    weight_ptr,
    offs_ptr,
    grad_bias_ptr,
    hidden,
    grad_out_stride,
    BLOCK_H: tl.constexpr,
):
    col_block = tl.program_id(0)
    e = tl.program_id(1)
    cols = col_block * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden
    start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    end_m = tl.load(offs_ptr + e)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for row in range(start_m, end_m):
        r64 = tl.cast(row, tl.int64)
        token = tl.load(token_idx_ptr + r64).to(tl.int64)
        w = tl.load(weight_ptr + r64).to(tl.float32)
        g = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        acc += w * g
    tl.store(grad_bias_ptr + tl.cast(e, tl.int64) * hidden + cols, acc, mask=mask)


def _row_gather(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    n_rows = idx.shape[0]
    hidden = src.shape[-1]
    out = torch.empty((n_rows, hidden), device=src.device, dtype=src.dtype)
    if n_rows == 0:
        return out
    if src.stride(-1) != 1:
        src = src.contiguous()
    idx_c = idx if idx.is_contiguous() else idx.contiguous()
    grid = (n_rows, triton.cdiv(hidden, _BLOCK_H))
    al = ((src.data_ptr() | idx_c.data_ptr() | out.data_ptr() | hidden) & 15) == 0 and hidden > 1
    ck = (63, src.device.index, src.dtype, idx_c.dtype) if al else None
    _fast_launch(_row_gather_kernel, grid, (src, idx_c, out, hidden, src.stride(0)), key=ck, BLOCK_H=_BLOCK_H, num_warps=8)
    return out


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    if not src.is_contiguous():
        src = src.contiguous()
    w_arg = (weight if weight.is_contiguous() else weight.contiguous()) if weight is not None else src
    im_c = inv_map if inv_map.is_contiguous() else inv_map.contiguous()
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    al = ((src.data_ptr() | w_arg.data_ptr() | im_c.data_ptr() | out.data_ptr() | hidden) & 15) == 0 and hidden > 1
    ck = (64, src.device.index, src.dtype, w_arg.dtype, im_c.dtype, top_k, weight is not None) if al else None
    _fast_launch(_gather_reduce_kernel, grid, (src, w_arg, im_c, out, src.shape[0], hidden), key=ck, TOP_K=top_k, HAS_WEIGHT=weight is not None, BLOCK_H=_BLOCK_H, num_warps=8)
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        if tokens.is_cuda and moe_post_router_fusion_enabled():
            return _row_gather(tokens, sorted_token_idx)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEUnpermute(torch.autograd.Function):
    """Unweighted ``out[r] = sum_k expert_out[inv_map[r, k]]`` when routing weights were fused into GLU.

    Does not save ``expert_out`` for backward; backward is a direct gather of ``grad_out``.
    """

    @staticmethod
    def forward(ctx, expert_out: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out.contiguous(), inv_map)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (sorted_token_idx,) = ctx.saved_tensors
        if grad_out.is_cuda:
            return _row_gather(grad_out, sorted_token_idx), None, None
        return grad_out.index_select(0, sorted_token_idx), None, None


class MoEBiasWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k (expert_out[j] + weights[j] * down_bias[eids[j]])`` without saving ``expert_out``."""

    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        down_bias: torch.Tensor,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
    ):
        expert_out = expert_out.contiguous()
        down_bias_c = down_bias.contiguous()
        weights_c = weights.contiguous()
        idx_c = sorted_token_idx.contiguous()
        eids_c = sorted_expert_ids.contiguous()
        offs_i32 = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        ctx.weight_grad = ctx.needs_input_grad[2]
        ctx.bias_grad = ctx.needs_input_grad[1]
        ctx.bias_dtype = down_bias.dtype
        ctx.num_experts = down_bias.shape[0]
        ctx.save_for_backward(down_bias_c, weights_c, idx_c, eids_c, offs_i32)

        n_out, top_k = inv_map.shape
        hidden = expert_out.shape[-1]
        out = torch.empty((n_out, hidden), device=expert_out.device, dtype=expert_out.dtype)
        if n_out == 0:
            return out
        if expert_out.is_cuda:
            grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
            _fast_launch(_gather_reduce_bias_kernel, grid, (expert_out, down_bias_c, weights_c, eids_c, inv_map.contiguous(), out, expert_out.shape[0], hidden), TOP_K=top_k, BLOCK_H=_BLOCK_H, num_warps=8)
            return out
        combined = expert_out + weights_c.unsqueeze(-1).to(expert_out.dtype) * down_bias_c.index_select(0, eids_c).to(
            expert_out.dtype
        )
        return padded_gather_reduce(combined, inv_map)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        down_bias, weights, sorted_token_idx, eids, offs = ctx.saved_tensors
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_w = None
            if ctx.weight_grad:
                grad_w = (gathered.float() * down_bias.index_select(0, eids).float()).sum(-1).to(weights.dtype)
            grad_b = None
            if ctx.bias_grad:
                grad_b = torch.zeros((ctx.num_experts, hidden), device=grad_out.device, dtype=torch.float32)
                grad_b.index_add_(0, eids, gathered.float() * weights.unsqueeze(-1).float())
                grad_b = grad_b.to(ctx.bias_dtype)
            return gathered, grad_b, grad_w, None, None, None, None

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            if ctx.weight_grad:
                _fast_launch(_unpermute_bias_bwd_kernel, (n_sorted,), (grad_out, down_bias, sorted_token_idx, eids, grad_expert, grad_weights, hidden, grad_out.stride(0), 1), BLOCK_H=_BLOCK_H, num_warps=8)
            else:
                grad_expert = _row_gather(grad_out, sorted_token_idx)

        grad_bias = None
        if ctx.bias_grad:
            if n_sorted == 0:
                grad_bias = torch.zeros((ctx.num_experts, hidden), device=grad_out.device, dtype=ctx.bias_dtype)
            else:
                grad_bias = torch.empty((ctx.num_experts, hidden), device=grad_out.device, dtype=ctx.bias_dtype)
                block_h = 256
                grid = (triton.cdiv(hidden, block_h), ctx.num_experts)
                _fast_launch(_weighted_segment_bias_grad_kernel, grid, (grad_out, sorted_token_idx, weights, offs, grad_bias, hidden, grad_out.stride(0)), BLOCK_H=block_h, num_warps=4)
        return (
            grad_expert,
            grad_bias,
            grad_weights.to(weights.dtype) if ctx.weight_grad else None,
            None,
            None,
            None,
            None,
        )


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            eo_arg = expert_out if ctx.weight_grad else grad_expert
            al = ((grad_out.data_ptr() | eo_arg.data_ptr() | weights.data_ptr() | sorted_token_idx.data_ptr() | grad_expert.data_ptr() | grad_weights.data_ptr() | hidden) & 15) == 0 and hidden > 1
            ck = (65, grad_out.device.index, grad_out.dtype, eo_arg.dtype, weights.dtype, sorted_token_idx.dtype) if al else None
            _fast_launch(_weighted_unpermute_bwd_kernel, (n_sorted,), (grad_out, eo_arg, weights, sorted_token_idx, grad_expert, grad_weights, hidden, grad_out.stride(0), int(ctx.weight_grad)), key=ck, BLOCK_H=_BLOCK_H)
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    loss = permuted.sum() + unpermuted.sum()
    if tokens.is_cuda and moe_post_router_fusion_enabled():
        loss = loss + MoEUnpermute.apply(expert_out, sorted_token_idx, inv_map).sum()
    torch.autograd.grad(loss, (tokens, expert_out, weights))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
