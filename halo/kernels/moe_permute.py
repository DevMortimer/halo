"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 1024
_SEG_BLOCK_D = 256
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


@triton.jit(do_not_specialize=["n_rows", "num_splits"])
def _segmented_sum_kernel(
    x_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    dim,
    stride_x,
    num_splits,
    BLOCK_D: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    col_mask = cols < dim
    start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + expert).to(tl.int64)
    count = end - start
    chunk = (count + num_splits - 1) // num_splits
    r0 = tl.minimum(end, start + split * chunk)
    r1 = tl.minimum(end, r0 + chunk)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for r in range(r0, r1):
        acc += tl.load(x_ptr + r * stride_x + cols, mask=col_mask, other=0.0).to(tl.float32)
    out_row = expert * num_splits + split
    tl.store(out_ptr + out_row * dim + cols, acc, mask=col_mask)


def segmented_sum_by_offs(
    x: torch.Tensor,
    offs: torch.Tensor,
    num_experts: int,
    *,
    out_dtype: torch.dtype | None = None,
    num_splits_override: int | None = None,
) -> torch.Tensor:
    """Sum contiguous expert slices ``x[start_e:end_e]`` given cumulative ends ``offs[e]``, atomic-free in fp32."""
    target_dtype = x.dtype if out_dtype is None else out_dtype
    n_rows, dim = x.shape
    if n_rows == 0 or num_experts == 0:
        return torch.zeros((num_experts, dim), device=x.device, dtype=target_dtype)
    if x.is_cuda:
        x2d = x if x.stride(-1) == 1 else x.contiguous()
        offs_c = offs.contiguous()
        if num_splits_override is not None:
            num_splits = max(1, num_splits_override)
        else:
            mean_rows = n_rows // num_experts
            num_splits = max(1, min(16, mean_rows // 256))
        grid = (num_experts, num_splits, triton.cdiv(dim, _SEG_BLOCK_D))
        if num_splits == 1:
            out = torch.empty((num_experts, dim), device=x.device, dtype=target_dtype)
            _segmented_sum_kernel[grid](x2d, offs_c, out, n_rows, dim, x2d.stride(0), 1, BLOCK_D=_SEG_BLOCK_D)
            return out
        partial = torch.empty((num_experts, num_splits, dim), device=x.device, dtype=torch.float32)
        _segmented_sum_kernel[grid](x2d, offs_c, partial, n_rows, dim, x2d.stride(0), num_splits, BLOCK_D=_SEG_BLOCK_D)
        return partial.sum(dim=1).to(target_dtype)
    out = torch.zeros((num_experts, dim), device=x.device, dtype=torch.float32)
    prev = 0
    for expert, end in enumerate(offs.tolist()):
        if end > prev:
            out[expert] = x[prev:end].float().sum(dim=0)
        prev = end
    return out.to(target_dtype)


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    bias_ptr,
    eids_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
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
        if HAS_BIAS:
            eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
            vals = vals + tl.load(bias_ptr + eid * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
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


@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad", "num_splits"])
def _weighted_unpermute_bwd_bias_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    bias_ptr,
    offs_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    db_out_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    num_splits,
    HAS_BIAS: tl.constexpr,
    COMPUTE_DB: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    expert = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + expert).to(tl.int64)
    count = end - start
    chunk = (count + num_splits - 1) // num_splits
    r0 = tl.minimum(end, start + split * chunk)
    r1 = tl.minimum(end, r0 + chunk)
    for c0 in range(0, hidden, BLOCK_H):
        cols = c0 + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        if HAS_BIAS:
            b_vec = tl.load(bias_ptr + expert * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        acc_db = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for r in range(r0, r1):
            token = tl.load(token_idx_ptr + r).to(tl.int64)
            weight = tl.load(weight_ptr + r).to(tl.float32)
            grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
            ge = grad * weight
            tl.store(grad_expert_ptr + r * hidden + cols, ge, mask=mask)
            if COMPUTE_DB:
                acc_db += ge
            if weight_grad:
                y = tl.load(expert_out_ptr + r * hidden + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    y = y + b_vec
                part = tl.sum(grad * y, axis=0)
                if c0 == 0:
                    tl.store(grad_weight_ptr + r, part)
                else:
                    tl.store(grad_weight_ptr + r, tl.load(grad_weight_ptr + r) + part)
        if COMPUTE_DB:
            tl.store(db_out_ptr + (expert * num_splits + split) * hidden + cols, acc_db, mask=mask)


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


def _gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * (src[j] + bias[e[j]])`` over ``j = inv_map[r, k] < len(src)``."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    has_bias = bias is not None
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        bias.contiguous() if has_bias else src,
        expert_ids.contiguous() if has_bias else inv_map,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=has_bias,
        BLOCK_H=_BLOCK_H,
    )
    return out


def padded_gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    out_dtype = src.dtype
    if bias is not None:
        src = src.float() + bias.float().index_select(0, expert_ids)
        if weight is not None:
            src = src * weight.float().unsqueeze(-1)
        pad = src.new_zeros(1, src.shape[1])
        return torch.cat([src, pad], 0)[inv_map].sum(dim=1).to(out_dtype)
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally biased and weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight, bias=bias, expert_ids=expert_ids)
    return padded_gather_reduce(src, inv_map, weight, bias=bias, expert_ids=expert_ids)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * (expert_out[j] + bias[e[j]])`` for ``j = inv_map[r, k]``. Numerically the eager
    ``(expert_out + bias[e]) * w`` then padded gather-sum, without materializing the gathered bias or biased output."""

    @staticmethod
    def forward(
        ctx,
        expert_out,
        weights,
        sorted_token_idx,
        inv_map,
        bias=None,
        expert_ids=None,
        offs=None,
    ):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        has_bias = bias is not None
        if has_bias:
            bias = bias.contiguous()
            expert_ids = expert_ids.contiguous()
            offs = offs.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.has_bias = has_bias
        ctx.bias_grad = has_bias and ctx.needs_input_grad[4]
        ctx.num_experts = bias.shape[0] if has_bias else 0
        ctx.bias_dtype = bias.dtype if has_bias else None
        ctx.save_for_backward(
            expert_out if ctx.weight_grad else None,
            weights,
            sorted_token_idx.contiguous(),
            bias if (has_bias and ctx.weight_grad) else None,
            expert_ids if (has_bias and ctx.weight_grad) else None,
            offs if has_bias else None,
        )
        return gather_reduce_rows(expert_out, inv_map, weights, bias=bias, expert_ids=expert_ids)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx, bias, expert_ids, offs = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            grad_bias = (
                segmented_sum_by_offs(grad_expert, offs, ctx.num_experts, out_dtype=ctx.bias_dtype)
                if ctx.bias_grad
                else None
            )
            if not ctx.weight_grad:
                return grad_expert, None, None, None, grad_bias, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            y = expert_out.to(accumulate)
            if bias is not None:
                y = y + bias.to(accumulate).index_select(0, expert_ids)
            grad_weights = (gathered.to(accumulate) * y).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None, grad_bias, None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if not ctx.has_bias:
            if n_sorted:
                _weighted_unpermute_bwd_kernel[(n_sorted,)](
                    grad_out,
                    expert_out if ctx.weight_grad else grad_expert,
                    weights,
                    sorted_token_idx,
                    grad_expert,
                    grad_weights,
                    hidden,
                    grad_out.stride(0),
                    int(ctx.weight_grad),
                    BLOCK_H=_BLOCK_H,
                )
            return (
                grad_expert,
                grad_weights.to(weights.dtype) if ctx.weight_grad else None,
                None,
                None,
                None,
                None,
                None,
            )
        if n_sorted == 0 or ctx.num_experts == 0:
            grad_bias = (
                torch.zeros((ctx.num_experts, hidden), device=grad_out.device, dtype=ctx.bias_dtype)
                if ctx.bias_grad
                else None
            )
            return (
                grad_expert,
                grad_weights.to(weights.dtype) if ctx.weight_grad else None,
                None,
                None,
                grad_bias,
                None,
                None,
            )
        has_bias_in_bwd = bias is not None
        num_splits = max(1, min(16, (n_sorted // ctx.num_experts) // 32))
        if ctx.bias_grad:
            db_out = torch.empty((ctx.num_experts, num_splits, hidden), device=grad_out.device, dtype=torch.float32)
        else:
            db_out = grad_expert
        _weighted_unpermute_bwd_bias_kernel[(ctx.num_experts, num_splits)](
            grad_out,
            expert_out if ctx.weight_grad else grad_expert,
            weights,
            sorted_token_idx,
            bias if has_bias_in_bwd else grad_expert,
            offs,
            grad_expert,
            grad_weights,
            db_out,
            hidden,
            grad_out.stride(0),
            int(ctx.weight_grad),
            num_splits,
            HAS_BIAS=has_bias_in_bwd,
            COMPUTE_DB=ctx.bias_grad,
            BLOCK_H=_BLOCK_H,
        )
        grad_bias = (
            (db_out.squeeze(1).to(ctx.bias_dtype) if num_splits == 1 else db_out.sum(dim=1).to(ctx.bias_dtype))
            if ctx.bias_grad
            else None
        )
        return (
            grad_expert,
            grad_weights.to(weights.dtype) if ctx.weight_grad else None,
            None,
            None,
            grad_bias,
            None,
            None,
        )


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
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
