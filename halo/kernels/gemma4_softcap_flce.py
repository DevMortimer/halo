"""Register-fused Triton softcapped chunked linear cross-entropy for Gemma 4 (tanh(z / softcap) * softcap)."""

from __future__ import annotations

import functools
import importlib

import torch
import torch.nn.functional as F

from halo.env import softcap_flce_enabled
from halo.kernels.active_token_flce import resolve_active_token_slice, zero_loss_with_grad
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Dynamic transient [chunk, V] logit budget: 256 MiB floor preserves OOM rescue on 8 GB GPUs and 16k/32k sweeps;
# scales up to 4 GiB on >=24 GiB GPUs (chunk<=8192 at V=262144 bf16) so 1k..8k active tokens run in 1 fast chunk.
_FLCE_TARGET_LOGIT_BYTES = 256 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_SMALL = 2 * 1024 * 1024 * 1024
_FLCE_MAX_LOGIT_BYTES_LARGE = 4 * 1024 * 1024 * 1024
_LARGE_GPU_VRAM_BYTES = 24 * 1024 * 1024 * 1024


def gemma_softcap_flce_enabled() -> bool:
    return softcap_flce_enabled()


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


def _chunk_rows(
    num_tokens: int,
    vocab_size: int,
    elem_bytes: int,
    device: torch.device | None = None,
) -> int:
    budget = _flce_logit_budget_bytes(device)
    raw = budget // max(vocab_size * max(elem_bytes, 1), 1)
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
def _get_triton_kernels():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")
    libdevice = importlib.import_module("triton.language.extra.libdevice")

    @triton.jit
    def _softcap_ce_inplace_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        pred_ptr,
        grad_scale_ptr,
        stride_row,
        n_cols,
        ignore_index,
        softcap,
        inv_softcap,
        HAS_SOFTCAP: tl.constexpr,
        NEED_GRAD: tl.constexpr,
        RETURN_PRED: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        target = tl.load(targets_ptr + row).to(tl.int64)
        row_ptr = logits_ptr + row * stride_row
        out_dtype = logits_ptr.dtype.element_ty

        if target == ignore_index:
            tl.store(loss_ptr + row, 0.0)
            if RETURN_PRED:
                tl.store(pred_ptr + row, -1)
            if NEED_GRAD:
                zeros = tl.zeros((BLOCK_V,), dtype=out_dtype)
                for col_start in range(0, n_cols, BLOCK_V):
                    cols = col_start + tl.arange(0, BLOCK_V)
                    mask = cols < n_cols
                    tl.store(row_ptr + cols, zeros, mask=mask)
            return

        # Direct scalar load for target logit (avoids scanning every tile for target).
        z_t = tl.load(row_ptr + target).to(tl.float32)
        if HAS_SOFTCAP:
            q_t = (z_t / softcap).to(out_dtype).to(tl.float32)
            t_t = libdevice.tanh(q_t).to(out_dtype).to(tl.float32)
            target_logit = (t_t * softcap).to(out_dtype).to(tl.float32)
        else:
            target_logit = z_t

        # Pass 1: streaming online max + sum(exp) + optional argmax, matching Gemma 4's dtype-stepped softcap in registers.
        m = tl.full((), float("-inf"), dtype=tl.float32)
        d = tl.zeros((), dtype=tl.float32)
        best_val = tl.full((), float("-inf"), dtype=tl.float32)
        best_idx = tl.full((), -1, dtype=tl.int64)

        for col_start in range(0, n_cols, BLOCK_V):
            cols = col_start + tl.arange(0, BLOCK_V)
            mask = cols < n_cols
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                q = (z / softcap).to(out_dtype).to(tl.float32)
                t = libdevice.tanh(q).to(out_dtype).to(tl.float32)
                s = (t * softcap).to(out_dtype).to(tl.float32)
            else:
                s = z
            s_masked = tl.where(mask, s, float("-inf"))
            block_max = tl.max(s_masked, axis=0)
            m_new = tl.maximum(m, block_max)
            d = d * tl.exp(m - m_new) + tl.sum(tl.where(mask, tl.exp(s_masked - m_new), 0.0), axis=0)
            m = m_new

            if RETURN_PRED:
                better = block_max > best_val
                local_arg = tl.argmax(s_masked, axis=0).to(tl.int64)
                best_idx = tl.where(better, col_start + local_arg, best_idx)
                best_val = tl.where(better, block_max, best_val)

        lse = m + tl.log(d)
        tl.store(loss_ptr + row, lse - target_logit)
        if RETURN_PRED:
            tl.store(pred_ptr + row, best_idx)

        # Pass 2: fuse softmax gradient with softcap Jacobian (1 - tanh(z / softcap)^2) and loss scale in registers. Under a
        # softcap the gradient rounds to the logits dtype after each step autograd takes it through the stock head (float
        # cast, multiply, tanh, divide), so a bf16 run's logit gradient is the stock path's, not a once-rounded closer one.
        if NEED_GRAD:
            grad_scale = tl.load(grad_scale_ptr).to(tl.float32)
            for col_start in range(0, n_cols, BLOCK_V):
                cols = col_start + tl.arange(0, BLOCK_V)
                mask = cols < n_cols
                z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_SOFTCAP:
                    q = (z / softcap).to(out_dtype).to(tl.float32)
                    t = libdevice.tanh(q).to(out_dtype).to(tl.float32)
                    s = (t * softcap).to(out_dtype).to(tl.float32)
                else:
                    s = z
                p = tl.exp(s - lse)
                is_target = cols.to(tl.int64) == target
                ds = (p - tl.where(is_target, 1.0, 0.0)) * grad_scale
                if HAS_SOFTCAP:
                    g = ds.to(out_dtype).to(tl.float32)
                    g = (g * softcap).to(out_dtype).to(tl.float32)
                    g = (g * (1.0 - t * t)).to(out_dtype).to(tl.float32)
                    dz = g / softcap
                else:
                    dz = ds
                tl.store(row_ptr + cols, dz.to(out_dtype), mask=mask)

    @triton.jit
    def _scale_fp32_kernel(x_ptr, scale_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        s = tl.load(scale_ptr).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, x * s, mask=mask)

    @triton.jit
    def _scale_inplace_if_not_one_kernel(x_ptr, scale_ptr, n_elements, BLOCK: tl.constexpr):
        s = tl.load(scale_ptr).to(tl.float32)
        if s == 1.0:
            return
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(x_ptr + offs, x * s, mask=mask)

    return _softcap_ce_inplace_kernel, _scale_fp32_kernel, _scale_inplace_if_not_one_kernel


def _scale_tensor_fp32(x: torch.Tensor, scale: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if not x.is_cuda or x.numel() == 0:
        return (x.float() * scale.float()).to(target_dtype)
    xc = x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    out = torch.empty(xc.shape, dtype=target_dtype, device=xc.device)
    n = xc.numel()
    block = 1024
    _, scale_kernel, _ = _get_triton_kernels()
    scale_kernel[((n + block - 1) // block,)](xc, sc, out, n, BLOCK=block)
    return out


def _scale_inplace_if_not_one(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.numel() == 0:
        return x * scale.to(dtype=x.dtype, device=x.device)
    xc = x.contiguous()
    sc = scale.to(device=xc.device, dtype=torch.float32).contiguous()
    n = xc.numel()
    block = 1024
    _, _, inplace_kernel = _get_triton_kernels()
    inplace_kernel[((n + block - 1) // block,)](xc, sc, n, BLOCK=block)
    return xc


class _RegisterFusedSoftcapFLCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: torch.Tensor | None,
        softcap: float | None,
        ignore_index: int,
        reduction: str,
        denom: torch.Tensor | float | None,
        return_predicted_tokens: bool,
        active_idx: torch.Tensor | None = None,
        active_count: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        ce_kernel, _, _ = _get_triton_kernels()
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
        t_work = target.contiguous()

        # Zero-sync active-token compaction using CPU-precomputed indices when available.
        if active_idx is not None:
            valid_idx = active_idx
            n_active = int(active_count) if active_count is not None else int(valid_idx.numel())
            compacted = n_active < num_tokens
        else:
            valid_idx = None
            n_active = num_tokens
            compacted = False

        if denom is not None:
            d_t = (
                denom.to(device=device, dtype=torch.float32)
                if isinstance(denom, torch.Tensor)
                else torch.tensor(float(denom), device=device, dtype=torch.float32)
            )
            inv_scale = torch.where(d_t > 0, d_t.reciprocal(), d_t.new_zeros(()))
            has_scale = True
        elif reduction == "mean":
            if active_count is not None:
                inv_scale = hidden.new_full((), 1.0 / max(active_count, 1), dtype=torch.float32)
            else:
                vc = (t_work != ignore_index).sum(dtype=torch.float32)
                inv_scale = torch.where(vc > 0, vc.reciprocal(), vc.new_zeros(()))
            has_scale = True
        else:
            inv_scale = torch.ones((), device=device, dtype=torch.float32)
            has_scale = False

        h_active = h_work.index_select(0, valid_idx) if compacted else h_work
        t_active = t_work.index_select(0, valid_idx) if compacted else t_work

        chunk_size = _chunk_rows(n_active, vocab_size, max(compute_dtype.itemsize, 1), device=device)
        num_chunks = (n_active + chunk_size - 1) // chunk_size

        # Fold inv_scale into dz in registers for fp32/bf16 (full 8-bit exponent range; matches PyTorch backward order
        # and avoids separate dX/dW/db scaling passes). Keep fp16 unscaled until after GEMMs to avoid fp16 underflow.
        fuse_scale_in_ce = has_scale and compute_dtype != torch.float16
        ce_grad_scale = inv_scale if fuse_scale_in_ce else torch.ones((), device=device, dtype=torch.float32)

        grad_input_active = (
            torch.empty((n_active, hidden_size), dtype=compute_dtype, device=device) if need_dx else None
        )
        # BF16 keeps FP32 exponent range and Tensor Core addmm accumulates each chunk in FP32, avoiding a 3-4 GiB
        # FP32 grad_weight allocation and halved HBM bandwidth at V=262,144.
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

        loss_1d = torch.empty(n_active, dtype=torch.float32, device=device)
        pred_active = torch.empty(n_active, dtype=torch.int64, device=device) if return_predicted_tokens else None
        logits_buf = torch.empty((chunk_size, vocab_size), dtype=compute_dtype, device=device)

        block_v = min(4096, 1 << (max(64, vocab_size) - 1).bit_length())
        num_warps = 4 if block_v <= 1024 else 8
        has_softcap = softcap is not None
        softcap_val = float(softcap) if has_softcap else 1.0
        inv_softcap_val = (1.0 / softcap_val) if has_softcap else 1.0

        for ci in range(num_chunks):
            start = ci * chunk_size
            end = min(start + chunk_size, n_active)
            rows = end - start
            hc = h_active[start:end]
            tc = t_active[start:end]
            lc = logits_buf[:rows]
            torch.mm(hc, w_work.t(), out=lc)
            if b_work is not None:
                lc.add_(b_work)

            ce_kernel[(rows,)](
                lc,
                tc,
                loss_1d[start:end],
                pred_active[start:end] if pred_active is not None else loss_1d,
                ce_grad_scale,
                lc.stride(0),
                vocab_size,
                int(ignore_index),
                softcap_val,
                inv_softcap_val,
                HAS_SOFTCAP=has_softcap,
                NEED_GRAD=need_grad,
                RETURN_PRED=return_predicted_tokens,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )

            if grad_input_active is not None:
                torch.mm(lc, w_work, out=grad_input_active[start:end])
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
            if grad_bias is not None:
                grad_bias.add_(lc.sum(dim=0, dtype=torch.float32))

        del logits_buf

        need_post_scale = has_scale and not fuse_scale_in_ce
        grad_input = None
        if grad_input_active is not None:
            if need_post_scale:
                grad_input_active = _scale_tensor_fp32(grad_input_active, inv_scale, out_dtype=hidden.dtype)
            elif grad_input_active.dtype != hidden.dtype:
                grad_input_active = grad_input_active.to(hidden.dtype)
            if compacted:
                grad_input = torch.zeros((num_tokens, hidden_size), dtype=hidden.dtype, device=device)
                grad_input.index_copy_(0, valid_idx, grad_input_active)
            else:
                grad_input = grad_input_active

        if grad_weight is not None:
            if grad_weight.dtype != weight.dtype:
                if need_post_scale:
                    grad_weight = _scale_tensor_fp32(grad_weight, inv_scale, out_dtype=weight.dtype)
                else:
                    grad_weight = grad_weight.to(weight.dtype)
            elif need_post_scale:
                grad_weight = _scale_inplace_if_not_one(grad_weight, inv_scale)

        if grad_bias is not None:
            if need_post_scale:
                grad_bias = _scale_tensor_fp32(grad_bias, inv_scale, out_dtype=bias.dtype)
            elif grad_bias.dtype != bias.dtype:
                grad_bias = grad_bias.to(bias.dtype)

        pred_1d = None
        if pred_active is not None:
            if compacted:
                pred_1d = torch.full((num_tokens,), -1, dtype=torch.int64, device=device)
                pred_1d.index_copy_(0, valid_idx, pred_active)
            else:
                pred_1d = pred_active
            ctx.mark_non_differentiable(pred_1d)

        loss = loss_1d.sum() * inv_scale
        ctx.save_for_backward(grad_input, grad_weight, grad_bias)
        return loss, pred_1d

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_pred: torch.Tensor | None):
        grad_input, grad_weight, grad_bias = ctx.saved_tensors
        gl_f32 = grad_loss.to(torch.float32)
        return (
            None if grad_input is None else _scale_inplace_if_not_one(grad_input, gl_f32),
            None if grad_weight is None else _scale_inplace_if_not_one(grad_weight, gl_f32),
            None,
            None if grad_bias is None else _scale_inplace_if_not_one(grad_bias, gl_f32),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def register_fused_softcap_flce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    softcap: float | None = 30.0,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduction: str = "sum",
    denom: torch.Tensor | float | None = None,
    return_predicted_tokens: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked linear cross-entropy with register-fused ``softcap * tanh(z / softcap)`` fwd/bwd on CUDA."""
    if reduction not in ("sum", "mean"):
        raise ValueError(f"Unsupported reduction {reduction!r}; expected 'sum' or 'mean'")
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = target.reshape(-1)
    if not hidden.is_cuda or flat_h.shape[0] == 0:
        logits = F.linear(flat_h, weight, bias)
        if softcap is not None:
            logits = logits / softcap
            logits = torch.tanh(logits)
            logits = logits * softcap
        logits_f32 = logits.float()
        ce_reduction = "sum" if denom is not None else reduction
        loss = F.cross_entropy(logits_f32, flat_t, ignore_index=ignore_index, reduction=ce_reduction)
        if denom is not None:
            d_f32 = (
                denom.to(device=loss.device, dtype=torch.float32) if isinstance(denom, torch.Tensor) else float(denom)
            )
            loss = loss / d_f32
        preds = None
        if return_predicted_tokens:
            preds = torch.where(flat_t == ignore_index, -1, logits_f32.argmax(dim=-1))
        return loss, preds
    flat_t_c = flat_t.contiguous()
    active_idx, active_count, is_empty = resolve_active_token_slice(
        flat_t_c.numel(), flat_t_c, ignore_index, device=flat_h.device
    )
    if is_empty:
        loss = zero_loss_with_grad(flat_h, weight, bias)
        preds = (
            torch.full((flat_t_c.numel(),), -1, dtype=torch.int64, device=flat_h.device)
            if return_predicted_tokens
            else None
        )
        return loss, preds
    return _RegisterFusedSoftcapFLCE.apply(
        flat_h.contiguous(),
        weight.contiguous(),
        flat_t_c,
        None if bias is None else bias.contiguous(),
        softcap,
        ignore_index,
        reduction,
        denom,
        return_predicted_tokens,
        active_idx,
        active_count,
    )


@functools.lru_cache(maxsize=1)
def _get_softcap_logp_kernels():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")
    libdevice = importlib.import_module("triton.language.extra.libdevice")

    @triton.jit
    def _softcap_logp_fwd_kernel(
        logits_ptr,
        targets_ptr,
        logp_ptr,
        lse_ptr,
        stride_row,
        n_cols,
        softcap,
        inv_softcap,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        target = tl.load(targets_ptr + row).to(tl.int64)
        row_ptr = logits_ptr + row * stride_row
        out_dtype = logits_ptr.dtype.element_ty

        m = tl.full((), float("-inf"), dtype=tl.float32)
        d = tl.zeros((), dtype=tl.float32)
        target_logit = tl.zeros((), dtype=tl.float32)

        for col_start in range(0, n_cols, BLOCK_V):
            cols = col_start + tl.arange(0, BLOCK_V)
            mask = cols < n_cols
            z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            # Match Gemma4ForConditionalGeneration's three bf16 softcap steps in registers (zero extra HBM passes).
            q = (z / softcap).to(out_dtype).to(tl.float32)
            t = libdevice.tanh(q).to(out_dtype).to(tl.float32)
            s = (t * softcap).to(out_dtype).to(tl.float32)
            s_masked = tl.where(mask, s, float("-inf"))
            block_max = tl.max(s_masked, axis=0)
            m_new = tl.maximum(m, block_max)
            d = d * tl.exp(m - m_new) + tl.sum(tl.where(mask, tl.exp(s_masked - m_new), 0.0), axis=0)
            m = m_new
            is_target = mask & (cols.to(tl.int64) == target)
            target_logit += tl.sum(tl.where(is_target, s, 0.0), axis=0)

        lse = m + tl.log(d)
        tl.store(lse_ptr + row, lse)
        tl.store(logp_ptr + row, target_logit - lse)

    @triton.jit
    def _softcap_logp_bwd_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        grad_logp_ptr,
        grad_logits_ptr,
        stride_in,
        stride_out,
        n_cols,
        softcap,
        inv_softcap,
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
            q = (z / softcap).to(out_dtype).to(tl.float32)
            t_f32 = libdevice.tanh(q)
            s = (t_f32.to(out_dtype).to(tl.float32) * softcap).to(out_dtype).to(tl.float32)
            p = tl.exp(s - lse)
            is_target = cols.to(tl.int64) == target
            ds = tl.where(is_target, g * (1.0 - p), -g * p)
            dz = ds * (1.0 - t_f32 * t_f32)
            tl.store(out_ptr + cols, dz.to(out_dtype), mask=mask)

    return _softcap_logp_fwd_kernel, _softcap_logp_bwd_kernel


class _FusedSoftcapSelectiveLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        raw_logits: torch.Tensor,
        targets: torch.Tensor,
        softcap: float,
        inplace_bwd: bool,
    ) -> torch.Tensor:
        fwd_kernel, _ = _get_softcap_logp_kernels()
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
                float(softcap),
                1.0 / float(softcap),
                BLOCK_V=block_v,
                num_warps=8,
            )
        ctx.save_for_backward(logits, t, lse)
        ctx.softcap = float(softcap)
        ctx.block_v = block_v
        ctx.inplace_bwd = bool(inplace_bwd) and (logits is raw_logits)
        return logp

    @staticmethod
    def backward(ctx, grad_logp: torch.Tensor):
        _, bwd_kernel = _get_softcap_logp_kernels()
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
                ctx.softcap,
                1.0 / ctx.softcap,
                BLOCK_V=ctx.block_v,
                num_warps=8,
            )
        return grad_out, None, None, None


def fused_softcap_selective_log_softmax(
    raw_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    softcap: float,
    inplace_bwd: bool = False,
) -> torch.Tensor:
    """Single-pass Triton ``selective_log_softmax(softcap * tanh(z / softcap), targets)`` with zero intermediate
    ``[N, V]`` softcap planes and optional in-place backward over ``raw_logits``."""
    return _FusedSoftcapSelectiveLogSoftmax.apply(raw_logits, targets, float(softcap), inplace_bwd)
