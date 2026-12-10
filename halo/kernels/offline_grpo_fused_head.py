"""Fused sequence-chunked selective target-token log-prob head for Full-GC Offline GRPO."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

from halo.kernels.fp32_matmul import mm_fp32

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

if triton is not None:
    @triton.jit
    def _tanh(x):
        e2x = tl.exp(-2.0 * tl.abs(x))
        return tl.where(x >= 0.0, (1.0 - e2x) / (1.0 + e2x), (e2x - 1.0) / (1.0 + e2x))

    @triton.jit
    def _xform(z, bias_ptr, idx, mask, logit_scale, softcap, HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_SOFTCAP: tl.constexpr):
        if HAS_BIAS:
            z = z + tl.load(bias_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            z = z * logit_scale
        return _tanh(z / softcap) * softcap if HAS_SOFTCAP else z

    @triton.jit(do_not_specialize=["stride_r", "n_cols"])
    def _sel_lse_fwd_kernel(
        logits_ptr, bias_ptr, targets_ptr, logps_ptr, logz_ptr, ent_ptr, inv_t, logit_scale, softcap, stride_r, n_cols,
        HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_SOFTCAP: tl.constexpr, COMPUTE_ENT: tl.constexpr, BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_ptr, t_idx = logits_ptr + row * stride_r, tl.load(targets_ptr + row).to(tl.int64)
        m, s, sz = -float("inf"), 0.0, 0.0
        for start in range(0, n_cols, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < n_cols
            z = tl.where(mask, _xform(tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32), bias_ptr, offs, mask, logit_scale, softcap, HAS_BIAS, HAS_SCALE, HAS_SOFTCAP) * inv_t, -float("inf"))
            m_new = tl.maximum(m, tl.max(z, axis=0))
            rescale, ex = tl.exp(m - m_new), tl.where(mask, tl.exp(z - m_new), 0.0)
            s = s * rescale + tl.sum(ex, axis=0)
            if COMPUTE_ENT:
                sz = sz * rescale + tl.sum(tl.where(mask, ex * z, 0.0), axis=0)
            m = m_new
        log_z = m + tl.log(s)
        tz = _xform(tl.load(row_ptr + t_idx).to(tl.float32), bias_ptr, t_idx, True, logit_scale, softcap, HAS_BIAS, HAS_SCALE, HAS_SOFTCAP)
        tl.store(logz_ptr + row, log_z)
        tl.store(logps_ptr + row, tz * inv_t - log_z)
        if COMPUTE_ENT:
            tl.store(ent_ptr + row, log_z - sz / s)

    @triton.jit(do_not_specialize=["stride_in", "stride_out", "n_cols"])
    def _sel_lse_bwd_kernel(
        logits_ptr, bias_ptr, targets_ptr, logz_ptr, grad_ptr, out_ptr, inv_t, logit_scale, softcap, stride_in, stride_out, n_cols,
        HAS_BIAS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_SOFTCAP: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        z = tl.load(logits_ptr + row * stride_in + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            z = z + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            z = z * logit_scale
        tanh_v = _tanh(z / softcap) if HAS_SOFTCAP else 0.0
        z = tanh_v * softcap if HAS_SOFTCAP else z
        g = tl.load(grad_ptr + row).to(tl.float32)
        d = (tl.where(offs == tl.load(targets_ptr + row).to(tl.int64), g, 0.0) - g * tl.exp(z * inv_t - tl.load(logz_ptr + row))) * inv_t
        d = d * (1.0 - tanh_v * tanh_v) if HAS_SOFTCAP else d
        d = d * logit_scale if HAS_SCALE else d
        tl.store(out_ptr + row * stride_out + offs, d.to(tl.bfloat16) if OUT_BF16 else d.to(tl.float16), mask=mask)

def _choose_chunk_rows(n_rows: int, vocab: int, device: torch.device, fp32_logits: bool) -> tuple[int, bool]:
    if n_rows <= 0:
        return 1, True
    total = int(torch.cuda.get_device_properties(device).total_memory)
    usable = max(0, total - int(torch.cuda.memory_allocated(device)) - (max(1024**3, total // 6) if total >= 24 * 1024**3 else max(512 * 1024**2, total // 8)))
    cap = min(total // 4, usable // 2) if total >= 40 * 1024**3 else (min(4 * 1024**3, usable // 2) if total >= 24 * 1024**3 else min(2048 * 1024**2, usable // 2))
    if int(n_rows * vocab * (6 if fp32_logits else 2)) <= cap:
        return n_rows, True
    budget = min(512 * 1024**2, max(128 * 1024**2, usable // 4))
    return max(64, min(n_rows, budget // max(vocab * (4 if fp32_logits else 2), 1))), False

def _forward_sweep(hc, wc, bc, tc, inv_t, logit_scale, softcap, compute_ent, fp32_logits, save_single: bool):
    n_rows, vocab = hc.shape[0], wc.shape[0]
    logps, logz, ent = torch.empty((n_rows,), device=hc.device, dtype=torch.float32), torch.empty((n_rows,), device=hc.device, dtype=torch.float32), torch.zeros((n_rows,), device=hc.device, dtype=torch.float32)
    chunk_rows, keep_single = _choose_chunk_rows(n_rows, vocab, hc.device, fp32_logits)
    keep_single, saved, has_b = keep_single and save_single, hc.new_empty((0,)), (fp32_logits and bc is not None)
    for s in range(0, n_rows, chunk_rows):
        e = min(s + chunk_rows, n_rows)
        logits = mm_fp32(hc[s:e], wc.t()) if fp32_logits else F.linear(hc[s:e], wc, bc)
        _sel_lse_fwd_kernel[(e - s,)](logits, bc if has_b else logits, tc[s:e], logps[s:e], logz[s:e], ent[s:e] if compute_ent else logz[s:e], float(inv_t), 1.0 if logit_scale is None else float(logit_scale), 1.0 if softcap is None else float(softcap), logits.stride(0), vocab, HAS_BIAS=has_b, HAS_SCALE=logit_scale is not None, HAS_SOFTCAP=softcap is not None, COMPUTE_ENT=compute_ent, BLOCK_V=4096, num_warps=8)
        if keep_single:
            saved = logits
        else:
            del logits
    return logps, logz, ent, saved, chunk_rows, keep_single

class _FusedChunkedSelectiveLogProbs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, inv_t, logit_scale, softcap, compute_ent, fp32_logits):
        hc, wc, tc = hidden.contiguous(), weight.contiguous(), targets.contiguous()
        bc = None if bias is None else (bias.detach().float().contiguous() if fp32_logits else bias.contiguous())
        logps, logz, ent, saved, chunk_rows, keep_single = _forward_sweep(hc, wc, bc, tc, inv_t, logit_scale, softcap, compute_ent, fp32_logits, True)
        ctx.save_for_backward(hc, wc, tc, logz, saved, hc.new_empty((0,)) if bc is None else bc)
        ctx.meta = (bc is not None, keep_single, chunk_rows, inv_t, logit_scale, softcap, fp32_logits)
        ctx.mark_non_differentiable(ent)
        return logps, ent

    @staticmethod
    def backward(ctx, grad_logps, _grad_ent):
        hc, wc, tc, logz, saved, bc_saved = ctx.saved_tensors
        has_b, keep_single, chunk_rows, inv_t, logit_scale, softcap, fp32_logits = ctx.meta
        bc, gc, n_rows, vocab = (bc_saved if has_b else None), grad_logps.contiguous(), hc.shape[0], wc.shape[0]
        need_h, need_w, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        dh = torch.empty_like(hc) if need_h else None
        dw = torch.zeros_like(wc) if (need_w and not keep_single) else None
        db = torch.zeros((vocab,), device=hc.device, dtype=torch.float32) if (need_b and bc is not None and not keep_single) else None
        has_bk, grid_v, out_bf16 = (fp32_logits and bc is not None), triton.cdiv(vocab, 2048), hc.dtype == torch.bfloat16
        dlog_buf = torch.empty((min(chunk_rows, max(1, n_rows)), vocab), device=hc.device, dtype=hc.dtype) if (fp32_logits and n_rows > 0) else None
        for s in range(0, n_rows, chunk_rows):
            e = min(s + chunk_rows, n_rows)
            logits = saved if keep_single else (mm_fp32(hc[s:e], wc.t()) if fp32_logits else F.linear(hc[s:e], wc, bc))
            out_buf = dlog_buf[: e - s] if fp32_logits else logits
            _sel_lse_bwd_kernel[(e - s, grid_v)](logits, bc if has_bk else logits, tc[s:e], logz[s:e], gc[s:e], out_buf, float(inv_t), 1.0 if logit_scale is None else float(logit_scale), 1.0 if softcap is None else float(softcap), logits.stride(0), out_buf.stride(0), vocab, HAS_BIAS=has_bk, HAS_SCALE=logit_scale is not None, HAS_SOFTCAP=softcap is not None, OUT_BF16=out_bf16, BLOCK_V=2048, num_warps=8)
            if fp32_logits:
                del logits
            if dh is not None:
                torch.matmul(out_buf, wc, out=dh[s:e])
            if need_w:
                dw = torch.matmul(out_buf.t(), hc[s:e]) if keep_single else dw.addmm_(out_buf.t(), hc[s:e])
            if need_b and bc is not None:
                db = out_buf.sum(dim=0, dtype=torch.float32) if keep_single else db.add_(out_buf.sum(dim=0, dtype=torch.float32))
            if not fp32_logits and not keep_single:
                del logits
        return dh, dw, (db.to(bc.dtype) if db is not None else None), None, None, None, None, None, None

def fused_chunked_selective_logprobs(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, bias: torch.Tensor | None = None, *, temperature: float = 1.0, logit_scale: float | None = None, softcap: float | None = None, compute_entropy: bool = False, fp32_logits: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not torch.is_grad_enabled() and not hidden.requires_grad and not weight.requires_grad:
        bc = None if bias is None else (bias.detach().float().contiguous() if fp32_logits else bias.contiguous())
        logps, _, ent, *_ = _forward_sweep(hidden.contiguous(), weight.contiguous(), bc, targets.contiguous(), 1.0 / temperature, logit_scale, softcap, compute_entropy, fp32_logits, False)
        return logps, (ent if compute_entropy else None)
    logps, ent = _FusedChunkedSelectiveLogProbs.apply(hidden, weight, bias, targets, 1.0 / temperature, logit_scale, softcap, compute_entropy, fp32_logits)
    return logps, (ent if compute_entropy else None)

def supports_fused_chunked_selective_logprobs(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> bool:
    return triton is not None and hidden.is_cuda and hidden.dtype in _SUPPORTED_DTYPES and weight.dtype == hidden.dtype and hidden.dim() == 2 and targets.dim() == 1


_primed_fused_head: set[tuple[int, torch.dtype, int]] = set()


def prime_offline_grpo_fused_head(device: torch.device, dtype: torch.dtype, vocab_size: int, hidden_dim: int = 64) -> None:
    hidden_dim = min(int(hidden_dim), 64)
    if triton is None or device.type != 'cuda' or dtype not in _SUPPORTED_DTYPES or vocab_size <= 0:
        return
    key = (device.index if device.index is not None else 0, dtype, vocab_size)
    if key in _primed_fused_head:
        return
    with torch.enable_grad():
        h = torch.zeros((2, hidden_dim), device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros((vocab_size, hidden_dim), device=device, dtype=dtype, requires_grad=True)
        t = torch.zeros((2,), device=device, dtype=torch.long)
        lp, _ = fused_chunked_selective_logprobs(h, w, t, fp32_logits=False)
        lp.sum().backward()
    _primed_fused_head.add(key)
