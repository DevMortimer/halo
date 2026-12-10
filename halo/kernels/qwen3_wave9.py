from __future__ import annotations

import functools

import torch

from halo.kernels.fast_launch import _fast_launch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@functools.lru_cache(maxsize=16)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.lru_cache(maxsize=1)
def _get_kernels():
    if triton is None or tl is None:
        raise RuntimeError("Triton is required for Qwen3 Wave 9 CUDA kernels")

    @triton.jit
    def _to_bf16_rn(x):
        return tl.inline_asm_elementwise(
            "cvt.rn.bf16.f32 $0, $1;", "=h,f", [x], dtype=tl.bfloat16, is_pure=True, pack=1
        )

    @triton.jit
    def _cast_out(val, out_ptr, OUT_BF16: tl.constexpr):
        if OUT_BF16:
            return _to_bf16_rn(val)
        return val.to(out_ptr.dtype.element_ty)

    @triton.jit(
        do_not_specialize=[
            "S", "sq_b", "sq_s", "sq_h", "sk_b", "sk_s", "sk_h", "sc_b", "sc_s", "ss_b", "ss_s",
        ]
    )
    def _qwen3_qk_norm_rope_fwd_kernel(
        q_ptr, k_ptr, qw_ptr, kw_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr, qrstd_ptr, krstd_ptr,
        sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sc_b, sc_s, ss_b, ss_s,
        S, HQ, HK, HALF, inv_d, eps,
        MATCH_BF16: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        bs = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = bs // S
        s = bs - b * S
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF
        is_q = h < HQ
        hh = h if is_q else (h - HQ)
        x_base = (q_ptr + b * sq_b + s * sq_s + hh * sq_h) if is_q else (k_ptr + b * sk_b + s * sk_s + hh * sk_h)
        w_ptr = qw_ptr if is_q else kw_ptr

        full_offs = tl.arange(0, 2 * BLOCK_HALF)
        x_full = tl.load(x_base + full_offs, mask=full_offs < 2 * HALF, other=0.0).to(tl.float32)
        var = tl.sum(x_full * x_full, axis=0) * inv_d
        rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
        if is_q:
            tl.store(qrstd_ptr + bs * HQ + hh, rstd)
        else:
            tl.store(krstd_ptr + bs * HK + hh, rstd)

        x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + offs + HALF, mask=mask, other=0.0).to(tl.float32)

        if OUT_BF16:
            y1f = _to_bf16_rn(_to_bf16_rn(x1 * rstd).to(tl.float32) * w1).to(tl.float32)
            y2f = _to_bf16_rn(_to_bf16_rn(x2 * rstd).to(tl.float32) * w2).to(tl.float32)
        else:
            y1f = (x1 * rstd) * w1
            y2f = (x2 * rstd) * w2

        c_base = cos_ptr + b * sc_b + s * sc_s
        s_base = sin_ptr + b * ss_b + s * ss_s
        c1 = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(c_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)

        if MATCH_BF16:
            o1 = _to_bf16_rn(_to_bf16_rn(y1f * c1).to(tl.float32) + _to_bf16_rn(-y2f * s1).to(tl.float32))
            o2 = _to_bf16_rn(_to_bf16_rn(y2f * c2).to(tl.float32) + _to_bf16_rn(y1f * s2).to(tl.float32))
        else:
            o1 = _cast_out(y1f * c1 - y2f * s1, qo_ptr, OUT_BF16)
            o2 = _cast_out(y2f * c2 + y1f * s2, qo_ptr, OUT_BF16)

        o_base = (qo_ptr + ((b * HQ + hh) * S + s) * (2 * HALF)) if is_q else (ko_ptr + ((b * HK + hh) * S + s) * (2 * HALF))
        tl.store(o_base + offs, o1, mask=mask)
        tl.store(o_base + offs + HALF, o2, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "BS", "S", "rows_per_chunk",
            "sdqo_b", "sdqo_h", "sdqo_s", "sdko_b", "sdko_h", "sdko_s",
            "sq_b", "sq_s", "sq_h", "sk_b", "sk_s", "sk_h", "sc_b", "sc_s", "ss_b", "ss_s",
        ]
    )
    def _qwen3_qk_norm_rope_bwd_kernel(
        dqo_ptr, dko_ptr, q_ptr, k_ptr, qw_ptr, kw_ptr, qrstd_ptr, krstd_ptr, cos_ptr, sin_ptr,
        dq_ptr, dk_ptr, dqwp_ptr, dkwp_ptr,
        sdqo_b, sdqo_h, sdqo_s, sdko_b, sdko_h, sdko_s,
        sq_b, sq_s, sq_h, sk_b, sk_s, sk_h, sc_b, sc_s, ss_b, ss_s,
        BS, S, HQ, HK, HALF, rows_per_chunk, inv_d,
        NEED_DQW: tl.constexpr, NEED_DKW: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF
        is_q = h < HQ
        hh = h if is_q else (h - HQ)
        w_ptr = qw_ptr if is_q else kw_ptr
        w1 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + offs + HALF, mask=mask, other=0.0).to(tl.float32)

        dw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        dw2_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        r_start = pid_c * rows_per_chunk
        r_end = tl.minimum(r_start + rows_per_chunk, BS)

        for bs in range(r_start, r_end):
            b = bs // S
            s = bs - b * S
            dy_base = (dqo_ptr + b * sdqo_b + hh * sdqo_h + s * sdqo_s) if is_q else (dko_ptr + b * sdko_b + hh * sdko_h + s * sdko_s)
            dy1 = tl.load(dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)

            c_base = cos_ptr + b * sc_b + s * sc_s
            s_base = sin_ptr + b * ss_b + s * ss_s
            c1 = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
            c2 = tl.load(c_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(s_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)

            if OUT_BF16:
                g1 = _to_bf16_rn(_to_bf16_rn(dy1 * c1).to(tl.float32) + _to_bf16_rn(dy2 * s2).to(tl.float32)).to(tl.float32)
                g2 = _to_bf16_rn(_to_bf16_rn(dy2 * c2).to(tl.float32) + _to_bf16_rn(-dy1 * s1).to(tl.float32)).to(tl.float32)
            else:
                g1 = dy1 * c1 + dy2 * s2
                g2 = dy2 * c2 - dy1 * s1

            x_base = (q_ptr + b * sq_b + s * sq_s + hh * sq_h) if is_q else (k_ptr + b * sk_b + s * sk_s + hh * sk_h)
            x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load((qrstd_ptr + bs * HQ + hh) if is_q else (krstd_ptr + bs * HK + hh))

            yh1 = x1 * rstd
            yh2 = x2 * rstd
            if (is_q and NEED_DQW) or ((not is_q) and NEED_DKW):
                if OUT_BF16:
                    dw1_acc += g1 * _to_bf16_rn(yh1).to(tl.float32)
                    dw2_acc += g2 * _to_bf16_rn(yh2).to(tl.float32)
                else:
                    dw1_acc += g1 * yh1
                    dw2_acc += g2 * yh2

            if OUT_BF16:
                wg1 = _to_bf16_rn(g1 * w1).to(tl.float32)
                wg2 = _to_bf16_rn(g2 * w2).to(tl.float32)
            else:
                wg1 = g1 * w1
                wg2 = g2 * w2
            dot = (tl.sum(wg1 * x1, axis=0) + tl.sum(wg2 * x2, axis=0)) * inv_d
            r2_dot = rstd * rstd * dot
            dx1 = rstd * (wg1 - x1 * r2_dot)
            dx2 = rstd * (wg2 - x2 * r2_dot)
            dx_base = (dq_ptr + (bs * HQ + hh) * (2 * HALF)) if is_q else (dk_ptr + (bs * HK + hh) * (2 * HALF))
            tl.store(dx_base + offs, _cast_out(dx1, dq_ptr, OUT_BF16), mask=mask)
            tl.store(dx_base + offs + HALF, _cast_out(dx2, dq_ptr, OUT_BF16), mask=mask)

        if is_q and NEED_DQW:
            p_base = dqwp_ptr + (pid_c * HQ + hh) * (2 * HALF)
            tl.store(p_base + offs, dw1_acc, mask=mask)
            tl.store(p_base + offs + HALF, dw2_acc, mask=mask)
        elif (not is_q) and NEED_DKW:
            p_base = dkwp_ptr + (pid_c * HK + hh) * (2 * HALF)
            tl.store(p_base + offs, dw1_acc, mask=mask)
            tl.store(p_base + offs + HALF, dw2_acc, mask=mask)

    @triton.jit(do_not_specialize=["stride_x_row", "stride_o_row"])
    def _qwen3_rmsnorm_fwd_kernel(
        x_ptr, w_ptr, out_ptr, rstd_ptr, width, eps, stride_x_row, stride_o_row,
        OUT_BF16: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < width
        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.div_rn(tl.sum(x * x, axis=0), width.to(tl.float32))
        rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        yh = _to_bf16_rn(x * rstd).to(tl.float32) if OUT_BF16 else (x * rstd)
        tl.store(out_ptr + row * stride_o_row + cols, _cast_out(yh * w, out_ptr, OUT_BF16), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "rows_per_chunk", "stride_dy_row", "stride_x_row", "stride_dx_row"])
    def _qwen3_rmsnorm_bwd_kernel(
        dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr,
        n_rows, width, rows_per_chunk, stride_dy_row, stride_x_row, stride_dx_row, stride_dwp,
        NEED_DX: tl.constexpr, NEED_DW: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < width
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        r_start = pid_c * rows_per_chunk
        r_end = tl.minimum(r_start + rows_per_chunk, n_rows)
        inv_w = tl.div_rn(1.0, width.to(tl.float32))
        for r in range(r_start, r_end):
            dy = tl.load(dy_ptr + r * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + r * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + r)
            yh = x * rstd
            if NEED_DW:
                yh_dw = _to_bf16_rn(yh).to(tl.float32) if OUT_BF16 else yh
                dw_acc += dy * yh_dw
            if NEED_DX:
                w_dy = _to_bf16_rn(dy * w).to(tl.float32) if OUT_BF16 else (dy * w)
                c = tl.sum(w_dy * yh, axis=0) * inv_w
                dx = (w_dy - yh * c) * rstd
                tl.store(dx_ptr + r * stride_dx_row + cols, _cast_out(dx, dx_ptr, OUT_BF16), mask=mask)
        if NEED_DW:
            tl.store(dwp_ptr + pid_c * stride_dwp + cols, dw_acc, mask=mask)

    @triton.jit(do_not_specialize=["n_elements"])
    def _qwen3_silu_mul_fwd_kernel(g_ptr, u_ptr, o_ptr, n_elements, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sg = g * tl.sigmoid(g)
        if OUT_BF16:
            sg = _to_bf16_rn(sg).to(tl.float32)
        tl.store(o_ptr + offs, _cast_out(sg * u, o_ptr, OUT_BF16), mask=mask)

    @triton.jit(do_not_specialize=["n_elements"])
    def _qwen3_silu_mul_bwd_kernel(g_ptr, u_ptr, dy_ptr, dg_ptr, du_ptr, n_elements, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        sg = g * sig
        du = dy * (_to_bf16_rn(sg).to(tl.float32) if OUT_BF16 else sg)
        dg = dy * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dg_ptr + offs, _cast_out(dg, dg_ptr, OUT_BF16), mask=mask)
        tl.store(du_ptr + offs, _cast_out(du, du_ptr, OUT_BF16), mask=mask)

    @triton.jit(do_not_specialize=["stride_r"])
    def _qwen3_sel_log_softmax_fwd_kernel(
        logits_ptr, targets_ptr, logps_ptr, log_z_ptr, stride_r, n_cols: tl.constexpr, BLOCK_V: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_r
        m = -float("inf")
        s = 0.0
        for start in range(0, n_cols, BLOCK_V):
            offs = start + tl.arange(0, BLOCK_V)
            mask = offs < n_cols
            z = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            m_new = tl.maximum(m, tl.max(z, axis=0))
            s = s * tl.exp(m - m_new) + tl.sum(tl.where(mask, tl.exp(z - m_new), 0.0), axis=0)
            m = m_new
        log_z = m + tl.log(s)
        idx = tl.load(targets_ptr + row).to(tl.int64)
        tz = tl.load(row_ptr + idx).to(tl.float32)
        tl.store(logps_ptr + row, tz - log_z)
        tl.store(log_z_ptr + row, log_z)

    @triton.jit(do_not_specialize=["stride_r", "stride_gr"])
    def _qwen3_sel_log_softmax_bwd_kernel(
        logits_ptr, targets_ptr, log_z_ptr, grad_ptr, grad_logits_ptr,
        stride_r, stride_gr, n_cols: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs < n_cols
        z = tl.load(logits_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
        log_z = tl.load(log_z_ptr + row)
        g = tl.load(grad_ptr + row).to(tl.float32)
        idx = tl.load(targets_ptr + row).to(tl.int64)
        dz = g * ((offs == idx).to(tl.float32) - tl.exp(z - log_z))
        tl.store(grad_logits_ptr + row * stride_gr + offs, _cast_out(dz, grad_logits_ptr, OUT_BF16), mask=mask)

    @triton.jit(do_not_specialize=['stride_x', 'stride_r', 'stride_a', 'stride_o'])
    def _qwen3_add_rmsnorm_fwd_kernel(
        x_ptr, res_ptr, w_ptr, add_out_ptr, norm_out_ptr, rstd_ptr, width, eps,
        stride_x, stride_r, stride_a, stride_o, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < width
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        added = _to_bf16_rn(x + r).to(tl.float32) if OUT_BF16 else (x + r)
        tl.store(add_out_ptr + row * stride_a + cols, _cast_out(added, add_out_ptr, OUT_BF16), mask=mask)
        var = tl.div_rn(tl.sum(added * added, axis=0), width.to(tl.float32))
        rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        yh = _to_bf16_rn(added * rstd).to(tl.float32) if OUT_BF16 else (added * rstd)
        tl.store(norm_out_ptr + row * stride_o + cols, _cast_out(yh * w, norm_out_ptr, OUT_BF16), mask=mask)

    @triton.jit(do_not_specialize=['n_rows', 'rows_per_chunk', 'stride_dy', 'stride_dr', 'stride_a', 'stride_dx'])
    def _qwen3_add_rmsnorm_bwd_kernel(
        dy_ptr, dr_ptr, add_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr,
        n_rows, width, rows_per_chunk, stride_dy, stride_dr, stride_a, stride_dx, stride_dwp,
        NEED_DX: tl.constexpr, NEED_DW: tl.constexpr, HAS_DR: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < width
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        r_start = pid_c * rows_per_chunk
        r_end = tl.minimum(r_start + rows_per_chunk, n_rows)
        inv_w = tl.div_rn(1.0, width.to(tl.float32))
        for r in range(r_start, r_end):
            dy = tl.load(dy_ptr + r * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            a = tl.load(add_ptr + r * stride_a + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + r)
            yh = a * rstd
            if NEED_DW:
                yh_dw = _to_bf16_rn(yh).to(tl.float32) if OUT_BF16 else yh
                dw_acc += dy * yh_dw
            if NEED_DX:
                w_dy = _to_bf16_rn(dy * w).to(tl.float32) if OUT_BF16 else (dy * w)
                c = tl.sum(w_dy * yh, axis=0) * inv_w
                dx = (w_dy - yh * c) * rstd
                if HAS_DR:
                    dr = tl.load(dr_ptr + r * stride_dr + cols, mask=mask, other=0.0).to(tl.float32)
                    dx = dx + dr
                tl.store(dx_ptr + r * stride_dx + cols, _cast_out(dx, dx_ptr, OUT_BF16), mask=mask)
        if NEED_DW:
            tl.store(dwp_ptr + pid_c * stride_dwp + cols, dw_acc, mask=mask)

    return (
        _qwen3_qk_norm_rope_fwd_kernel,
        _qwen3_qk_norm_rope_bwd_kernel,
        _qwen3_rmsnorm_fwd_kernel,
        _qwen3_rmsnorm_bwd_kernel,
        _qwen3_silu_mul_fwd_kernel,
        _qwen3_silu_mul_bwd_kernel,
        _qwen3_sel_log_softmax_fwd_kernel,
        _qwen3_sel_log_softmax_bwd_kernel,
        _qwen3_add_rmsnorm_fwd_kernel,
        _qwen3_add_rmsnorm_bwd_kernel,
    )


class _FusedQwen3QKNormRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float):
        qc = q if q.stride(-1) == 1 else q.contiguous()
        kc = k if k.stride(-1) == 1 else k.contiguous()
        qwc, kwc = qw.contiguous(), kw.contiguous()
        B, S, HQ, D = qc.shape
        HK = kc.shape[2]
        half = D // 2
        qo = torch.empty((B, HQ, S, D), device=qc.device, dtype=qc.dtype)
        ko = torch.empty((B, HK, S, D), device=kc.device, dtype=kc.dtype)
        qrstd = torch.empty((B * S, HQ), device=qc.device, dtype=torch.float32)
        krstd = torch.empty((B * S, HK), device=kc.device, dtype=torch.float32)
        c, sn = cos.contiguous(), sin.contiguous()
        sc_b = c.stride(0) if c.shape[0] > 1 else 0
        ss_b = sn.stride(0) if sn.shape[0] > 1 else 0
        bh = max(16, triton.next_power_of_2(half))
        out_bf16 = qc.dtype == torch.bfloat16
        match_bf16 = out_bf16 and c.dtype == torch.bfloat16 and sn.dtype == torch.bfloat16
        if B * S > 0:
            fwd_k = _get_kernels()[0]
            _fast_launch(fwd_k, (B * S, HQ + HK), (qc, kc, qwc, kwc, c, sn, qo, ko, qrstd, krstd, qc.stride(0), qc.stride(1), qc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2), sc_b, c.stride(1), ss_b, sn.stride(1), S, HQ, HK, half, 1.0 / D, float(eps)), MATCH_BF16=match_bf16, OUT_BF16=out_bf16, BLOCK_HALF=bh, num_warps=2 if bh <= 64 else 4)
        ctx.save_for_backward(qc, kc, qwc, kwc, qrstd, krstd, c, sn)
        return qo, ko

    @staticmethod
    def backward(ctx, dqo: torch.Tensor, dko: torch.Tensor):
        qc, kc, qwc, kwc, qrstd, krstd, c, sn = ctx.saved_tensors
        B, S, HQ, D = qc.shape
        HK = kc.shape[2]
        BS = B * S
        half = D // 2
        dqoc = dqo if dqo.stride(-1) == 1 else dqo.contiguous()
        dkoc = dko if dko.stride(-1) == 1 else dko.contiguous()
        dq = torch.empty((B, S, HQ, D), device=qc.device, dtype=qc.dtype)
        dk = torch.empty((B, S, HK, D), device=kc.device, dtype=kc.dtype)
        need_dqw, need_dkw = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        sc_b = c.stride(0) if c.shape[0] > 1 else 0
        ss_b = sn.stride(0) if sn.shape[0] > 1 else 0
        bh = max(16, triton.next_power_of_2(half))
        if BS > 0:
            if need_dqw or need_dkw:
                dev_idx = qc.device.index if qc.device.index is not None else 0
                target_ctas = max(_sm_count(dev_idx) * 4, 128)
                n_chunks = min(BS, max(1, (target_ctas + HQ + HK - 1) // (HQ + HK)))
                rows_per_chunk = (BS + n_chunks - 1) // n_chunks
                n_chunks = (BS + rows_per_chunk - 1) // rows_per_chunk
            else:
                n_chunks, rows_per_chunk = BS, 1
            dqwp = torch.empty((n_chunks, HQ, D), device=qc.device, dtype=torch.float32) if need_dqw else qc.new_empty((1,), dtype=torch.float32)
            dkwp = torch.empty((n_chunks, HK, D), device=kc.device, dtype=torch.float32) if need_dkw else kc.new_empty((1,), dtype=torch.float32)
            bwd_k = _get_kernels()[1]
            _fast_launch(bwd_k, (n_chunks, HQ + HK), (dqoc, dkoc, qc, kc, qwc, kwc, qrstd, krstd, c, sn, dq, dk, dqwp, dkwp, dqoc.stride(0), dqoc.stride(1), dqoc.stride(2), dkoc.stride(0), dkoc.stride(1), dkoc.stride(2), qc.stride(0), qc.stride(1), qc.stride(2), kc.stride(0), kc.stride(1), kc.stride(2), sc_b, c.stride(1), ss_b, sn.stride(1), BS, S, HQ, HK, half, rows_per_chunk, 1.0 / D), NEED_DQW=need_dqw, NEED_DKW=need_dkw, OUT_BF16=qc.dtype == torch.bfloat16, BLOCK_HALF=bh, num_warps=2 if bh <= 64 else 4)
            dqw = dqwp.sum(dim=(0, 1)).to(qwc.dtype) if need_dqw else None
            dkw = dkwp.sum(dim=(0, 1)).to(kwc.dtype) if need_dkw else None
        else:
            dqw = torch.zeros_like(qwc) if need_dqw else None
            dkw = torch.zeros_like(kwc) if need_dkw else None
        return dq, dk, dqw, dkw, None, None, None


def fused_qwen3_qk_norm_rope(
    q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedQwen3QKNormRoPE.apply(q, k, qw, kw, cos, sin, float(eps))


class _FusedQwen3RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        width = orig_shape[-1]
        x2d = (x if x.is_contiguous() else x.contiguous()).view(-1, width)
        n_rows = x2d.shape[0]
        w_c = weight.contiguous()
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block = max(16, triton.next_power_of_2(width))
        num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
        if n_rows > 0:
            _fast_launch(_get_kernels()[2], (n_rows,), (x2d, w_c, out, rstd, width, float(eps), x2d.stride(0), out.stride(0)), OUT_BF16=x.dtype == torch.bfloat16, BLOCK=block, num_warps=num_warps)
        ctx.save_for_backward(x2d, w_c, rstd)
        ctx.meta = (orig_shape, x.dtype, weight.dtype)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, w_c, rstd = ctx.saved_tensors
        orig_shape, x_dtype, w_dtype = ctx.meta
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None
        n_rows, width = x2d.shape
        dy2d = (dy if dy.is_contiguous() else dy.contiguous()).view(n_rows, width)
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x_dtype) if need_dx else x2d.new_empty((1, 1))
        block = max(16, triton.next_power_of_2(width))
        num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
        if n_rows > 0:
            if need_dw:
                dev_idx = x2d.device.index if x2d.device.index is not None else 0
                n_chunks = min(n_rows, max(_sm_count(dev_idx) * 4, 128))
                rows_per_chunk = (n_rows + n_chunks - 1) // n_chunks
                n_chunks = (n_rows + rows_per_chunk - 1) // rows_per_chunk
                dwp = torch.empty((n_chunks, width), device=x2d.device, dtype=torch.float32)
            else:
                rows_per_chunk, n_chunks = 1, n_rows
                dwp = x2d.new_empty((1, 1), dtype=torch.float32)
            _fast_launch(_get_kernels()[3], (n_chunks,), (dy2d, x2d, w_c, rstd, dx, dwp, n_rows, width, rows_per_chunk, dy2d.stride(0), x2d.stride(0), dx.stride(0) if need_dx else 0, dwp.stride(0) if need_dw else 0), NEED_DX=need_dx, NEED_DW=need_dw, OUT_BF16=x_dtype == torch.bfloat16, BLOCK=block, num_warps=num_warps)
            dw = dwp.sum(dim=0).to(w_dtype) if need_dw else None
        else:
            dw = torch.zeros_like(w_c) if need_dw else None
        return (dx.view(orig_shape) if need_dx else None, dw, None)


def fused_qwen3_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _FusedQwen3RMSNorm.apply(x, weight, float(eps))


class _FusedQwen3AddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        width = orig_shape[-1]
        n_rows = x.numel() // width
        x2d = (x if x.is_contiguous() else x.contiguous()).view(n_rows, width)
        r2d = (residual if residual.is_contiguous() else residual.contiguous()).view(n_rows, width)
        w_c = weight.contiguous()
        add_out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        norm_out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            block = max(16, triton.next_power_of_2(width))
            num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
            _fast_launch(_get_kernels()[8], (n_rows,), (x2d, r2d, w_c, add_out, norm_out, rstd, width, float(eps), x2d.stride(0), r2d.stride(0), add_out.stride(0), norm_out.stride(0)), OUT_BF16=x.dtype == torch.bfloat16, BLOCK=block, num_warps=num_warps)
        ctx.save_for_backward(add_out, w_c, rstd)
        ctx.meta = (orig_shape, x.dtype, weight.dtype)
        return norm_out.view(orig_shape), add_out.view(orig_shape)

    @staticmethod
    def backward(ctx, d_norm: torch.Tensor, d_add: torch.Tensor):
        add_out, w_c, rstd = ctx.saved_tensors
        orig_shape, x_dtype, w_dtype = ctx.meta
        need_x = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        need_w = ctx.needs_input_grad[2]
        if not (need_x or need_w):
            return None, None, None, None
        n_rows, width = add_out.shape
        dy2d = (d_norm if d_norm.is_contiguous() else d_norm.contiguous()).view(n_rows, width)
        has_dr = d_add is not None
        dr2d = (d_add if d_add.is_contiguous() else d_add.contiguous()).view(n_rows, width) if has_dr else dy2d
        dx = torch.empty((n_rows, width), device=add_out.device, dtype=x_dtype) if need_x else add_out.new_empty((1, 1))
        block = max(16, triton.next_power_of_2(width))
        num_warps = 4 if block <= 1024 else (8 if block <= 4096 else 16)
        if n_rows > 0:
            if need_w:
                dev_idx = add_out.device.index if add_out.device.index is not None else 0
                n_chunks = min(n_rows, max(_sm_count(dev_idx) * 4, 128))
                rows_per_chunk = (n_rows + n_chunks - 1) // n_chunks
                n_chunks = (n_rows + rows_per_chunk - 1) // rows_per_chunk
                dwp = torch.empty((n_chunks, width), device=add_out.device, dtype=torch.float32)
            else:
                rows_per_chunk, n_chunks = 1, n_rows
                dwp = add_out.new_empty((1, 1), dtype=torch.float32)
            _fast_launch(_get_kernels()[9], (n_chunks,), (dy2d, dr2d, add_out, w_c, rstd, dx, dwp, n_rows, width, rows_per_chunk, dy2d.stride(0), dr2d.stride(0), add_out.stride(0), dx.stride(0) if need_x else 0, dwp.stride(0) if need_w else 0), NEED_DX=need_x, NEED_DW=need_w, HAS_DR=has_dr, OUT_BF16=x_dtype == torch.bfloat16, BLOCK=block, num_warps=num_warps)
            dw = dwp.sum(dim=0).to(w_dtype) if need_w else None
        else:
            dw = torch.zeros_like(w_c) if need_w else None
        dx_v = dx.view(orig_shape) if need_x else None
        return (dx_v if ctx.needs_input_grad[0] else None, dx_v if ctx.needs_input_grad[1] else None, dw, None)


def fused_qwen3_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedQwen3AddRMSNorm.apply(x, residual, weight, float(eps))


class _FusedQwen3SiluMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        gc = gate if gate.is_contiguous() else gate.contiguous()
        uc = up if up.is_contiguous() else up.contiguous()
        out = torch.empty_like(gc)
        n = gc.numel()
        if n > 0:
            _fast_launch(_get_kernels()[4], (triton.cdiv(n, 1024),), (gc, uc, out, n), OUT_BF16=gc.dtype == torch.bfloat16, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(gc, uc)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gc, uc = ctx.saved_tensors
        dyc = dy if dy.is_contiguous() else dy.contiguous()
        dg = torch.empty_like(gc)
        du = torch.empty_like(uc)
        n = gc.numel()
        if n > 0:
            _fast_launch(_get_kernels()[5], (triton.cdiv(n, 1024),), (gc, uc, dyc, dg, du, n), OUT_BF16=gc.dtype == torch.bfloat16, BLOCK=1024, num_warps=4)
        return dg, du


def fused_qwen3_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _FusedQwen3SiluMul.apply(gate, up)


class _FusedQwen3SelectiveLogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor):
        lc = logits if logits.stride(-1) == 1 else logits.contiguous()
        tc = targets.contiguous()
        n_rows, n_cols = lc.shape
        logps = torch.empty((n_rows,), device=lc.device, dtype=torch.float32)
        log_z = torch.empty((n_rows,), device=lc.device, dtype=torch.float32)
        if n_rows > 0:
            _fast_launch(_get_kernels()[6], (n_rows,), (lc, tc, logps, log_z, lc.stride(0)), n_cols=n_cols, BLOCK_V=1024, num_warps=4)
        ctx.save_for_backward(lc, tc, log_z)
        return logps

    @staticmethod
    def backward(ctx, grad_logps: torch.Tensor):
        lc, tc, log_z = ctx.saved_tensors
        gc = grad_logps.contiguous()
        n_rows, n_cols = lc.shape
        grad_logits = torch.empty_like(lc, memory_format=torch.contiguous_format)
        if n_rows > 0:
            _fast_launch(_get_kernels()[7], (n_rows, triton.cdiv(n_cols, 2048)), (lc, tc, log_z, gc, grad_logits, lc.stride(0), grad_logits.stride(0)), n_cols=n_cols, OUT_BF16=lc.dtype == torch.bfloat16, BLOCK_V=2048, num_warps=8)
        return grad_logits, None


def fused_qwen3_selective_log_softmax(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return _FusedQwen3SelectiveLogSoftmax.apply(logits, targets)


_primed_keys: set[tuple[int, torch.dtype, int]] = set()


def prime_qwen3_selective_log_softmax(device: torch.device, dtype: torch.dtype, vocab_size: int) -> None:
    if triton is None or device.type != "cuda" or dtype not in _SUPPORTED_DTYPES or vocab_size <= 0:
        return
    key = (device.index if device.index is not None else 0, dtype, vocab_size)
    if key in _primed_keys:
        return
    with torch.enable_grad():
        logits = torch.zeros((2, vocab_size), device=device, dtype=dtype, requires_grad=True)
        targets = torch.zeros((2,), device=device, dtype=torch.long)
        out = fused_qwen3_selective_log_softmax(logits, targets)
        out.sum().backward()
    _primed_keys.add(key)
