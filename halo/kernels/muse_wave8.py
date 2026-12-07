from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _to_bf16_rn(x):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,f", [x], dtype=tl.bfloat16, is_pure=True, pack=1
    )


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _cast_out(val, out_ptr, OUT_BF16: tl.constexpr):
    if OUT_BF16:
        return _to_bf16_rn(val)
    return val.to(out_ptr.dtype.element_ty)


@triton.jit(do_not_specialize=["S", "sx_b", "sx_s", "sx_h", "sc_b", "sc_s", "ss_b", "ss_s"])
def _qk_norm_rope_t12_fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, rstd_ptr,
    sx_b, sx_s, sx_h, sc_b, sc_s, ss_b, ss_s,
    S, H, HALF, inv_d, eps, scale,
    HAS_ROPE: tl.constexpr, MATCH_BF16: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // S
    s = bs - b * S
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF
    x_base = x_ptr + b * sx_b + s * sx_s + h * sx_h
    full_offs = tl.arange(0, 2 * BLOCK_HALF)
    x_full = tl.load(x_base + full_offs, mask=full_offs < 2 * HALF, other=0.0).to(tl.float32)
    var = tl.sum(x_full * x_full, axis=0) * inv_d
    rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
    tl.store(rstd_ptr + bs * H + h, rstd)
    x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
    if OUT_BF16:
        y1f = _to_bf16_rn(x1 * rstd).to(tl.float32)
        y2f = _to_bf16_rn(x2 * rstd).to(tl.float32)
        if scale != 1.0:
            y1f = _to_bf16_rn(y1f * scale).to(tl.float32)
            y2f = _to_bf16_rn(y2f * scale).to(tl.float32)
    else:
        y1f = x1 * (rstd * scale)
        y2f = x2 * (rstd * scale)
    if HAS_ROPE:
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
            o1 = _cast_out(y1f * c1 - y2f * s1, out_ptr, OUT_BF16)
            o2 = _cast_out(y2f * c2 + y1f * s2, out_ptr, OUT_BF16)
    else:
        o1 = _cast_out(y1f, out_ptr, OUT_BF16)
        o2 = _cast_out(y2f, out_ptr, OUT_BF16)
    o_base = out_ptr + ((b * H + h) * S + s) * (2 * HALF)
    tl.store(o_base + offs, o1, mask=mask)
    tl.store(o_base + offs + HALF, o2, mask=mask)


@triton.jit(do_not_specialize=["S", "sx_b", "sx_s", "sx_h", "sdy_b", "sdy_h", "sdy_s", "sc_b", "sc_s", "ss_b", "ss_s"])
def _qk_norm_rope_t12_bwd_kernel(
    dy_ptr, x_ptr, rstd_ptr, cos_ptr, sin_ptr, dx_ptr,
    sdy_b, sdy_h, sdy_s, sx_b, sx_s, sx_h, sc_b, sc_s, ss_b, ss_s,
    S, H, HALF, inv_d, scale,
    HAS_ROPE: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // S
    s = bs - b * S
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF
    dy_base = dy_ptr + b * sdy_b + h * sdy_h + s * sdy_s
    dy1 = tl.load(dy_base + offs, mask=mask, other=0.0).to(tl.float32)
    dy2 = tl.load(dy_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
    if HAS_ROPE:
        c_base = cos_ptr + b * sc_b + s * sc_s
        s_base = sin_ptr + b * ss_b + s * ss_s
        c1 = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(c_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
        if OUT_BF16:
            d1 = _to_bf16_rn(_to_bf16_rn(dy1 * c1).to(tl.float32) + _to_bf16_rn(dy2 * s2).to(tl.float32)).to(tl.float32)
            d2 = _to_bf16_rn(_to_bf16_rn(dy2 * c2).to(tl.float32) + _to_bf16_rn(-dy1 * s1).to(tl.float32)).to(tl.float32)
            g1 = _to_bf16_rn(d1 * scale).to(tl.float32) if scale != 1.0 else d1
            g2 = _to_bf16_rn(d2 * scale).to(tl.float32) if scale != 1.0 else d2
        else:
            g1 = (dy1 * c1 + dy2 * s2) * scale
            g2 = (dy2 * c2 - dy1 * s1) * scale
    else:
        g1 = dy1 * scale
        g2 = dy2 * scale
    x_base = x_ptr + b * sx_b + s * sx_s + h * sx_h
    x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + bs * H + h)
    dot = (tl.sum(g1 * x1, axis=0) + tl.sum(g2 * x2, axis=0)) * inv_d
    r2_dot = rstd * rstd * dot
    dx1 = rstd * (g1 - x1 * r2_dot)
    dx2 = rstd * (g2 - x2 * r2_dot)
    dx_base = dx_ptr + (bs * H + h) * (2 * HALF)
    tl.store(dx_base + offs, _cast_out(dx1, dx_ptr, OUT_BF16), mask=mask)
    tl.store(dx_base + offs + HALF, _cast_out(dx2, dx_ptr, OUT_BF16), mask=mask)


class _FusedMuseQKNormRoPET12(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, scale: float, cos: torch.Tensor | None, sin: torch.Tensor | None):
        xc = x if x.stride(-1) == 1 else x.contiguous()
        B, S, H, D = xc.shape
        half = D // 2
        has_rope = cos is not None and sin is not None
        out = torch.empty((B, H, S, D), device=xc.device, dtype=xc.dtype)
        rstd = torch.empty((B * S, H), device=xc.device, dtype=torch.float32)
        c = cos.contiguous() if has_rope else xc
        sn = sin.contiguous() if has_rope else xc
        sc_b = c.stride(0) if (has_rope and c.shape[0] > 1) else 0
        sc_s = c.stride(1) if has_rope else 0
        ss_b = sn.stride(0) if (has_rope and sn.shape[0] > 1) else 0
        ss_s = sn.stride(1) if has_rope else 0
        bh = max(16, triton.next_power_of_2(half))
        match_bf16 = has_rope and xc.dtype == torch.bfloat16 and c.dtype == torch.bfloat16 and sn.dtype == torch.bfloat16
        if B * S > 0:
            _qk_norm_rope_t12_fwd_kernel[(B * S, H)](
                xc, c, sn, out, rstd,
                xc.stride(0), xc.stride(1), xc.stride(2), sc_b, sc_s, ss_b, ss_s,
                S, H, half, 1.0 / D, float(eps), float(scale),
                HAS_ROPE=has_rope, MATCH_BF16=match_bf16, OUT_BF16=xc.dtype == torch.bfloat16, BLOCK_HALF=bh,
                num_warps=2 if bh <= 64 else 4,
            )
        ctx.save_for_backward(xc, rstd, c if has_rope else None, sn if has_rope else None)
        ctx.meta = (float(scale), has_rope)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, rstd, c, sn = ctx.saved_tensors
        scale, has_rope = ctx.meta
        B, S, H, D = xc.shape
        half = D // 2
        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty((B, S, H, D), device=xc.device, dtype=xc.dtype)
        sc_b = c.stride(0) if (has_rope and c.shape[0] > 1) else 0
        sc_s = c.stride(1) if has_rope else 0
        ss_b = sn.stride(0) if (has_rope and sn.shape[0] > 1) else 0
        ss_s = sn.stride(1) if has_rope else 0
        bh = max(16, triton.next_power_of_2(half))
        if B * S > 0:
            _qk_norm_rope_t12_bwd_kernel[(B * S, H)](
                dy, xc, rstd, c if has_rope else xc, sn if has_rope else xc, dx,
                dy.stride(0), dy.stride(1), dy.stride(2), xc.stride(0), xc.stride(1), xc.stride(2),
                sc_b, sc_s, ss_b, ss_s, S, H, half, 1.0 / D, scale,
                HAS_ROPE=has_rope, OUT_BF16=xc.dtype == torch.bfloat16, BLOCK_HALF=bh,
                num_warps=2 if bh <= 64 else 4,
            )
        return dx, None, None, None, None


def fused_muse_qk_norm_rope_transpose(
    x: torch.Tensor, eps: float, scale: float = 1.0, cos: torch.Tensor | None = None, sin: torch.Tensor | None = None
) -> torch.Tensor:
    return _FusedMuseQKNormRoPET12.apply(x, float(eps), float(scale), cos, sin)


@triton.jit(do_not_specialize=["n_rows"])
def _linear_blend_fwd_kernel(
    r_ptr, h_ptr, a_ptr, b_ptr, o_ptr, n_rows, width, sr, sh,
    VEC_AB: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_M: tl.constexpr, ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    if VEC_AB:
        av = tl.load(a_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        bv = tl.load(b_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    else:
        av = tl.load(a_ptr).to(tl.float32)
        bv = tl.load(b_ptr).to(tl.float32)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = cmask & (row < n_rows)
        rv = tl.load(r_ptr + row * sr + cols, mask=mask, other=0.0).to(tl.float32)
        hv = tl.load(h_ptr + row * sh + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_ptr + row * width + cols, _cast_out(_mul_rn(av, rv) + _mul_rn(bv, hv), o_ptr, OUT_BF16), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _linear_blend_bwd_kernel(
    a_ptr, b_ptr, do_ptr, dr_ptr, dh_ptr, n_rows, width,
    VEC_AB: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_M: tl.constexpr, ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    if VEC_AB:
        av = tl.load(a_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
        bv = tl.load(b_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    else:
        av = tl.load(a_ptr).to(tl.float32)
        bv = tl.load(b_ptr).to(tl.float32)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = cmask & (row < n_rows)
        do = tl.load(do_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(dr_ptr + row * width + cols, _cast_out(do * av, dr_ptr, OUT_BF16), mask=mask)
        tl.store(dh_ptr + row * width + cols, _cast_out(do * bv, dh_ptr, OUT_BF16), mask=mask)


class _FusedLinearBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, hidden: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor):
        shape = residual.shape
        r2 = (residual if residual.stride(-1) == 1 else residual.contiguous()).reshape(-1, shape[-1])
        h2 = (hidden if hidden.stride(-1) == 1 else hidden.contiguous()).reshape(-1, shape[-1])
        ac = alpha.contiguous()
        bc = beta.contiguous()
        n_rows, width = r2.shape
        vec_ab = ac.numel() == width and width > 1
        out = torch.empty((n_rows, width), device=r2.device, dtype=r2.dtype)
        if n_rows > 0:
            bm, rows = (1024, 4) if width <= 1024 else (512, 8)
            _linear_blend_fwd_kernel[(triton.cdiv(n_rows, rows), triton.cdiv(width, bm))](
                r2, h2, ac, bc, out, n_rows, width, r2.stride(0), h2.stride(0),
                VEC_AB=vec_ab, OUT_BF16=r2.dtype == torch.bfloat16, BLOCK_M=bm, ROWS=rows,
            )
        ctx.save_for_backward(r2, h2, ac, bc)
        ctx.meta = (shape, alpha.shape, vec_ab)
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        r2, h2, ac, bc = ctx.saved_tensors
        shape, ab_shape, vec_ab = ctx.meta
        n_rows, width = r2.shape
        need_a, need_b = ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        dr = torch.empty((n_rows, width), device=r2.device, dtype=r2.dtype)
        dh = torch.empty((n_rows, width), device=h2.device, dtype=h2.dtype)
        da = db = None
        if n_rows > 0:
            do2 = grad_out.contiguous().view(n_rows, width)
            bm, rows = (1024, 4) if width <= 1024 else (512, 8)
            _linear_blend_bwd_kernel[(triton.cdiv(n_rows, rows), triton.cdiv(width, bm))](
                ac, bc, do2, dr, dh, n_rows, width,
                VEC_AB=vec_ab, OUT_BF16=r2.dtype == torch.bfloat16, BLOCK_M=bm, ROWS=rows,
            )
            if need_a or need_b:
                do_f = do2.float()
                if need_a:
                    da = ((do_f * r2.float()).sum(dim=0) if vec_ab else (do_f * r2.float()).sum()).view(ab_shape).to(ac.dtype)
                if need_b:
                    db = ((do_f * h2.float()).sum(dim=0) if vec_ab else (do_f * h2.float()).sum()).view(ab_shape).to(bc.dtype)
        elif need_a or need_b:
            da = torch.zeros(ab_shape, device=r2.device, dtype=ac.dtype) if need_a else None
            db = torch.zeros(ab_shape, device=r2.device, dtype=bc.dtype) if need_b else None
        return dr.view(shape), dh.view(shape), da, db


def fused_muse_linear_blend(residual: torch.Tensor, hidden: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return _FusedLinearBlend.apply(residual, hidden, alpha, beta)


@triton.jit
def _muse_rope_qk_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr,
    sq_b, sq_h, sq_s, sq_d, sk_b, sk_h, sk_s, sk_d,
    sqo_b, sqo_h, sqo_s, sqo_d, sko_b, sko_h, sko_s, sko_d,
    sc_b, sc_s, ss_b, ss_s, S, HQ, HALF,
    MATCH_BF16: tl.constexpr, OUT_BF16: tl.constexpr, IS_BWD: tl.constexpr, BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // S
    s = bs - b * S
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF
    c_base = cos_ptr + b * sc_b + s * sc_s
    s_base = sin_ptr + b * ss_b + s * ss_s
    c1 = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(c_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
    is_q = h < HQ
    hh = h if is_q else (h - HQ)
    x_base = (q_ptr + b * sq_b + hh * sq_h + s * sq_s) if is_q else (k_ptr + b * sk_b + hh * sk_h + s * sk_s)
    o_base = (qo_ptr + b * sqo_b + hh * sqo_h + s * sqo_s) if is_q else (ko_ptr + b * sko_b + hh * sko_h + s * sko_s)
    sd_x = sq_d if is_q else sk_d
    sd_o = sqo_d if is_q else sko_d
    x1 = tl.load(x_base + offs * sd_x, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + (offs + HALF) * sd_x, mask=mask, other=0.0).to(tl.float32)
    if MATCH_BF16:
        if IS_BWD:
            y1 = _to_bf16_rn(_to_bf16_rn(x1 * c1).to(tl.float32) + _to_bf16_rn(x2 * s2).to(tl.float32))
            y2 = _to_bf16_rn(_to_bf16_rn(x2 * c2).to(tl.float32) + _to_bf16_rn(-x1 * s1).to(tl.float32))
        else:
            y1 = _to_bf16_rn(_to_bf16_rn(x1 * c1).to(tl.float32) + _to_bf16_rn(-x2 * s1).to(tl.float32))
            y2 = _to_bf16_rn(_to_bf16_rn(x2 * c2).to(tl.float32) + _to_bf16_rn(x1 * s2).to(tl.float32))
    else:
        y1 = _cast_out((x1 * c1 + x2 * s2) if IS_BWD else (x1 * c1 - x2 * s1), qo_ptr, OUT_BF16)
        y2 = _cast_out((x2 * c2 - x1 * s1) if IS_BWD else (x2 * c2 + x1 * s2), qo_ptr, OUT_BF16)
    tl.store(o_base + offs * sd_o, y1, mask=mask)
    tl.store(o_base + (offs + HALF) * sd_o, y2, mask=mask)


def _launch_muse_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, is_bwd: bool):
    B, HQ, S, D = q.shape
    HK = k.shape[1]
    half = D // 2
    out_dtype = torch.promote_types(q.dtype, torch.promote_types(cos.dtype, sin.dtype))
    qo = torch.empty((B, HQ, S, D), device=q.device, dtype=out_dtype)
    ko = torch.empty((B, HK, S, D), device=k.device, dtype=out_dtype)
    c, sn = cos.contiguous(), sin.contiguous()
    sc_b = c.stride(0) if c.shape[0] > 1 else 0
    ss_b = sn.stride(0) if sn.shape[0] > 1 else 0
    bh = max(16, triton.next_power_of_2(half))
    match_bf16 = q.dtype == torch.bfloat16 and c.dtype == torch.bfloat16 and sn.dtype == torch.bfloat16
    if B * S > 0:
        _muse_rope_qk_kernel[(B * S, HQ + HK)](
            q, k, c, sn, qo, ko,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            qo.stride(0), qo.stride(1), qo.stride(2), qo.stride(3),
            ko.stride(0), ko.stride(1), ko.stride(2), ko.stride(3),
            sc_b, c.stride(1), ss_b, sn.stride(1), S, HQ, half,
            MATCH_BF16=match_bf16, OUT_BF16=out_dtype == torch.bfloat16, IS_BWD=is_bwd, BLOCK_HALF=bh,
            num_warps=2 if bh <= 64 else 4,
        )
    return qo, ko


class _FusedMuseRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        ctx.save_for_backward(cos, sin)
        ctx.dtypes = (q.dtype, k.dtype)
        return _launch_muse_rope(q, k, cos, sin, is_bwd=False)

    @staticmethod
    def backward(ctx, dq_o: torch.Tensor, dk_o: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dq, dk = _launch_muse_rope(dq_o, dk_o, cos, sin, is_bwd=True)
        return dq.to(ctx.dtypes[0]), dk.to(ctx.dtypes[1]), None, None


def fused_muse_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return _FusedMuseRoPE.apply(q, k, cos, sin)
