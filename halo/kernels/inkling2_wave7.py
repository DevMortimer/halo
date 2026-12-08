from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import inkling2_wave11_enabled

_FAST_CACHE: dict[tuple, tuple] = {}
_get_raw_stream = torch._C._cuda_getCurrentRawStream
_WAVE11_ENABLED = inkling2_wave11_enabled()


def _fast_launch(kernel, grid: tuple[int, ...], runtime_args: tuple, key: tuple | None = None, **kwargs) -> None:
    if not _WAVE11_ENABLED:
        kernel[grid](*runtime_args, **kwargs)
        return
    t0 = runtime_args[0]
    dev = t0.device.index if isinstance(t0, torch.Tensor) else torch.cuda.current_device()
    if key is None:
        sig = tuple((a.dtype, (a.data_ptr() & 15) == 0) if isinstance(a, torch.Tensor) else (0 if a == 0 else 1 if a == 1 else 2 if (a & 15) == 0 else 3) if isinstance(a, int) else 4 for a in runtime_args)
        ck_key = (id(kernel), dev, tuple(kwargs.values()), sig)
    else:
        ck_key = key
    entry = _FAST_CACHE.get(ck_key)
    if entry is not None:
        run_fn, fn_h, pm, extra = entry
        gx = grid[0]
        gy = grid[1] if len(grid) > 1 else 1
        gz = grid[2] if len(grid) > 2 else 1
        if extra:
            run_fn(gx, gy, gz, _get_raw_stream(dev), fn_h, pm, None, None, None, *runtime_args, *extra)
        else:
            run_fn(gx, gy, gz, _get_raw_stream(dev), fn_h, pm, None, None, None, *runtime_args)
        return
    ck = kernel[grid](*runtime_args, **kwargs)
    if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
        extra = tuple(kwargs[p.name] for p in kernel.params[len(runtime_args) :] if p.name in kwargs)
        _FAST_CACHE[ck_key] = (ck.run, ck.function, ck.packed_metadata, extra)


@triton.jit
def _cast_out(val, out_ptr, OUT_BF16: tl.constexpr):
    if OUT_BF16:
        return tl.inline_asm_elementwise(
            "cvt.rn.bf16.f32 $0, $1;", "=h,f", [val], dtype=tl.bfloat16, is_pure=True, pack=1
        )
    return val.to(out_ptr.dtype.element_ty)


@triton.jit
def _inkling2_rmsnorm_fwd_kernel(
    x_ptr, w_ptr, y_ptr, sx_r, sy_r, N, inv_n, eps,
    HAS_W: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    xf = tl.load(x_ptr + row * sx_r + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(xf * xf, axis=0) * inv_n + eps))
    yf = xf * rstd
    if HAS_W:
        yf = yf * tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * sy_r + offs, _cast_out(yf, y_ptr, OUT_BF16), mask=mask)


@triton.jit
def _inkling2_rmsnorm_bwd_kernel(
    dy_ptr, x_ptr, w_ptr, dx_ptr, dw_ptr, sdy_r, sx_r, sdx_r, N, inv_n, eps,
    HAS_W: tl.constexpr, NEED_DX: tl.constexpr, NEED_DW: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    xf = tl.load(x_ptr + row * sx_r + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * sdy_r + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(xf * xf, axis=0) * inv_n + eps))
    yh = xf * rstd
    if HAS_W:
        wf = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if NEED_DW:
            tl.atomic_add(dw_ptr + offs, dy * yh, mask=mask)
        dyw = dy * wf
    else:
        dyw = dy
    if NEED_DX:
        dot = tl.sum(dyw * yh, axis=0) * inv_n
        tl.store(dx_ptr + row * sdx_r + offs, _cast_out((dyw - yh * dot) * rstd, dx_ptr, OUT_BF16), mask=mask)


class _FusedInkling2RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype | None) -> torch.Tensor:
        N = x.shape[-1]
        x2d = x.reshape(-1, N)
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        target_dtype = x.dtype if out_dtype is None else out_dtype
        y2d = torch.empty(x2d.shape, device=x2d.device, dtype=target_dtype)
        has_w = weight is not None
        wc = weight.contiguous() if has_w else x2d
        block_n = min(4096, triton.next_power_of_2(N))
        sx, sy = x2d.stride(0), y2d.stride(0)
        aligned = ((x2d.data_ptr() | wc.data_ptr() | N | sx | sy) & 15) == 0 and sx != 1 and sy != 1
        key = (1, x2d.device.index, x2d.dtype, wc.dtype, target_dtype, has_w, block_n) if aligned else None
        _fast_launch(_inkling2_rmsnorm_fwd_kernel, (x2d.shape[0],), (x2d, wc, y2d, sx, sy, N, 1.0 / N, float(eps)), key=key, HAS_W=has_w, OUT_BF16=target_dtype == torch.bfloat16, BLOCK_N=block_n, num_warps=4 if block_n <= 1024 else 8)
        ctx.save_for_backward(x2d, wc if has_w else None)
        ctx.eps, ctx.x_shape = float(eps), x.shape
        return y2d.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, wc = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[0], wc is not None and ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None, None
        N = x2d.shape[-1]
        dy2d = grad_out.reshape(-1, N)
        if dy2d.stride(-1) != 1:
            dy2d = dy2d.contiguous()
        dx2d = torch.empty_like(x2d) if need_dx else x2d
        dw = torch.zeros((N,), device=x2d.device, dtype=torch.float32) if need_dw else x2d
        has_w = wc is not None
        w_arg = wc if has_w else x2d
        block_n = min(4096, triton.next_power_of_2(N))
        sdy, sx, sdx = dy2d.stride(0), x2d.stride(0), dx2d.stride(0)
        aligned = ((dy2d.data_ptr() | x2d.data_ptr() | w_arg.data_ptr() | N | sdy | sx | sdx) & 15) == 0 and sdy != 1 and sx != 1 and sdx != 1
        key = (2, x2d.device.index, dy2d.dtype, x2d.dtype, w_arg.dtype, has_w, need_dx, need_dw, block_n) if aligned else None
        _fast_launch(_inkling2_rmsnorm_bwd_kernel, (x2d.shape[0],), (dy2d, x2d, w_arg, dx2d, dw, sdy, sx, sdx, N, 1.0 / N, ctx.eps), key=key, HAS_W=has_w, NEED_DX=need_dx, NEED_DW=need_dw, OUT_BF16=x2d.dtype == torch.bfloat16, BLOCK_N=block_n, num_warps=4 if block_n <= 1024 else 8)
        return (dx2d.view(ctx.x_shape) if need_dx else None), (dw.to(wc.dtype) if need_dw else None), None, None


def fused_inkling2_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    return _FusedInkling2RMSNorm.apply(x, weight, eps, out_dtype)


@triton.jit
def _triple_rmsnorm_fwd_kernel(
    x_ptr, w0_ptr, w1_ptr, w2_ptr, y0_ptr, y1_ptr, y2_ptr, sx_r, sx_q, sy_r, N, inv_n, eps,
    OUT_BF16: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    xf = tl.load(x_ptr + row * sx_r + q * sx_q + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(xf * xf, axis=0) * inv_n + eps))
    w_ptr = w0_ptr if q == 0 else (w1_ptr if q == 1 else w2_ptr)
    y_ptr = y0_ptr if q == 0 else (y1_ptr if q == 1 else y2_ptr)
    yf = xf * rstd * tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * sy_r + offs, _cast_out(yf, y_ptr, OUT_BF16), mask=mask)


@triton.jit
def _triple_rmsnorm_bwd_kernel(
    dy0_ptr, dy1_ptr, dy2_ptr, x_ptr, w0_ptr, w1_ptr, w2_ptr, dx_ptr, dw0_ptr, dw1_ptr, dw2_ptr,
    sdy0, sdy1, sdy2, sx_r, sx_q, sdx_r, sdx_q, N, inv_n, eps,
    NEED_DX: tl.constexpr, NEED_DW0: tl.constexpr, NEED_DW1: tl.constexpr, NEED_DW2: tl.constexpr,
    OUT_BF16: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    xf = tl.load(x_ptr + row * sx_r + q * sx_q + offs, mask=mask, other=0.0).to(tl.float32)
    dy_ptr = dy0_ptr if q == 0 else (dy1_ptr if q == 1 else dy2_ptr)
    sdy = sdy0 if q == 0 else (sdy1 if q == 1 else sdy2)
    w_ptr = w0_ptr if q == 0 else (w1_ptr if q == 1 else w2_ptr)
    dy = tl.load(dy_ptr + row * sdy + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(xf * xf, axis=0) * inv_n + eps))
    yh = xf * rstd
    wf = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if q == 0 and NEED_DW0:
        tl.atomic_add(dw0_ptr + offs, dy * yh, mask=mask)
    elif q == 1 and NEED_DW1:
        tl.atomic_add(dw1_ptr + offs, dy * yh, mask=mask)
    elif q == 2 and NEED_DW2:
        tl.atomic_add(dw2_ptr + offs, dy * yh, mask=mask)
    if NEED_DX:
        dyw = dy * wf
        dot = tl.sum(dyw * yh, axis=0) * inv_n
        tl.store(dx_ptr + row * sdx_r + q * sdx_q + offs, _cast_out((dyw - yh * dot) * rstd, dx_ptr, OUT_BF16), mask=mask)


class _FusedTripleRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x3: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, eps: float, out_dtype: torch.dtype):
        prefix, N = x3.shape[:-2], x3.shape[-1]
        x = x3.reshape(-1, 3, N)
        if x.stride(-1) != 1:
            x = x.contiguous()
        rows = x.shape[0]
        y_all = torch.empty((3, rows, N), device=x.device, dtype=out_dtype)
        y0, y1, y2 = y_all[0], y_all[1], y_all[2]
        w0c, w1c, w2c = w0.contiguous(), w1.contiguous(), w2.contiguous()
        block_n = min(4096, triton.next_power_of_2(N))
        sxr, sxq, syr = x.stride(0), x.stride(1), y0.stride(0)
        aligned = ((x.data_ptr() | w0c.data_ptr() | w1c.data_ptr() | w2c.data_ptr() | N | sxr | sxq | syr) & 15) == 0 and sxr != 1 and sxq != 1 and syr != 1
        key = (3, x.device.index, x.dtype, w0c.dtype, out_dtype, block_n) if aligned else None
        _fast_launch(_triple_rmsnorm_fwd_kernel, (rows, 3), (x, w0c, w1c, w2c, y0, y1, y2, sxr, sxq, syr, N, 1.0 / N, float(eps)), key=key, OUT_BF16=out_dtype == torch.bfloat16, BLOCK_N=block_n, num_warps=4 if block_n <= 1024 else 8)
        ctx.save_for_backward(x, w0c, w1c, w2c)
        ctx.meta = (float(eps), x3.shape, N, block_n)
        return y0.view(*prefix, N), y1.view(*prefix, N), y2.view(*prefix, N)

    @staticmethod
    def backward(ctx, g0: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor):
        x, w0, w1, w2 = ctx.saved_tensors
        eps, x3_shape, N, block_n = ctx.meta
        need_dx, ndw0, ndw1, ndw2 = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        if not (need_dx or ndw0 or ndw1 or ndw2):
            return None, None, None, None, None, None
        d0 = g0.reshape(-1, N)
        d1 = g1.reshape(-1, N)
        d2 = g2.reshape(-1, N)
        if d0.stride(-1) != 1:
            d0 = d0.contiguous()
        if d1.stride(-1) != 1:
            d1 = d1.contiguous()
        if d2.stride(-1) != 1:
            d2 = d2.contiguous()
        dx = torch.empty_like(x) if need_dx else x
        dw0 = torch.zeros((N,), device=x.device, dtype=torch.float32) if ndw0 else w0
        dw1 = torch.zeros((N,), device=x.device, dtype=torch.float32) if ndw1 else w1
        dw2 = torch.zeros((N,), device=x.device, dtype=torch.float32) if ndw2 else w2
        s0, s1, s2 = d0.stride(0), d1.stride(0), d2.stride(0)
        sxr, sxq, sdxr, sdxq = x.stride(0), x.stride(1), dx.stride(0), dx.stride(1)
        aligned = ((d0.data_ptr() | d1.data_ptr() | d2.data_ptr() | x.data_ptr() | w0.data_ptr() | w1.data_ptr() | w2.data_ptr() | N | s0 | s1 | s2 | sxr | sxq | sdxr | sdxq) & 15) == 0 and s0 != 1 and s1 != 1 and s2 != 1 and sxr != 1 and sxq != 1 and sdxr != 1 and sdxq != 1
        key = (4, x.device.index, d0.dtype, x.dtype, w0.dtype, need_dx, ndw0, ndw1, ndw2, block_n) if aligned else None
        _fast_launch(_triple_rmsnorm_bwd_kernel, (x.shape[0], 3), (d0, d1, d2, x, w0, w1, w2, dx, dw0, dw1, dw2, s0, s1, s2, sxr, sxq, sdxr, sdxq, N, 1.0 / N, eps), key=key, NEED_DX=need_dx, NEED_DW0=ndw0, NEED_DW1=ndw1, NEED_DW2=ndw2, OUT_BF16=x.dtype == torch.bfloat16, BLOCK_N=block_n, num_warps=4 if block_n <= 1024 else 8)
        return (dx.view(x3_shape) if need_dx else None), (dw0.to(w0.dtype) if ndw0 else None), (dw1.to(w1.dtype) if ndw1 else None), (dw2.to(w2.dtype) if ndw2 else None), None, None


def fused_triple_rmsnorm(x3: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, eps: float, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _FusedTripleRMSNorm.apply(x3, w0, w1, w2, eps, out_dtype)


@triton.jit
def _tanh_blend_rmsnorm_fwd_kernel(
    h_ptr, m_ptr, f_ptr, g_ptr, w_ptr, y_ptr, sh, sm, sf, sg, sy, N, inv_n, eps,
    OUT_BF16: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    h = tl.load(h_ptr + row * sh + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * sm + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + row * sf + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(g_ptr + row * sg + offs, mask=mask, other=0.0).to(tl.float32))
    x = (1.0 - f) * h + g * m
    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(x * x, axis=0) * inv_n + eps))
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * sy + offs, _cast_out(x * rstd * w, y_ptr, OUT_BF16), mask=mask)


@triton.jit
def _tanh_blend_rmsnorm_bwd_kernel(
    dy_ptr, h_ptr, m_ptr, f_ptr, g_ptr, w_ptr, dh_ptr, dm_ptr, df_ptr, dg_ptr, dw_ptr,
    sdy, sh, sm, sf, sg, sdh, sdm, sdf, sdg, N, inv_n, eps,
    NEED_DH: tl.constexpr, NEED_DM: tl.constexpr, NEED_DF: tl.constexpr, NEED_DG: tl.constexpr, NEED_DW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    h = tl.load(h_ptr + row * sh + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * sm + offs, mask=mask, other=0.0).to(tl.float32)
    f = tanh(tl.load(f_ptr + row * sf + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(g_ptr + row * sg + offs, mask=mask, other=0.0).to(tl.float32))
    x = (1.0 - f) * h + g * m
    rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(x * x, axis=0) * inv_n + eps))
    yh = x * rstd
    dy = tl.load(dy_ptr + row * sdy + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if NEED_DW:
        tl.atomic_add(dw_ptr + offs, dy * yh, mask=mask)
    dyw = dy * w
    dx = (dyw - yh * (tl.sum(dyw * yh, axis=0) * inv_n)) * rstd
    if NEED_DH:
        tl.store(dh_ptr + row * sdh + offs, (dx * (1.0 - f)).to(dh_ptr.dtype.element_ty), mask=mask)
    if NEED_DM:
        tl.store(dm_ptr + row * sdm + offs, (dx * g).to(dm_ptr.dtype.element_ty), mask=mask)
    if NEED_DF:
        tl.store(df_ptr + row * sdf + offs, (-dx * h * (1.0 - f * f)).to(df_ptr.dtype.element_ty), mask=mask)
    if NEED_DG:
        tl.store(dg_ptr + row * sdg + offs, (dx * m * (1.0 - g * g)).to(dg_ptr.dtype.element_ty), mask=mask)


class _FusedTanhBlendRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, f: torch.Tensor, g: torch.Tensor, w: torch.Tensor, eps: float, out_dtype: torch.dtype):
        N = h.shape[-1]
        h2, m2, f2, g2 = (t.reshape(-1, N) if t.stride(-1) == 1 else t.reshape(-1, N).contiguous() for t in (h, m, f, g))
        wc = w.contiguous()
        y2 = torch.empty(h2.shape, device=h2.device, dtype=out_dtype)
        block_n = min(4096, triton.next_power_of_2(N))
        sh, sm, sf, sg, sy = h2.stride(0), m2.stride(0), f2.stride(0), g2.stride(0), y2.stride(0)
        aligned = ((h2.data_ptr() | m2.data_ptr() | f2.data_ptr() | g2.data_ptr() | wc.data_ptr() | N | sh | sm | sf | sg | sy) & 15) == 0 and sh != 1 and sm != 1 and sf != 1 and sg != 1 and sy != 1
        key = (5, h2.device.index, h2.dtype, m2.dtype, f2.dtype, g2.dtype, wc.dtype, out_dtype, block_n) if aligned else None
        _fast_launch(_tanh_blend_rmsnorm_fwd_kernel, (h2.shape[0],), (h2, m2, f2, g2, wc, y2, sh, sm, sf, sg, sy, N, 1.0 / N, float(eps)), key=key, OUT_BF16=out_dtype == torch.bfloat16, BLOCK_N=block_n, num_warps=4 if block_n <= 1024 else 8)
        ctx.save_for_backward(h2, m2, f2, g2, wc)
        ctx.meta = (h.shape, m.shape, f.shape, g.shape, N, float(eps), block_n)
        return y2.view(h.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h2, m2, f2, g2, wc = ctx.saved_tensors
        hs, ms, fs, gs, N, eps, block_n = ctx.meta
        ndh, ndm, ndf, ndg, ndw = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2], ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        if not (ndh or ndm or ndf or ndg or ndw):
            return None, None, None, None, None, None, None
        dy2 = grad_out.reshape(-1, N)
        if dy2.stride(-1) != 1:
            dy2 = dy2.contiguous()
        dh = torch.empty_like(h2) if ndh else h2
        dm = torch.empty_like(m2) if ndm else m2
        df = torch.empty_like(f2) if ndf else f2
        dg = torch.empty_like(g2) if ndg else g2
        dw = torch.zeros((N,), device=h2.device, dtype=torch.float32) if ndw else wc
        sdy, sh, sm, sf, sg = dy2.stride(0), h2.stride(0), m2.stride(0), f2.stride(0), g2.stride(0)
        sdh, sdm, sdf, sdg = dh.stride(0), dm.stride(0), df.stride(0), dg.stride(0)
        aligned = ((dy2.data_ptr() | h2.data_ptr() | m2.data_ptr() | f2.data_ptr() | g2.data_ptr() | wc.data_ptr() | N | sdy | sh | sm | sf | sg | sdh | sdm | sdf | sdg) & 15) == 0 and min(sdy, sh, sm, sf, sg, sdh, sdm, sdf, sdg) != 1
        key = (6, h2.device.index, dy2.dtype, h2.dtype, m2.dtype, f2.dtype, g2.dtype, wc.dtype, ndh, ndm, ndf, ndg, ndw, block_n) if aligned else None
        _fast_launch(_tanh_blend_rmsnorm_bwd_kernel, (h2.shape[0],), (dy2, h2, m2, f2, g2, wc, dh, dm, df, dg, dw, sdy, sh, sm, sf, sg, sdh, sdm, sdf, sdg, N, 1.0 / N, eps), key=key, NEED_DH=ndh, NEED_DM=ndm, NEED_DF=ndf, NEED_DG=ndg, NEED_DW=ndw, BLOCK_N=block_n, num_warps=4 if block_n <= 1024 else 8)
        return (dh.view(hs) if ndh else None), (dm.view(ms) if ndm else None), (df.view(fs) if ndf else None), (dg.view(gs) if ndg else None), (dw.to(wc.dtype) if ndw else None), None, None


def fused_tanh_blend_rmsnorm(h: torch.Tensor, m: torch.Tensor, f_logits: torch.Tensor, m_logits: torch.Tensor, w: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    return _FusedTanhBlendRMSNorm.apply(h, m, f_logits, m_logits, w, eps, out_dtype)


@triton.jit(do_not_specialize=["n_elements"])
def _add_cast_kernel(a_ptr, b_ptr, y_ptr, n_elements, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    av = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, _cast_out(av + bv, y_ptr, OUT_BF16), mask=mask)


class _FusedAddCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        ac, bc = a.contiguous(), b.contiguous()
        y = torch.empty(ac.shape, device=ac.device, dtype=out_dtype)
        n = ac.numel()
        aligned = ((ac.data_ptr() | bc.data_ptr()) & 15) == 0
        key = (7, ac.device.index, ac.dtype, bc.dtype, out_dtype) if aligned else None
        _fast_launch(_add_cast_kernel, (triton.cdiv(n, 1024),), (ac, bc, y, n), key=key, OUT_BF16=out_dtype == torch.bfloat16, BLOCK=1024, num_warps=4)
        ctx.a_dtype, ctx.b_dtype = a.dtype, b.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        na, nb = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (na or nb):
            return None, None, None
        da = None
        if na:
            da = grad_out if grad_out.dtype == ctx.a_dtype else grad_out.to(ctx.a_dtype)
        db = None
        if nb:
            if na and ctx.b_dtype == ctx.a_dtype:
                db = da
            else:
                db = grad_out if grad_out.dtype == ctx.b_dtype else grad_out.to(ctx.b_dtype)
        return da, db, None


def fused_add_cast(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return _FusedAddCast.apply(a, b, out_dtype)


@triton.jit(do_not_specialize=["S", "H", "D", "threshold", "ss_h", "ss_d", "st_b", "st_s"])
def _l2_clip_fwd_kernel(
    x_ptr, s_ptr, tau_ptr, y_ptr, sx_b, sx_s, sx_h, sx_d, ss_h, ss_d, st_b, st_s, sy_b, sy_s, sy_h, sy_d,
    S, H, D, threshold, HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bs = tl.program_id(0)
    b, s = bs // S, bs % S
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    tau = tl.load(tau_ptr + b * st_b + s * st_s).to(tl.float32) if HAS_TAU else 1.0
    x_tok, y_tok = x_ptr + b * sx_b + s * sx_s, y_ptr + b * sy_b + s * sy_s
    for h in range(H):
        u = tl.load(x_tok + h * sx_h + offs * sx_d, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            u = u * tl.load(s_ptr + h * ss_h + offs * ss_d, mask=mask, other=0.0).to(tl.float32)
        raw_f = tl.div_rn(threshold, tl.sqrt_rn(tl.sum(u * u, axis=0)) + 1e-6)
        out = _cast_out(u * tl.where(raw_f < 1.0, raw_f, 1.0), y_ptr, OUT_BF16)
        if HAS_TAU:
            out = _cast_out(out.to(tl.float32) * tau, y_ptr, OUT_BF16)
        tl.store(y_tok + h * sy_h + offs * sy_d, out, mask=mask)


@triton.jit(do_not_specialize=["S", "H", "D", "threshold", "ss_h", "ss_d", "st_b", "st_s"])
def _l2_clip_bwd_kernel(
    dy_ptr, x_ptr, s_ptr, tau_ptr, dx_ptr, ds_ptr,
    sdy_b, sdy_s, sdy_h, sdy_d, sx_b, sx_s, sx_h, sx_d, ss_h, ss_d, st_b, st_s, sdx_b, sdx_s, sdx_h, sdx_d,
    S, H, D, threshold, HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr, NEED_DX: tl.constexpr, NEED_DS: tl.constexpr,
    OUT_BF16: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bs = tl.program_id(0)
    b, s = bs // S, bs % S
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    tau = tl.load(tau_ptr + b * st_b + s * st_s).to(tl.float32) if HAS_TAU else 1.0
    dy_tok, x_tok, dx_tok = dy_ptr + b * sdy_b + s * sdy_s, x_ptr + b * sx_b + s * sx_s, dx_ptr + b * sdx_b + s * sdx_s
    for h in range(H):
        dy = tl.load(dy_tok + h * sdy_h + offs * sdy_d, mask=mask, other=0.0).to(tl.float32)
        if HAS_TAU:
            dy = dy * tau
        xf = tl.load(x_tok + h * sx_h + offs * sx_d, mask=mask, other=0.0).to(tl.float32)
        sf = tl.load(s_ptr + h * ss_h + offs * ss_d, mask=mask, other=0.0).to(tl.float32) if HAS_SCALE else 1.0
        u = xf * sf if HAS_SCALE else xf
        norm = tl.sqrt_rn(tl.sum(u * u, axis=0))
        denom = norm + 1e-6
        raw_f = tl.div_rn(threshold, denom)
        du = tl.where((raw_f < 1.0) & (norm > 0.0), raw_f * (dy - tl.div_rn(tl.sum(dy * u, axis=0), tl.where(norm > 0.0, norm * denom, 1.0)) * u), dy)
        if NEED_DX:
            tl.store(dx_tok + h * sdx_h + offs * sdx_d, _cast_out(du * sf if HAS_SCALE else du, dx_ptr, OUT_BF16), mask=mask)
        if NEED_DS:
            tl.atomic_add(ds_ptr + h * D + offs, du * xf, mask=mask)


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: float, scale: torch.Tensor | None, log_scale: torch.Tensor | None, transpose_12: bool) -> torch.Tensor:
        B, S, H, D = x.shape
        y = torch.empty((B, H, S, D), device=x.device, dtype=x.dtype) if transpose_12 else torch.empty_like(x)
        sy_b, sy_s, sy_h, sy_d = (y.stride(0), y.stride(2), y.stride(1), y.stride(3)) if transpose_12 else y.stride()
        has_scale, has_tau = scale is not None, log_scale is not None
        st_b = log_scale.stride(0) if (has_tau and log_scale.shape[0] > 1) else 0
        st_s = log_scale.stride(1) if has_tau else 0
        ss_h, ss_d = (scale.stride(0), scale.stride(1)) if has_scale else (0, 0)
        block_d = triton.next_power_of_2(D)
        s_arg, t_arg = (scale if has_scale else x), (log_scale if has_tau else x)
        sxb, sxs, sxh, sxd = x.stride()
        aligned = sxd == 1 and sy_d == 1 and ((x.data_ptr() | s_arg.data_ptr() | t_arg.data_ptr() | sxb | sxs | sxh | sy_b | sy_s | sy_h) & 15) == 0 and min(sxb, sxs, sxh, sy_b, sy_s, sy_h) != 1
        key = (8, x.device.index, x.dtype, s_arg.dtype, t_arg.dtype, has_scale, has_tau, block_d) if aligned else None
        _fast_launch(_l2_clip_fwd_kernel, (B * S,), (x, s_arg, t_arg, y, sxb, sxs, sxh, sxd, ss_h, ss_d, st_b, st_s, sy_b, sy_s, sy_h, sy_d, S, H, D, float(threshold)), key=key, HAS_SCALE=has_scale, HAS_TAU=has_tau, OUT_BF16=x.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        ctx.save_for_backward(x, scale, log_scale)
        ctx.threshold, ctx.transpose_12 = float(threshold), transpose_12
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, scale, log_scale = ctx.saved_tensors
        need_dx, need_ds = ctx.needs_input_grad[0], scale is not None and ctx.needs_input_grad[2]
        if not (need_dx or need_ds):
            return None, None, None, None, None
        B, S, H, D = x.shape
        sdy_b, sdy_s, sdy_h, sdy_d = (grad_out.stride(0), grad_out.stride(2), grad_out.stride(1), grad_out.stride(3)) if ctx.transpose_12 else grad_out.stride()
        dx = torch.empty_like(x) if need_dx else x
        ds = torch.zeros((H, D), device=x.device, dtype=torch.float32) if need_ds else x
        has_scale, has_tau = scale is not None, log_scale is not None
        st_b = log_scale.stride(0) if (has_tau and log_scale.shape[0] > 1) else 0
        st_s = log_scale.stride(1) if has_tau else 0
        ss_h, ss_d = (scale.stride(0), scale.stride(1)) if has_scale else (0, 0)
        block_d = triton.next_power_of_2(D)
        s_arg, t_arg = (scale if has_scale else x), (log_scale if has_tau else x)
        sxb, sxs, sxh, sxd = x.stride()
        sdxb, sdxs, sdxh, sdxd = dx.stride()
        aligned = sdy_d == 1 and sxd == 1 and sdxd == 1 and ((grad_out.data_ptr() | x.data_ptr() | s_arg.data_ptr() | t_arg.data_ptr() | sdy_b | sdy_s | sdy_h | sxb | sxs | sxh | sdxb | sdxs | sdxh) & 15) == 0 and min(sdy_b, sdy_s, sdy_h, sxb, sxs, sxh, sdxb, sdxs, sdxh) != 1
        key = (9, x.device.index, grad_out.dtype, x.dtype, s_arg.dtype, t_arg.dtype, has_scale, has_tau, need_dx, need_ds, block_d) if aligned else None
        _fast_launch(_l2_clip_bwd_kernel, (B * S,), (grad_out, x, s_arg, t_arg, dx, ds, sdy_b, sdy_s, sdy_h, sdy_d, sxb, sxs, sxh, sxd, ss_h, ss_d, st_b, st_s, sdxb, sdxs, sdxh, sdxd, S, H, D, ctx.threshold), key=key, HAS_SCALE=has_scale, HAS_TAU=has_tau, NEED_DX=need_dx, NEED_DS=need_ds, OUT_BF16=x.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        return (dx if need_dx else None), None, (ds.to(scale.dtype) if need_ds else None), None, None


def fused_l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None, log_scale: torch.Tensor | None = None, *, transpose_12: bool = False) -> torch.Tensor:
    return _FusedL2Clip.apply(x, threshold, scale, log_scale, transpose_12)


@triton.jit(do_not_specialize=["S", "H", "D", "inv_d", "eps"])
def _unweighted_rmsnorm_t12_fwd_kernel(
    x_ptr, y_ptr, sx_b, sx_s, sx_h, sx_d, sy_b, sy_h, sy_s, sy_d, S, H, D, inv_d, eps,
    OUT_BF16: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bs = tl.program_id(0)
    b, s = bs // S, bs % S
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x_tok, y_tok = x_ptr + b * sx_b + s * sx_s, y_ptr + b * sy_b + s * sy_s
    for h in range(H):
        xf = tl.load(x_tok + h * sx_h + offs * sx_d, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(xf * xf, axis=0) * inv_d + eps))
        tl.store(y_tok + h * sy_h + offs * sy_d, _cast_out(xf * rstd, y_ptr, OUT_BF16), mask=mask)


@triton.jit(do_not_specialize=["S", "H", "D", "inv_d", "eps"])
def _unweighted_rmsnorm_t12_bwd_kernel(
    dy_ptr, x_ptr, dx_ptr, sdy_b, sdy_h, sdy_s, sdy_d, sx_b, sx_s, sx_h, sx_d, sdx_b, sdx_s, sdx_h, sdx_d,
    S, H, D, inv_d, eps, OUT_BF16: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bs = tl.program_id(0)
    b, s = bs // S, bs % S
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x_tok, dy_tok, dx_tok = x_ptr + b * sx_b + s * sx_s, dy_ptr + b * sdy_b + s * sdy_s, dx_ptr + b * sdx_b + s * sdx_s
    for h in range(H):
        xf = tl.load(x_tok + h * sx_h + offs * sx_d, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_tok + h * sdy_h + offs * sdy_d, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(xf * xf, axis=0) * inv_d + eps))
        yh = xf * rstd
        tl.store(dx_tok + h * sdx_h + offs * sdx_d, _cast_out((dy - yh * (tl.sum(dy * yh, axis=0) * inv_d)) * rstd, dx_ptr, OUT_BF16), mask=mask)


class _FusedUnweightedRMSNormT12(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        B, S, H, D = x.shape
        y = torch.empty((B, H, S, D), device=x.device, dtype=x.dtype)
        block_d = triton.next_power_of_2(D)
        sxb, sxs, sxh, sxd = x.stride()
        syb, syh, sys, syd = y.stride()
        aligned = sxd == 1 and syd == 1 and ((x.data_ptr() | sxb | sxs | sxh | syb | syh | sys) & 15) == 0 and min(sxb, sxs, sxh, syb, syh, sys) != 1
        key = (10, x.device.index, x.dtype, block_d) if aligned else None
        _fast_launch(_unweighted_rmsnorm_t12_fwd_kernel, (B * S,), (x, y, sxb, sxs, sxh, sxd, syb, syh, sys, syd, S, H, D, 1.0 / D, float(eps)), key=key, OUT_BF16=x.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        ctx.save_for_backward(x)
        ctx.eps = float(eps)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        B, S, H, D = x.shape
        dx = torch.empty_like(x)
        block_d = triton.next_power_of_2(D)
        sdyb, sdyh, sdys, sdyd = grad_out.stride()
        sxb, sxs, sxh, sxd = x.stride()
        sdxb, sdxs, sdxh, sdxd = dx.stride()
        aligned = sdyd == 1 and sxd == 1 and sdxd == 1 and ((grad_out.data_ptr() | x.data_ptr() | sdyb | sdyh | sdys | sxb | sxs | sxh | sdxb | sdxs | sdxh) & 15) == 0 and min(sdyb, sdyh, sdys, sxb, sxs, sxh, sdxb, sdxs, sdxh) != 1
        key = (11, x.device.index, grad_out.dtype, x.dtype, block_d) if aligned else None
        _fast_launch(_unweighted_rmsnorm_t12_bwd_kernel, (B * S,), (grad_out, x, dx, sdyb, sdyh, sdys, sdyd, sxb, sxs, sxh, sxd, sdxb, sdxs, sdxh, sdxd, S, H, D, 1.0 / D, ctx.eps), key=key, OUT_BF16=x.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        return dx, None


def fused_unweighted_rmsnorm_transpose(x: torch.Tensor, eps: float) -> torch.Tensor:
    return _FusedUnweightedRMSNormT12.apply(x, eps)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_mul_fwd_kernel(x_ptr, g_ptr, y_ptr, n_elements, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, _cast_out(x * tl.sigmoid(g), y_ptr, OUT_BF16), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_mul_bwd_kernel(
    dy_ptr, x_ptr, g_ptr, dx_ptr, dg_ptr, n_elements,
    NEED_DX: tl.constexpr, NEED_DG: tl.constexpr, DX_BF16: tl.constexpr, DG_BF16: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    if NEED_DX:
        tl.store(dx_ptr + offs, _cast_out(dy * sig, dx_ptr, DX_BF16), mask=mask)
    if NEED_DG:
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dg_ptr + offs, _cast_out(dy * x * sig * (1.0 - sig), dg_ptr, DG_BF16), mask=mask)


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        xc, gc = x.contiguous(), gate_logits.contiguous()
        y = torch.empty_like(xc)
        n = xc.numel()
        aligned = ((xc.data_ptr() | gc.data_ptr()) & 15) == 0
        key = (12, xc.device.index, xc.dtype, gc.dtype) if aligned else None
        _fast_launch(_sigmoid_gate_mul_fwd_kernel, (triton.cdiv(n, 1024),), (xc, gc, y, n), key=key, OUT_BF16=xc.dtype == torch.bfloat16, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(xc, gc)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xc, gc = ctx.saved_tensors
        need_dx, need_dg = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_dx or need_dg):
            return None, None
        dy = grad_out.contiguous()
        dx = torch.empty_like(xc) if need_dx else xc
        dg = torch.empty_like(gc) if need_dg else gc
        n = xc.numel()
        aligned = ((dy.data_ptr() | xc.data_ptr() | gc.data_ptr()) & 15) == 0
        key = (13, xc.device.index, dy.dtype, xc.dtype, gc.dtype, need_dx, need_dg) if aligned else None
        _fast_launch(_sigmoid_gate_mul_bwd_kernel, (triton.cdiv(n, 1024),), (dy, xc, gc, dx, dg, n), key=key, NEED_DX=need_dx, NEED_DG=need_dg, DX_BF16=xc.dtype == torch.bfloat16, DG_BF16=gc.dtype == torch.bfloat16, BLOCK=1024, num_warps=4)
        return (dx if need_dx else None), (dg if need_dg else None)


def fused_sigmoid_gate_mul(x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return _FusedSigmoidGateMul.apply(x, gate_logits)


@triton.jit(do_not_specialize=["S", "H", "D", "sl_b", "sl_h", "sl_s", "ss_b", "ss_h", "ss_s"])
def _sink_scale_t12_fwd_kernel(
    out_ptr, lse_ptr, sink_ptr, y_ptr,
    so_b, so_h, so_s, so_d, sl_b, sl_h, sl_s, ss_b, ss_h, ss_s, sy_b, sy_s, sy_h, sy_d,
    S, H, D, OUT_BF16: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bs = tl.program_id(0)
    b, s = bs // S, bs % S
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    o_tok, y_tok = out_ptr + b * so_b + s * so_s, y_ptr + b * sy_b + s * sy_s
    l_tok, s_tok = lse_ptr + b * sl_b + s * sl_s, sink_ptr + b * ss_b + s * ss_s
    for h in range(H):
        share = tl.sigmoid(tl.load(l_tok + h * sl_h).to(tl.float32) - tl.load(s_tok + h * ss_h).to(tl.float32))
        o = tl.load(o_tok + h * so_h + offs * so_d, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_tok + h * sy_h + offs * sy_d, _cast_out(o * share, y_ptr, OUT_BF16), mask=mask)


@triton.jit(do_not_specialize=["S", "H", "D", "sl_b", "sl_h", "sl_s", "ss_b", "ss_h", "ss_s"])
def _sink_scale_t12_bwd_kernel(
    dy_ptr, out_ptr, lse_ptr, sink_ptr, do_ptr, dlse_ptr, dsink_ptr,
    sdy_b, sdy_s, sdy_h, sdy_d, so_b, so_h, so_s, so_d, sl_b, sl_h, sl_s, ss_b, ss_h, ss_s,
    sdo_b, sdo_h, sdo_s, sdo_d, S, H, D,
    NEED_DO: tl.constexpr, NEED_DLSE: tl.constexpr, NEED_DSINK: tl.constexpr,
    DO_BF16: tl.constexpr, DS_BF16: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bs = tl.program_id(0)
    b, s = bs // S, bs % S
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    dy_tok, o_tok, do_tok = dy_ptr + b * sdy_b + s * sdy_s, out_ptr + b * so_b + s * so_s, do_ptr + b * sdo_b + s * sdo_s
    l_tok, s_tok = lse_ptr + b * sl_b + s * sl_s, sink_ptr + b * ss_b + s * ss_s
    for h in range(H):
        share = tl.sigmoid(tl.load(l_tok + h * sl_h).to(tl.float32) - tl.load(s_tok + h * ss_h).to(tl.float32))
        dy = tl.load(dy_tok + h * sdy_h + offs * sdy_d, mask=mask, other=0.0).to(tl.float32)
        if NEED_DO:
            tl.store(do_tok + h * sdo_h + offs * sdo_d, _cast_out(dy * share, do_ptr, DO_BF16), mask=mask)
        if NEED_DLSE or NEED_DSINK:
            o = tl.load(o_tok + h * so_h + offs * so_d, mask=mask, other=0.0).to(tl.float32)
            ds = tl.sum(dy * o, axis=0) * share * (1.0 - share)
            idx = (b * H + h) * S + s
            if NEED_DLSE:
                tl.store(dlse_ptr + idx, ds)
            if NEED_DSINK:
                tl.store(dsink_ptr + idx, _cast_out(-ds, dsink_ptr, DS_BF16))


class _FusedSinkScaleT12(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        B, H, S, D = out.shape
        y = torch.empty((B, S, H, D), device=out.device, dtype=out.dtype)
        s3 = sinks.squeeze(-1)
        block_d = triton.next_power_of_2(D)
        sob, soh, sos, sod = out.stride()
        syb, sys, syh, syd = y.stride()
        aligned = sod == 1 and syd == 1 and ((out.data_ptr() | lse.data_ptr() | s3.data_ptr() | sob | soh | sos | syb | sys | syh) & 15) == 0 and min(sob, soh, sos, syb, sys, syh) != 1
        key = (14, out.device.index, out.dtype, lse.dtype, s3.dtype, block_d) if aligned else None
        _fast_launch(_sink_scale_t12_fwd_kernel, (B * S,), (out, lse, s3, y, sob, soh, sos, sod, lse.stride(0), lse.stride(1), lse.stride(2), s3.stride(0), s3.stride(1), s3.stride(2), syb, sys, syh, syd, S, H, D), key=key, OUT_BF16=out.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        ctx.save_for_backward(out, lse, s3)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        out, lse, s3 = ctx.saved_tensors
        need_do, need_dlse, need_dsink = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        if not (need_do or need_dlse or need_dsink):
            return None, None, None
        B, H, S, D = out.shape
        do = torch.empty_like(out) if need_do else out
        dlse = torch.empty((B, H, S), device=out.device, dtype=torch.float32) if need_dlse else lse
        dsink = torch.empty((B, H, S), device=out.device, dtype=s3.dtype) if need_dsink else s3
        block_d = triton.next_power_of_2(D)
        sdyb, sdys, sdyh, sdyd = grad_out.stride()
        sob, soh, sos, sod = out.stride()
        sdob, sdoh, sdos, sdod = do.stride()
        aligned = sdyd == 1 and sod == 1 and sdod == 1 and ((grad_out.data_ptr() | out.data_ptr() | lse.data_ptr() | s3.data_ptr() | sdyb | sdys | sdyh | sob | soh | sos | sdob | sdoh | sdos) & 15) == 0 and min(sdyb, sdys, sdyh, sob, soh, sos, sdob, sdoh, sdos) != 1
        key = (15, out.device.index, grad_out.dtype, out.dtype, lse.dtype, s3.dtype, need_do, need_dlse, need_dsink, block_d) if aligned else None
        _fast_launch(_sink_scale_t12_bwd_kernel, (B * S,), (grad_out, out, lse, s3, do, dlse, dsink, sdyb, sdys, sdyh, sdyd, sob, soh, sos, sod, lse.stride(0), lse.stride(1), lse.stride(2), s3.stride(0), s3.stride(1), s3.stride(2), sdob, sdoh, sdos, sdod, S, H, D), key=key, NEED_DO=need_do, NEED_DLSE=need_dlse, NEED_DSINK=need_dsink, DO_BF16=out.dtype == torch.bfloat16, DS_BF16=s3.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        return (do if need_do else None), (dlse.to(lse.dtype) if need_dlse else None), (dsink.unsqueeze(-1) if need_dsink else None)


def fused_sink_scale_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    return _FusedSinkScaleT12.apply(out, lse, sinks)
