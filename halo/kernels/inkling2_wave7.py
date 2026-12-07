from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import inkling2_wave11_enabled

_FAST_CACHE: dict[tuple, tuple] = {}


def _fast_launch(kernel, grid: tuple[int, ...], runtime_args: tuple, **kwargs) -> None:
    if not inkling2_wave11_enabled():
        kernel[grid](*runtime_args, **kwargs)
        return
    sig = tuple(
        (a.dtype, (a.data_ptr() & 15) == 0) if isinstance(a, torch.Tensor)
        else (0 if a == 0 else 1 if a == 1 else 2 if (a & 15) == 0 else 3) if isinstance(a, int)
        else 4
        for a in runtime_args
    )
    ck_key = (id(kernel), torch.cuda.current_device(), tuple(kwargs.values()), sig)
    entry = _FAST_CACHE.get(ck_key)
    if entry is not None:
        run_fn, fn_h, pm, extra = entry
        gx = grid[0]
        gy = grid[1] if len(grid) > 1 else 1
        gz = grid[2] if len(grid) > 2 else 1
        run_fn(gx, gy, gz, torch.cuda.current_stream().cuda_stream, fn_h, pm, None, None, None, *runtime_args, *extra)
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
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
        N = x.shape[-1]
        x2d = x.reshape(-1, N)
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        y2d = torch.empty_like(x2d)
        has_w = weight is not None
        wc = weight.contiguous() if has_w else x2d
        block_n = min(4096, triton.next_power_of_2(N))
        _fast_launch(_inkling2_rmsnorm_fwd_kernel, (x2d.shape[0],), (x2d, wc, y2d, x2d.stride(0), y2d.stride(0), N, 1.0 / N, float(eps)), HAS_W=has_w, OUT_BF16=x.dtype == torch.bfloat16, BLOCK_N=block_n, num_warps=4 if block_n <= 1024 else 8)
        ctx.save_for_backward(x2d, wc if has_w else None)
        ctx.eps, ctx.x_shape = float(eps), x.shape
        return y2d.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, wc = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[0], wc is not None and ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None
        N = x2d.shape[-1]
        dy2d = grad_out.reshape(-1, N)
        if dy2d.stride(-1) != 1:
            dy2d = dy2d.contiguous()
        dx2d = torch.empty_like(x2d) if need_dx else x2d
        dw = torch.zeros((N,), device=x2d.device, dtype=torch.float32) if need_dw else x2d
        block_n = min(4096, triton.next_power_of_2(N))
        _fast_launch(_inkling2_rmsnorm_bwd_kernel, (x2d.shape[0],), (dy2d, x2d, wc if wc is not None else x2d, dx2d, dw, dy2d.stride(0), x2d.stride(0), dx2d.stride(0), N, 1.0 / N, ctx.eps), HAS_W=wc is not None, NEED_DX=need_dx, NEED_DW=need_dw, OUT_BF16=x2d.dtype == torch.bfloat16, BLOCK_N=block_n, num_warps=4 if block_n <= 1024 else 8)
        return (dx2d.view(ctx.x_shape) if need_dx else None), (dw.to(wc.dtype) if need_dw else None), None


def fused_inkling2_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    return _FusedInkling2RMSNorm.apply(x, weight, eps)


@triton.jit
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


@triton.jit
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
        _fast_launch(_l2_clip_fwd_kernel, (B * S,), (x, scale if has_scale else x, log_scale if has_tau else x, y, x.stride(0), x.stride(1), x.stride(2), x.stride(3), ss_h, ss_d, st_b, st_s, sy_b, sy_s, sy_h, sy_d, S, H, D, float(threshold)), HAS_SCALE=has_scale, HAS_TAU=has_tau, OUT_BF16=x.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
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
        _fast_launch(_l2_clip_bwd_kernel, (B * S,), (grad_out, x, scale if has_scale else x, log_scale if has_tau else x, dx, ds, sdy_b, sdy_s, sdy_h, sdy_d, x.stride(0), x.stride(1), x.stride(2), x.stride(3), ss_h, ss_d, st_b, st_s, dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3), S, H, D, ctx.threshold), HAS_SCALE=has_scale, HAS_TAU=has_tau, NEED_DX=need_dx, NEED_DS=need_ds, OUT_BF16=x.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        return (dx if need_dx else None), None, (ds.to(scale.dtype) if need_ds else None), None, None


def fused_l2_clip(
    x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None,
    log_scale: torch.Tensor | None = None, *, transpose_12: bool = False,
) -> torch.Tensor:
    return _FusedL2Clip.apply(x, threshold, scale, log_scale, transpose_12)


@triton.jit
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


@triton.jit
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
        _fast_launch(_unweighted_rmsnorm_t12_fwd_kernel, (B * S,), (x, y, x.stride(0), x.stride(1), x.stride(2), x.stride(3), y.stride(0), y.stride(1), y.stride(2), y.stride(3), S, H, D, 1.0 / D, float(eps)), OUT_BF16=x.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        ctx.save_for_backward(x)
        ctx.eps = float(eps)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        B, S, H, D = x.shape
        dx = torch.empty_like(x)
        block_d = triton.next_power_of_2(D)
        _fast_launch(_unweighted_rmsnorm_t12_bwd_kernel, (B * S,), (grad_out, x, dx, grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3), x.stride(0), x.stride(1), x.stride(2), x.stride(3), dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3), S, H, D, 1.0 / D, ctx.eps), OUT_BF16=x.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        return dx, None


def fused_unweighted_rmsnorm_transpose(x: torch.Tensor, eps: float) -> torch.Tensor:
    return _FusedUnweightedRMSNormT12.apply(x, eps)


@triton.jit
def _sigmoid_gate_mul_fwd_kernel(x_ptr, g_ptr, y_ptr, n_elements, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, _cast_out(x * tl.sigmoid(g), y_ptr, OUT_BF16), mask=mask)


@triton.jit
def _sigmoid_gate_mul_bwd_kernel(
    dy_ptr, x_ptr, g_ptr, dx_ptr, dg_ptr, n_elements,
    NEED_DX: tl.constexpr, NEED_DG: tl.constexpr, DX_BF16: tl.constexpr, DG_BF16: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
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
        _fast_launch(_sigmoid_gate_mul_fwd_kernel, (triton.cdiv(n, 1024),), (xc, gc, y, n), OUT_BF16=xc.dtype == torch.bfloat16, BLOCK=1024, num_warps=4)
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
        _fast_launch(_sigmoid_gate_mul_bwd_kernel, (triton.cdiv(n, 1024),), (dy, xc, gc, dx, dg, n), NEED_DX=need_dx, NEED_DG=need_dg, DX_BF16=xc.dtype == torch.bfloat16, DG_BF16=gc.dtype == torch.bfloat16, BLOCK=1024, num_warps=4)
        return (dx if need_dx else None), (dg if need_dg else None)


def fused_sigmoid_gate_mul(x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return _FusedSigmoidGateMul.apply(x, gate_logits)


@triton.jit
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


@triton.jit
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
        _fast_launch(_sink_scale_t12_fwd_kernel, (B * S,), (out, lse, s3, y, out.stride(0), out.stride(1), out.stride(2), out.stride(3), lse.stride(0), lse.stride(1), lse.stride(2), s3.stride(0), s3.stride(1), s3.stride(2), y.stride(0), y.stride(1), y.stride(2), y.stride(3), S, H, D), OUT_BF16=out.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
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
        _fast_launch(_sink_scale_t12_bwd_kernel, (B * S,), (grad_out, out, lse, s3, do, dlse, dsink, grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3), out.stride(0), out.stride(1), out.stride(2), out.stride(3), lse.stride(0), lse.stride(1), lse.stride(2), s3.stride(0), s3.stride(1), s3.stride(2), do.stride(0), do.stride(1), do.stride(2), do.stride(3), S, H, D), NEED_DO=need_do, NEED_DLSE=need_dlse, NEED_DSINK=need_dsink, DO_BF16=out.dtype == torch.bfloat16, DS_BF16=s3.dtype == torch.bfloat16, BLOCK_D=block_d, num_warps=2 if block_d <= 64 else 4)
        return (do if need_do else None), (dlse.to(lse.dtype) if need_dlse else None), (dsink.unsqueeze(-1) if need_dsink else None)


def fused_sink_scale_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    return _FusedSinkScaleT12.apply(out, lse, sinks)
