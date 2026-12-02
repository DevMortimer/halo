"""Deterministic, zero-atomic, zero-sync Triton kernels for Meta Muse Glimmer and Muse Spark."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import muse_kernels_enabled

_MUSE_KERNELS_ENABLED = muse_kernels_enabled()


def _as_rows(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    return tensor.reshape(-1, tensor.shape[-1])


def _tile_2d(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, out_ptr, n_rows, width, sx, sg, BLOCK_M: tl.constexpr, ROWS: tl.constexpr):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = cmask & (row < n_rows)
        x = tl.load(x_ptr + row * sx + cols, mask=mask).to(tl.float32)
        g = tl.load(g_ptr + row * sg + cols, mask=mask).to(tl.float32)
        tl.store(out_ptr + row * width + cols, x * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _sigmoid_mul_bwd_kernel(
    x_ptr, g_ptr, do_ptr, dx_ptr, dg_ptr, n_rows, width, sx, sg, BLOCK_M: tl.constexpr, ROWS: tl.constexpr
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = cmask & (row < n_rows)
        x = tl.load(x_ptr + row * sx + cols, mask=mask).to(tl.float32)
        g = tl.load(g_ptr + row * sg + cols, mask=mask).to(tl.float32)
        do = tl.load(do_ptr + row * width + cols, mask=mask).to(tl.float32)
        s = tl.sigmoid(g)
        tl.store(dx_ptr + row * width + cols, do * s, mask=mask)
        tl.store(dg_ptr + row * width + cols, do * x * s * (1.0 - s), mask=mask)


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2d, g2d = _as_rows(x), _as_rows(gate)
        n_rows, width = x2d.shape
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        if n_rows > 0:
            grid, tile = _tile_2d(n_rows, width)
            _sigmoid_mul_fwd_kernel[grid](x2d, g2d, out, n_rows, width, x2d.stride(0), g2d.stride(0), **tile)
        ctx.save_for_backward(x2d, g2d)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, g2d = ctx.saved_tensors
        n_rows, width = x2d.shape
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        dg = torch.empty((n_rows, width), device=g2d.device, dtype=g2d.dtype)
        if n_rows > 0:
            grid, tile = _tile_2d(n_rows, width)
            _sigmoid_mul_bwd_kernel[grid](
                x2d,
                g2d,
                grad_out.contiguous().view(n_rows, width),
                dx,
                dg,
                n_rows,
                width,
                x2d.stride(0),
                g2d.stride(0),
                **tile,
            )
        return dx.view(ctx.shape), dg.view(ctx.shape)


def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if _MUSE_KERNELS_ENABLED and x.is_cuda and gate.is_cuda and x.shape == gate.shape:
        return _FusedSigmoidMul.apply(x, gate)
    return x * torch.sigmoid(gate)


@triton.jit(do_not_specialize=["n_rows"])
def _silu_mul_fwd_kernel(g_ptr, u_ptr, out_ptr, n_rows, width, sg, su, BLOCK_M: tl.constexpr, ROWS: tl.constexpr):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = cmask & (row < n_rows)
        g = tl.load(g_ptr + row * sg + cols, mask=mask).to(tl.float32)
        u = tl.load(u_ptr + row * su + cols, mask=mask).to(tl.float32)
        tl.store(out_ptr + row * width + cols, (g * tl.sigmoid(g)) * u, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _silu_mul_bwd_kernel(
    g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, n_rows, width, sg, su, BLOCK_M: tl.constexpr, ROWS: tl.constexpr
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = cmask & (row < n_rows)
        g = tl.load(g_ptr + row * sg + cols, mask=mask).to(tl.float32)
        u = tl.load(u_ptr + row * su + cols, mask=mask).to(tl.float32)
        do = tl.load(do_ptr + row * width + cols, mask=mask).to(tl.float32)
        s = tl.sigmoid(g)
        tl.store(du_ptr + row * width + cols, do * (g * s), mask=mask)
        tl.store(dg_ptr + row * width + cols, do * u * s * (1.0 + g * (1.0 - s)), mask=mask)


class _FusedSiluMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        shape = gate.shape
        g2d, u2d = _as_rows(gate), _as_rows(up)
        n_rows, width = g2d.shape
        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        if n_rows > 0:
            grid, tile = _tile_2d(n_rows, width)
            _silu_mul_fwd_kernel[grid](g2d, u2d, out, n_rows, width, g2d.stride(0), u2d.stride(0), **tile)
        ctx.save_for_backward(g2d, u2d)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g2d, u2d = ctx.saved_tensors
        n_rows, width = g2d.shape
        dg = torch.empty((n_rows, width), device=g2d.device, dtype=g2d.dtype)
        du = torch.empty((n_rows, width), device=u2d.device, dtype=u2d.dtype)
        if n_rows > 0:
            grid, tile = _tile_2d(n_rows, width)
            _silu_mul_bwd_kernel[grid](
                g2d,
                u2d,
                grad_out.contiguous().view(n_rows, width),
                dg,
                du,
                n_rows,
                width,
                g2d.stride(0),
                u2d.stride(0),
                **tile,
            )
        return dg.view(ctx.shape), du.view(ctx.shape)


def fused_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if _MUSE_KERNELS_ENABLED and gate.is_cuda and up.is_cuda and gate.shape == up.shape:
        return _FusedSiluMul.apply(gate, up)
    return F.silu(gate) * up


@triton.jit(do_not_specialize=["n_rows"])
def _weightless_rms_fwd_kernel(x_ptr, out_ptr, rstd_ptr, n_rows, width, sx, eps, scale, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * width + cols, x * (rstd * scale), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _weightless_rms_bwd_kernel(x_ptr, rstd_ptr, do_ptr, dx_ptr, n_rows, width, sx, scale, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(do_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    g = do * scale
    dot = tl.sum(g * x, axis=0) / width
    dx = rstd * (g - x * (rstd * rstd * dot))
    tl.store(dx_ptr + row * width + cols, dx, mask=mask)


class _FusedWeightlessRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, scale: float) -> torch.Tensor:
        shape = x.shape
        x2d = _as_rows(x)
        n_rows, width = x2d.shape
        block = triton.next_power_of_2(width)
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            nw = 2 if block <= 128 else (4 if block <= 1024 else 8)
            _weightless_rms_fwd_kernel[(n_rows,)](
                x2d, out, rstd, n_rows, width, x2d.stride(0), eps, scale, BLOCK=block, num_warps=nw
            )
        ctx.save_for_backward(x2d, rstd)
        ctx.scale = scale
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, rstd = ctx.saved_tensors
        n_rows, width = x2d.shape
        block = triton.next_power_of_2(width)
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        if n_rows > 0:
            nw = 2 if block <= 128 else (4 if block <= 1024 else 8)
            _weightless_rms_bwd_kernel[(n_rows,)](
                x2d,
                rstd,
                grad_out.contiguous().view(n_rows, width),
                dx,
                n_rows,
                width,
                x2d.stride(0),
                ctx.scale,
                BLOCK=block,
                num_warps=nw,
            )
        return dx.view(ctx.shape), None, None


def fused_weightless_rms_norm(x: torch.Tensor, eps: float, scale: float = 1.0) -> torch.Tensor:
    if _MUSE_KERNELS_ENABLED and x.is_cuda and x.shape[-1] <= 8192:
        return _FusedWeightlessRMSNorm.apply(x, float(eps), float(scale))
    out = F.rms_norm(x, (x.shape[-1],), None, eps)
    return out if scale == 1.0 else out * scale


@triton.jit(do_not_specialize=["n_rows"])
def _rms_sigmoid_mul_fwd_kernel(x_ptr, g_ptr, out_ptr, rstd_ptr, n_rows, width, sx, sg, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * width + cols, (x * rstd) * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_sigmoid_mul_bwd_kernel(
    x_ptr, g_ptr, rstd_ptr, do_ptr, dx_ptr, dg_ptr, n_rows, width, sx, sg, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(do_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    normed = x * rstd
    s = tl.sigmoid(g)
    tl.store(dg_ptr + row * width + cols, do * normed * s * (1.0 - s), mask=mask)
    dn = do * s
    dot = tl.sum(dn * x, axis=0) / width
    tl.store(dx_ptr + row * width + cols, rstd * (dn - x * (rstd * rstd * dot)), mask=mask)


class _FusedRMSNormSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
        x_shape, g_shape = x.shape, gate.shape
        head_dim = x_shape[-1]
        x2d = x.contiguous().view(-1, head_dim)
        g2d = gate.contiguous().view(-1, head_dim)
        n_rows = x2d.shape[0]
        block = triton.next_power_of_2(head_dim)
        out = torch.empty((n_rows, head_dim), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            nw = 2 if block <= 128 else 4
            _rms_sigmoid_mul_fwd_kernel[(n_rows,)](
                x2d, g2d, out, rstd, n_rows, head_dim, x2d.stride(0), g2d.stride(0), eps, BLOCK=block, num_warps=nw
            )
        ctx.save_for_backward(x2d, g2d, rstd)
        ctx.x_shape = x_shape
        ctx.g_shape = g_shape
        return out.view(g_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, g2d, rstd = ctx.saved_tensors
        n_rows, head_dim = x2d.shape
        block = triton.next_power_of_2(head_dim)
        dx = torch.empty((n_rows, head_dim), device=x2d.device, dtype=x2d.dtype)
        dg = torch.empty((n_rows, head_dim), device=g2d.device, dtype=g2d.dtype)
        if n_rows > 0:
            nw = 2 if block <= 128 else 4
            _rms_sigmoid_mul_bwd_kernel[(n_rows,)](
                x2d,
                g2d,
                rstd,
                grad_out.contiguous().view(n_rows, head_dim),
                dx,
                dg,
                n_rows,
                head_dim,
                x2d.stride(0),
                g2d.stride(0),
                BLOCK=block,
                num_warps=nw,
            )
        return dx.view(ctx.x_shape), dg.view(ctx.g_shape), None


def fused_rms_norm_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    if _MUSE_KERNELS_ENABLED and x.is_cuda and gate.is_cuda and x.shape[-1] <= 512:
        return _FusedRMSNormSigmoidMul.apply(x, gate, float(eps))
    return F.rms_norm(x, (x.shape[-1],), None, eps).reshape(gate.shape) * torch.sigmoid(gate)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_fwd_kernel(
    x_ptr, w_ptr, out_ptr, rstd_ptr, n_rows, width, sx, eps, WEIGHT_DTYPE_ADD: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    scale = (1.0 + w).to(tl.float32) if WEIGHT_DTYPE_ADD else (1.0 + w.to(tl.float32))
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * width + cols, (x * rstd) * scale, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_chunk"])
def _centered_rms_bwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    do_ptr,
    dx_ptr,
    pdw_ptr,
    n_rows,
    width,
    sx,
    rows_per_chunk,
    WEIGHT_DTYPE_ADD: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_chunk
    row_end = tl.minimum(row_start + rows_per_chunk, n_rows)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    scale = (1.0 + w).to(tl.float32) if WEIGHT_DTYPE_ADD else (1.0 + w.to(tl.float32))
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(row_start, row_end):
        x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(do_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        normed = x * rstd
        if NEED_DW:
            dw_acc += do * normed
        g = do * scale
        dot = tl.sum(g * x, axis=0) / width
        tl.store(dx_ptr + row * width + cols, rstd * (g - x * (rstd * rstd * dot)), mask=mask)
    if NEED_DW:
        tl.store(pdw_ptr + pid * width + cols, dw_acc, mask=mask)


class _FusedMuseCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, weight_dtype_add: bool) -> torch.Tensor:
        shape = x.shape
        x2d = _as_rows(x)
        n_rows, width = x2d.shape
        block = triton.next_power_of_2(width)
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            nw = 4 if block <= 1024 else (8 if block <= 4096 else 16)
            _centered_rms_fwd_kernel[(n_rows,)](
                x2d,
                weight,
                out,
                rstd,
                n_rows,
                width,
                x2d.stride(0),
                eps,
                WEIGHT_DTYPE_ADD=weight_dtype_add,
                BLOCK=block,
                num_warps=nw,
            )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        ctx.weight_dtype_add = weight_dtype_add
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        n_rows, width = x2d.shape
        block = triton.next_power_of_2(width)
        need_dw = ctx.needs_input_grad[1]
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        dw = None
        if n_rows > 0:
            nw = 4 if block <= 1024 else (8 if block <= 4096 else 16)
            if need_dw:
                num_chunks = min(n_rows, 128)
                rows_per_chunk = triton.cdiv(n_rows, num_chunks)
                num_chunks = triton.cdiv(n_rows, rows_per_chunk)
                pdw = torch.empty((num_chunks, width), device=x2d.device, dtype=torch.float32)
            else:
                num_chunks = n_rows
                rows_per_chunk = 1
                pdw = weight
            _centered_rms_bwd_kernel[(num_chunks,)](
                x2d,
                weight,
                rstd,
                grad_out.contiguous().view(n_rows, width),
                dx,
                pdw,
                n_rows,
                width,
                x2d.stride(0),
                rows_per_chunk,
                WEIGHT_DTYPE_ADD=ctx.weight_dtype_add,
                NEED_DW=need_dw,
                BLOCK=block,
                num_warps=nw,
            )
            if need_dw:
                dw = pdw.sum(dim=0).to(weight.dtype)
        elif need_dw:
            dw = torch.zeros_like(weight)
        return dx.view(ctx.shape), dw, None, None


def fused_muse_centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, weight_dtype_add: bool = False
) -> torch.Tensor:
    if (
        _MUSE_KERNELS_ENABLED
        and x.is_cuda
        and weight.is_cuda
        and x.shape[-1] <= 8192
        and getattr(weight, "_local_tensor", None) is None
    ):
        return _FusedMuseCenteredRMSNorm.apply(x, weight, float(eps), weight_dtype_add)
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    scale = (1.0 + weight).float() if weight_dtype_add else (1.0 + weight.float())
    return (normed * scale).type_as(x)


@triton.jit(do_not_specialize=["n_rows"])
def _input_scaled_rms_fwd_kernel(x_ptr, w_ptr, out_ptr, rstd_ptr, n_rows, width, sx, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    s = (1.0 + w).to(tl.float32)
    # Match upstream MuseSparkTextInputScaledRMSNorm fp32->x.dtype->fp32 rounding in registers with zero HBM traffic.
    y = (x * s).to(x_ptr.dtype.element_ty).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(y * y, axis=0) / width + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * width + cols, y * rstd, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_chunk"])
def _input_scaled_rms_bwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    do_ptr,
    dx_ptr,
    pdw_ptr,
    n_rows,
    width,
    sx,
    rows_per_chunk,
    NEED_DW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_chunk
    row_end = tl.minimum(row_start + rows_per_chunk, n_rows)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    s = (1.0 + w).to(tl.float32)
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(row_start, row_end):
        x = tl.load(x_ptr + row * sx + cols, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(do_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        y = (x * s).to(x_ptr.dtype.element_ty).to(tl.float32)
        dot = tl.sum(do * y, axis=0) / width
        dy = rstd * (do - y * (rstd * rstd * dot))
        tl.store(dx_ptr + row * width + cols, dy * s, mask=mask)
        if NEED_DW:
            dw_acc += dy * x
    if NEED_DW:
        tl.store(pdw_ptr + pid * width + cols, dw_acc, mask=mask)


class _FusedMuseSparkInputScaledRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        shape = x.shape
        x2d = _as_rows(x)
        n_rows, width = x2d.shape
        block = triton.next_power_of_2(width)
        out = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if n_rows > 0:
            nw = 4 if block <= 1024 else (8 if block <= 4096 else 16)
            _input_scaled_rms_fwd_kernel[(n_rows,)](
                x2d, weight, out, rstd, n_rows, width, x2d.stride(0), eps, BLOCK=block, num_warps=nw
            )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.shape = shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        n_rows, width = x2d.shape
        block = triton.next_power_of_2(width)
        need_dw = ctx.needs_input_grad[1]
        dx = torch.empty((n_rows, width), device=x2d.device, dtype=x2d.dtype)
        dw = None
        if n_rows > 0:
            nw = 4 if block <= 1024 else (8 if block <= 4096 else 16)
            if need_dw:
                num_chunks = min(n_rows, 128)
                rows_per_chunk = triton.cdiv(n_rows, num_chunks)
                num_chunks = triton.cdiv(n_rows, rows_per_chunk)
                pdw = torch.empty((num_chunks, width), device=x2d.device, dtype=torch.float32)
            else:
                num_chunks = n_rows
                rows_per_chunk = 1
                pdw = weight
            _input_scaled_rms_bwd_kernel[(num_chunks,)](
                x2d,
                weight,
                rstd,
                grad_out.contiguous().view(n_rows, width),
                dx,
                pdw,
                n_rows,
                width,
                x2d.stride(0),
                rows_per_chunk,
                NEED_DW=need_dw,
                BLOCK=block,
                num_warps=nw,
            )
            if need_dw:
                dw = pdw.sum(dim=0).to(weight.dtype)
        elif need_dw:
            dw = torch.zeros_like(weight)
        return dx.view(ctx.shape), dw, None


def fused_muse_spark_input_scaled_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if (
        _MUSE_KERNELS_ENABLED
        and x.is_cuda
        and weight.is_cuda
        and x.shape[-1] <= 8192
        and getattr(weight, "_local_tensor", None) is None
    ):
        return _FusedMuseSparkInputScaledRMSNorm.apply(x, weight, float(eps))
    y = (x.float() * (1.0 + weight).float()).type_as(x).float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)).type_as(x)


@triton.jit(do_not_specialize=["n_rows"])
def _residual_gate_fwd_kernel(
    r_ptr, h_ptr, g_ptr, out_ptr, n_rows, width, sr, sh, inv_temp, eps, BLOCK_M: tl.constexpr, ROWS: tl.constexpr
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    w = tl.load(g_ptr + cols, mask=cmask, other=0.0).to(tl.float32) * inv_temp
    beta = tl.sigmoid(w)
    alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), eps))
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = cmask & (row < n_rows)
        rv = tl.load(r_ptr + row * sr + cols, mask=mask).to(tl.float32)
        hv = tl.load(h_ptr + row * sh + cols, mask=mask).to(tl.float32)
        tl.store(out_ptr + row * width + cols, alpha * rv + beta * hv, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_chunk"])
def _residual_gate_bwd_kernel(
    r_ptr,
    h_ptr,
    g_ptr,
    do_ptr,
    dr_ptr,
    dh_ptr,
    pdg_ptr,
    n_rows,
    width,
    sr,
    sh,
    rows_per_chunk,
    inv_temp,
    eps,
    NEED_DG: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    chunk_id = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    row_start = chunk_id * rows_per_chunk
    row_end = tl.minimum(row_start + rows_per_chunk, n_rows)

    w = tl.load(g_ptr + cols, mask=cmask, other=0.0).to(tl.float32) * inv_temp
    beta = tl.sigmoid(w)
    sig_neg = tl.sigmoid(-w)
    inner = sig_neg * (1.0 + beta)
    alpha = tl.sqrt(tl.maximum(inner, eps))
    d_beta_dw = beta * sig_neg
    d_alpha_dw = tl.where(inner > eps, -(sig_neg * beta * beta) / alpha, 0.0)
    dg_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for row in range(row_start, row_end):
        do = tl.load(do_ptr + row * width + cols, mask=cmask, other=0.0).to(tl.float32)
        tl.store(dr_ptr + row * width + cols, alpha * do, mask=cmask)
        tl.store(dh_ptr + row * width + cols, beta * do, mask=cmask)
        if NEED_DG:
            rv = tl.load(r_ptr + row * sr + cols, mask=cmask, other=0.0).to(tl.float32)
            hv = tl.load(h_ptr + row * sh + cols, mask=cmask, other=0.0).to(tl.float32)
            dg_acc += do * (d_alpha_dw * rv + d_beta_dw * hv)

    if NEED_DG:
        tl.store(pdg_ptr + chunk_id * width + cols, dg_acc * inv_temp, mask=cmask)


class _FusedMuseSparkResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, residual: torch.Tensor, hidden_states: torch.Tensor, gate: torch.Tensor, temperature: float, eps: float
    ) -> torch.Tensor:
        shape = residual.shape
        r2d, h2d = _as_rows(residual), _as_rows(hidden_states)
        n_rows, width = r2d.shape
        out = torch.empty((n_rows, width), device=residual.device, dtype=residual.dtype)
        inv_temp = 1.0 / float(temperature)
        if n_rows > 0:
            grid, tile = _tile_2d(n_rows, width)
            _residual_gate_fwd_kernel[grid](
                r2d, h2d, gate, out, n_rows, width, r2d.stride(0), h2d.stride(0), inv_temp, float(eps), **tile
            )
        ctx.save_for_backward(r2d, h2d, gate)
        ctx.shape = shape
        ctx.inv_temp = inv_temp
        ctx.eps = float(eps)
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        r2d, h2d, gate = ctx.saved_tensors
        n_rows, width = r2d.shape
        need_dg = ctx.needs_input_grad[2]
        dr = torch.empty((n_rows, width), device=r2d.device, dtype=r2d.dtype)
        dh = torch.empty((n_rows, width), device=h2d.device, dtype=h2d.dtype)
        dg = None
        if n_rows > 0:
            block_m = 512 if width > 512 else triton.next_power_of_2(width)
            if need_dg:
                num_chunks = min(n_rows, 64)
                rows_per_chunk = triton.cdiv(n_rows, num_chunks)
                num_chunks = triton.cdiv(n_rows, rows_per_chunk)
                pdg = torch.empty((num_chunks, width), device=r2d.device, dtype=torch.float32)
            else:
                rows_per_chunk = 8
                num_chunks = triton.cdiv(n_rows, rows_per_chunk)
                pdg = gate
            grid = (num_chunks, triton.cdiv(width, block_m))
            _residual_gate_bwd_kernel[grid](
                r2d,
                h2d,
                gate,
                grad_out.contiguous().view(n_rows, width),
                dr,
                dh,
                pdg,
                n_rows,
                width,
                r2d.stride(0),
                h2d.stride(0),
                rows_per_chunk,
                ctx.inv_temp,
                ctx.eps,
                NEED_DG=need_dg,
                BLOCK_M=block_m,
            )
            if need_dg:
                dg = pdg.sum(dim=0).to(gate.dtype)
        elif need_dg:
            dg = torch.zeros_like(gate)
        return dr.view(ctx.shape), dh.view(ctx.shape), dg, None, None


def fused_muse_spark_residual_gate(
    residual: torch.Tensor, hidden_states: torch.Tensor, gate: torch.Tensor, temperature: float, eps: float
) -> torch.Tensor:
    if (
        _MUSE_KERNELS_ENABLED
        and residual.is_cuda
        and hidden_states.is_cuda
        and gate.is_cuda
        and residual.shape == hidden_states.shape
        and getattr(gate, "_local_tensor", None) is None
    ):
        return _FusedMuseSparkResidualGate.apply(residual, hidden_states, gate, float(temperature), float(eps))
    w = gate.float() / temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=eps))
    return (alpha * residual + beta * hidden_states).to(residual.dtype)
