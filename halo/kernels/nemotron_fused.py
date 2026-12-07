"""Fused Triton kernels for Nemotron-H: IEEE-754 RMSNorm, gated group RMSNorm, and ReLU2."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from halo.env import nemotron_gated_norm_triton_enabled, nemotron_relu2_triton_enabled, nemotron_wave9_enabled

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def gated_norm_triton_enabled() -> bool:
    return nemotron_gated_norm_triton_enabled()


def relu2_triton_enabled() -> bool:
    return nemotron_relu2_triton_enabled()


def wave9_kernels_enabled() -> bool:
    return nemotron_wave9_enabled()


@functools.lru_cache(maxsize=16)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.lru_cache(maxsize=1)
def _get_triton_kernels():
    if triton is None or tl is None:
        raise RuntimeError("Triton is required for Nemotron CUDA kernels")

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

    @triton.jit(do_not_specialize=["stride_x_row", "stride_g_row", "stride_o_row", "stride_r_row"])
    def _gated_group_rmsnorm_fwd_kernel(
        x_ptr, gate_ptr, w_ptr, out_ptr, rstd_ptr, group_size, eps,
        stride_x_row, stride_g_row, stride_o_row, stride_r_row,
        HAS_GATE: tl.constexpr, ROUND_YHAT_BF16: tl.constexpr, ROUND_YHAT_FP16: tl.constexpr,
        OUT_BF16: tl.constexpr, BLOCK_G: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        cols = tl.arange(0, BLOCK_G).to(tl.int64)
        mask = cols < group_size
        g_off = pid_g * group_size + cols

        x = tl.load(x_ptr + pid_r * stride_x_row + g_off, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            g = tl.load(gate_ptr + pid_r * stride_g_row + g_off, mask=mask, other=0.0).to(tl.float32)
            u = x * (g * tl.sigmoid(g))
        else:
            u = x

        var = tl.sum(u * u, axis=0) / group_size
        # IEEE-754 correctly rounded rsqrt avoids PTX rsqrt.approx.ftz drift against PyTorch fp32.
        rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
        tl.store(rstd_ptr + pid_r * stride_r_row + pid_g, rstd)

        y_hat = u * rstd
        if ROUND_YHAT_BF16:
            y_hat = _to_bf16_rn(y_hat).to(tl.float32)
        elif ROUND_YHAT_FP16:
            y_hat = y_hat.to(tl.float16).to(tl.float32)
        w = tl.load(w_ptr + g_off, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + pid_r * stride_o_row + g_off, _cast_out(y_hat * w, out_ptr, OUT_BF16), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "rows_per_chunk"])
    def _gated_group_rmsnorm_bwd_kernel(
        dy_ptr, x_ptr, gate_ptr, w_ptr, rstd_ptr, dx_ptr, dgate_ptr, dw_partial_ptr,
        n_rows, group_size, rows_per_chunk,
        stride_dy_row, stride_x_row, stride_g_row, stride_r_row, stride_dx_row, stride_dg_row, stride_dwp_chunk,
        HAS_GATE: tl.constexpr, NEED_DX: tl.constexpr, NEED_DGATE: tl.constexpr, NEED_DW: tl.constexpr,
        ROUND_YHAT_BF16: tl.constexpr, ROUND_YHAT_FP16: tl.constexpr,
        DX_BF16: tl.constexpr, DG_BF16: tl.constexpr, BLOCK_G: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        cols = tl.arange(0, BLOCK_G).to(tl.int64)
        mask = cols < group_size
        g_off = pid_g * group_size + cols

        w = tl.load(w_ptr + g_off, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_G,), dtype=tl.float32)

        r_start = pid_c * rows_per_chunk
        r_end = tl.minimum(r_start + rows_per_chunk, n_rows)

        for r in range(r_start, r_end):
            dy = tl.load(dy_ptr + r * stride_dy_row + g_off, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + r * stride_x_row + g_off, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + r * stride_r_row + pid_g)

            if HAS_GATE:
                g = tl.load(gate_ptr + r * stride_g_row + g_off, mask=mask, other=0.0).to(tl.float32)
                sig = tl.sigmoid(g)
                sg = g * sig
                u = x * sg
            else:
                u = x

            y_hat = u * rstd
            if NEED_DW:
                y_hat_dw = y_hat
                if ROUND_YHAT_BF16:
                    y_hat_dw = _to_bf16_rn(y_hat).to(tl.float32)
                elif ROUND_YHAT_FP16:
                    y_hat_dw = y_hat.to(tl.float16).to(tl.float32)
                dw_acc += dy * y_hat_dw

            if NEED_DX or (HAS_GATE and NEED_DGATE):
                w_dy = dy * w
                c = tl.sum(w_dy * y_hat, axis=0) / group_size
                du = (w_dy - y_hat * c) * rstd
                if HAS_GATE:
                    if NEED_DX:
                        tl.store(dx_ptr + r * stride_dx_row + g_off, _cast_out(du * sg, dx_ptr, DX_BF16), mask=mask)
                    if NEED_DGATE:
                        dsig = sig * (1.0 + g * (1.0 - sig))
                        tl.store(
                            dgate_ptr + r * stride_dg_row + g_off,
                            _cast_out(du * x * dsig, dgate_ptr, DG_BF16),
                            mask=mask,
                        )
                elif NEED_DX:
                    tl.store(dx_ptr + r * stride_dx_row + g_off, _cast_out(du, dx_ptr, DX_BF16), mask=mask)

        if NEED_DW:
            tl.store(dw_partial_ptr + pid_c * stride_dwp_chunk + g_off, dw_acc, mask=mask)

    @triton.jit(do_not_specialize=["n_elements"])
    def _relu2_fwd_kernel(x_ptr, y_ptr, n_elements, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        tl.store(y_ptr + offs, _cast_out(r * r, y_ptr, OUT_BF16), mask=mask)

    @triton.jit(do_not_specialize=["n_elements"])
    def _relu2_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n_elements, OUT_BF16: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
        tl.store(dx_ptr + offs, _cast_out(dx, dx_ptr, OUT_BF16), mask=mask)

    return (
        triton,
        _gated_group_rmsnorm_fwd_kernel,
        _gated_group_rmsnorm_bwd_kernel,
        _relu2_fwd_kernel,
        _relu2_bwd_kernel,
    )


def _view_2d_last_contig(t: torch.Tensor) -> torch.Tensor:
    last_dim = t.shape[-1]
    if t.ndim == 2 and t.stride(-1) == 1:
        return t
    if t.stride(-1) == 1:
        expected = t.stride(-2)
        can_flatten = True
        for d in range(t.ndim - 2, 0, -1):
            expected *= t.shape[d]
            if t.shape[d - 1] > 1 and t.stride(d - 1) != expected:
                can_flatten = False
                break
        if can_flatten:
            return t.as_strided((t.numel() // last_dim, last_dim), (t.stride(-2), 1))
    return t.contiguous().view(-1, last_dim)


class _FusedGatedGroupRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor | None, weight: torch.Tensor, group_size: int, eps: float):
        triton, fwd_kernel, _, _, _ = _get_triton_kernels()
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        n_groups = last_dim // group_size
        x2d = _view_2d_last_contig(x)
        n_rows = x2d.shape[0]
        has_gate = gate is not None
        g2d = _view_2d_last_contig(gate) if has_gate else x2d
        w_c = weight.contiguous()
        out_dtype = torch.promote_types(weight.dtype, x.dtype)
        out = torch.empty((n_rows, last_dim), device=x.device, dtype=out_dtype)
        rstd = torch.empty((n_rows, n_groups), device=x.device, dtype=torch.float32)

        block_g = max(16, triton.next_power_of_2(group_size))
        num_warps = 4 if block_g <= 1024 else (8 if block_g <= 4096 else 16)
        fwd_kernel[(n_rows, n_groups)](
            x2d, g2d, w_c, out, rstd, group_size, float(eps),
            x2d.stride(0), g2d.stride(0), out.stride(0), rstd.stride(0),
            HAS_GATE=has_gate, ROUND_YHAT_BF16=(x.dtype == torch.bfloat16),
            ROUND_YHAT_FP16=(x.dtype == torch.float16), OUT_BF16=(out_dtype == torch.bfloat16),
            BLOCK_G=block_g, num_warps=num_warps,
        )
        ctx.save_for_backward(x2d, g2d if has_gate else x2d.new_empty(0), w_c, rstd)
        ctx.meta = (has_gate, orig_shape, group_size, x.dtype, gate.dtype if has_gate else x.dtype, weight.dtype)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, g2d_saved, w_c, rstd = ctx.saved_tensors
        has_gate, orig_shape, group_size, x_dtype, g_dtype, w_dtype = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_dg = has_gate and ctx.needs_input_grad[1]
        need_dw = ctx.needs_input_grad[2]
        if not (need_dx or need_dg or need_dw):
            return None, None, None, None, None

        triton, _, bwd_kernel, _, _ = _get_triton_kernels()
        n_rows, last_dim = x2d.shape
        n_groups = last_dim // group_size
        dy2d = _view_2d_last_contig(dy)
        dx = torch.empty((n_rows, last_dim), device=x2d.device, dtype=x_dtype) if need_dx else x2d.new_empty((1, 1))
        dg = torch.empty((n_rows, last_dim), device=x2d.device, dtype=g_dtype) if need_dg else x2d.new_empty((1, 1))

        block_g = max(16, triton.next_power_of_2(group_size))
        num_warps = 4 if block_g <= 1024 else (8 if block_g <= 4096 else 16)
        if need_dw:
            dev_idx = x2d.device.index if x2d.device.index is not None else 0
            target_ctas = max(_sm_count(dev_idx) * 4, 128)
            n_chunks = min(n_rows, max(1, (target_ctas + n_groups - 1) // n_groups))
            rows_per_chunk = (n_rows + n_chunks - 1) // n_chunks
            n_chunks = (n_rows + rows_per_chunk - 1) // rows_per_chunk
            dw_partial = torch.empty((n_chunks, last_dim), device=x2d.device, dtype=torch.float32)
        else:
            rows_per_chunk, n_chunks = 1, n_rows
            dw_partial = x2d.new_empty((1, 1), dtype=torch.float32)

        bwd_kernel[(n_chunks, n_groups)](
            dy2d, x2d, g2d_saved if has_gate else x2d, w_c, rstd, dx, dg, dw_partial,
            n_rows, group_size, rows_per_chunk,
            dy2d.stride(0), x2d.stride(0), g2d_saved.stride(0) if has_gate else 0, rstd.stride(0),
            dx.stride(0) if need_dx else 0, dg.stride(0) if need_dg else 0, dw_partial.stride(0) if need_dw else 0,
            HAS_GATE=has_gate, NEED_DX=need_dx, NEED_DGATE=need_dg, NEED_DW=need_dw,
            ROUND_YHAT_BF16=(x_dtype == torch.bfloat16), ROUND_YHAT_FP16=(x_dtype == torch.float16),
            DX_BF16=(x_dtype == torch.bfloat16), DG_BF16=(g_dtype == torch.bfloat16),
            BLOCK_G=block_g, num_warps=num_warps,
        )
        dw = dw_partial.sum(dim=0).to(w_dtype) if need_dw else None
        return (dx.view(orig_shape) if need_dx else None, dg.view(orig_shape) if need_dg else None, dw, None, None)


def fused_gated_group_rmsnorm(
    hidden_states: torch.Tensor, gate: torch.Tensor | None, weight: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    if (
        not hidden_states.is_cuda
        or hidden_states.numel() == 0
        or hidden_states.dtype not in _SUPPORTED_DTYPES
        or weight.dtype not in _SUPPORTED_DTYPES
        or group_size < 1
        or group_size > 8192
        or hidden_states.shape[-1] % group_size != 0
        or (gate is not None and (not gate.is_cuda or gate.dtype not in _SUPPORTED_DTYPES))
    ):
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        if gate is not None:
            x = x * F.silu(gate.to(torch.float32))
        orig_shape = x.shape
        grouped = x.view(*orig_shape[:-1], -1, group_size)
        var = grouped.pow(2).mean(-1, keepdim=True)
        y_hat = (grouped * torch.rsqrt(var + eps)).view(orig_shape).to(input_dtype)
        return weight * y_hat
    return _FusedGatedGroupRMSNorm.apply(hidden_states, gate, weight, group_size, eps)


class _FusedRelu2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        xc = x.contiguous()
        n = xc.numel()
        y = torch.empty_like(xc)
        if n > 0:
            _, _, _, fwd_kernel, _ = _get_triton_kernels()
            block = 1024
            fwd_kernel[((n + block - 1) // block,)](
                xc, y, n, OUT_BF16=(xc.dtype == torch.bfloat16), BLOCK=block, num_warps=4
            )
        ctx.save_for_backward(xc)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (xc,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        dyc = dy.contiguous()
        n = xc.numel()
        dx = torch.empty_like(xc)
        if n > 0:
            _, _, _, _, bwd_kernel = _get_triton_kernels()
            block = 1024
            bwd_kernel[((n + block - 1) // block,)](
                xc, dyc, dx, n, OUT_BF16=(xc.dtype == torch.bfloat16), BLOCK=block, num_warps=4
            )
        return dx


def fused_relu2(x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda or x.numel() == 0 or x.dtype not in _SUPPORTED_DTYPES:
        return torch.pow(F.relu(x), 2)
    return _FusedRelu2.apply(x)
