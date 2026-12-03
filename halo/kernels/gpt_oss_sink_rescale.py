"""Fused deterministic Triton forward and backward for GptOss trainable attention-sink rescaling."""

from __future__ import annotations

import functools
import importlib

import torch

from halo.env import gpt_oss_fused_sink_rescale_enabled

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def fused_sink_rescale_enabled() -> bool:
    return gpt_oss_fused_sink_rescale_enabled()


@functools.lru_cache(maxsize=16)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.lru_cache(maxsize=1)
def _get_triton_kernels():
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    @triton.jit
    def _sink_rescale_fwd_kernel(
        out_ptr,
        lse_ptr,
        sink_ptr,
        out_new_ptr,
        lse_new_ptr,
        seq_len,
        head_dim_size,
        stride_ob,
        stride_os,
        stride_oh,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_onb,
        stride_ons,
        stride_onh,
        stride_lnb,
        stride_lnh,
        stride_lns,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        b = pid_t // seq_len
        s = pid_t - b * seq_len

        lse_off = b * stride_lb + pid_h * stride_lh + s * stride_ls
        lse_v = tl.load(lse_ptr + lse_off).to(tl.float32)
        sink_v = tl.load(sink_ptr + pid_h).to(tl.float32)

        gate = tl.sigmoid(lse_v - sink_v)
        m = tl.maximum(lse_v, sink_v)
        diff = tl.abs(lse_v - sink_v)
        lse_out = tl.where(m == float("-inf"), m, m + tl.log(1.0 + tl.exp(-diff)))
        tl.store(lse_new_ptr + b * stride_lnb + pid_h * stride_lnh + s * stride_lns, lse_out)

        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = cols < head_dim_size
        o_off = b * stride_ob + s * stride_os + pid_h * stride_oh + cols
        o = tl.load(out_ptr + o_off, mask=mask, other=0.0).to(tl.float32)
        on_off = b * stride_onb + s * stride_ons + pid_h * stride_onh + cols
        tl.store(out_new_ptr + on_off, o * gate, mask=mask)

    @triton.jit
    def _sink_rescale_bwd_kernel(
        dout_ptr,
        dlse_ptr,
        out_ptr,
        lse_ptr,
        sink_ptr,
        din_out_ptr,
        din_lse_ptr,
        dsink_partial_ptr,
        n_tokens,
        seq_len,
        head_dim_size,
        tokens_per_chunk,
        stride_dob,
        stride_dos,
        stride_doh,
        stride_dlb,
        stride_dlh,
        stride_dls,
        stride_ob,
        stride_os,
        stride_oh,
        stride_lb,
        stride_lh,
        stride_ls,
        stride_diob,
        stride_dios,
        stride_dioh,
        stride_dilb,
        stride_dilh,
        stride_dils,
        stride_dsp_chunk,
        HAS_DLSE: tl.constexpr,
        NEED_DOUT: tl.constexpr,
        NEED_DLSE: tl.constexpr,
        NEED_DSINK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_c = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = cols < head_dim_size

        sink_v = tl.load(sink_ptr + pid_h).to(tl.float32)
        dsink_acc = tl.zeros((), dtype=tl.float32)

        t_start = pid_c * tokens_per_chunk
        t_end = tl.minimum(t_start + tokens_per_chunk, n_tokens)

        for t in range(t_start, t_end):
            b = t // seq_len
            s = t - b * seq_len

            lse_v = tl.load(lse_ptr + b * stride_lb + pid_h * stride_lh + s * stride_ls).to(tl.float32)
            gate = tl.sigmoid(lse_v - sink_v)

            do = tl.load(dout_ptr + b * stride_dob + s * stride_dos + pid_h * stride_doh + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            if NEED_DOUT:
                tl.store(
                    din_out_ptr + b * stride_diob + s * stride_dios + pid_h * stride_dioh + cols,
                    do * gate,
                    mask=mask,
                )

            if NEED_DLSE or NEED_DSINK:
                o = tl.load(out_ptr + b * stride_ob + s * stride_os + pid_h * stride_oh + cols, mask=mask, other=0.0).to(
                    tl.float32
                )
                dot = tl.sum(do * o, axis=0)
                dgate_dlse = dot * gate * (1.0 - gate)
                if HAS_DLSE:
                    dlse_v = tl.load(dlse_ptr + b * stride_dlb + pid_h * stride_dlh + s * stride_dls).to(tl.float32)
                else:
                    dlse_v = 0.0
                if NEED_DLSE:
                    tl.store(
                        din_lse_ptr + b * stride_dilb + pid_h * stride_dilh + s * stride_dils,
                        dlse_v * gate + dgate_dlse,
                    )
                if NEED_DSINK:
                    dsink_acc += dlse_v * (1.0 - gate) - dgate_dlse

        if NEED_DSINK:
            tl.store(dsink_partial_ptr + pid_c * stride_dsp_chunk + pid_h, dsink_acc)

    return triton, _sink_rescale_fwd_kernel, _sink_rescale_bwd_kernel


def _as_4d_out(t: torch.Tensor, head_dim: int) -> torch.Tensor:
    t_c = t if t.stride(-1) == 1 else t.contiguous()
    if head_dim == 0:
        return t_c.unsqueeze(0)
    return t_c


def _as_3d_lse(t: torch.Tensor, head_dim: int) -> torch.Tensor:
    if head_dim == 0:
        return t.unsqueeze(0)
    return t


class _FusedSinkRescale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor, head_dim: int):
        triton, fwd_kernel, _ = _get_triton_kernels()
        out4 = _as_4d_out(out, head_dim)
        lse3 = _as_3d_lse(lse, head_dim)
        sink1 = sink.contiguous().view(-1)

        batch, seq_len, n_heads, d_head = out4.shape
        n_tokens = batch * seq_len
        out_new = torch.empty_like(out4)
        lse_new = torch.empty_like(lse3)

        block_d = max(16, triton.next_power_of_2(d_head))
        num_warps = 2 if block_d <= 64 else (4 if block_d <= 256 else 8)
        fwd_kernel[(n_tokens, n_heads)](
            out4,
            lse3,
            sink1,
            out_new,
            lse_new,
            seq_len,
            d_head,
            out4.stride(0),
            out4.stride(1),
            out4.stride(2),
            lse3.stride(0),
            lse3.stride(1),
            lse3.stride(2),
            out_new.stride(0),
            out_new.stride(1),
            out_new.stride(2),
            lse_new.stride(0),
            lse_new.stride(1),
            lse_new.stride(2),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(out4, lse3, sink1)
        ctx.head_dim = head_dim
        ctx.sink_shape = sink.shape
        ctx.sink_dtype = sink.dtype
        if head_dim == 0:
            return out_new.squeeze(0), lse_new.squeeze(0)
        return out_new, lse_new

    @staticmethod
    def backward(ctx, dout: torch.Tensor | None, dlse: torch.Tensor | None):
        out4, lse3, sink1 = ctx.saved_tensors
        head_dim = ctx.head_dim
        need_dout = ctx.needs_input_grad[0]
        need_dlse = ctx.needs_input_grad[1]
        need_dsink = ctx.needs_input_grad[2]
        if not (need_dout or need_dlse or need_dsink):
            return None, None, None, None

        triton, _, bwd_kernel = _get_triton_kernels()
        batch, seq_len, n_heads, d_head = out4.shape
        n_tokens = batch * seq_len

        dout4 = _as_4d_out(dout, head_dim) if dout is not None else torch.zeros_like(out4)
        has_dlse = dlse is not None
        dlse3 = _as_3d_lse(dlse, head_dim) if has_dlse else lse3

        din_out = torch.empty_like(out4) if need_dout else out4.new_empty((1, 1, 1, 1))
        din_lse = torch.empty_like(lse3) if need_dlse else lse3.new_empty((1, 1, 1))

        if need_dsink:
            dev_idx = out4.device.index if out4.device.index is not None else 0
            target_ctas = max(_sm_count(dev_idx) * 4, 128)
            n_chunks = min(n_tokens, max(1, (target_ctas + n_heads - 1) // n_heads))
            tokens_per_chunk = (n_tokens + n_chunks - 1) // n_chunks
            n_chunks = (n_tokens + tokens_per_chunk - 1) // tokens_per_chunk
            dsink_partial = torch.empty((n_chunks, n_heads), device=out4.device, dtype=torch.float32)
        else:
            tokens_per_chunk = 1
            n_chunks = n_tokens
            dsink_partial = out4.new_empty((1, 1), dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(d_head))
        num_warps = 2 if block_d <= 64 else (4 if block_d <= 256 else 8)
        bwd_kernel[(n_chunks, n_heads)](
            dout4,
            dlse3,
            out4,
            lse3,
            sink1,
            din_out,
            din_lse,
            dsink_partial,
            n_tokens,
            seq_len,
            d_head,
            tokens_per_chunk,
            dout4.stride(0),
            dout4.stride(1),
            dout4.stride(2),
            dlse3.stride(0),
            dlse3.stride(1),
            dlse3.stride(2),
            out4.stride(0),
            out4.stride(1),
            out4.stride(2),
            lse3.stride(0),
            lse3.stride(1),
            lse3.stride(2),
            din_out.stride(0) if need_dout else 0,
            din_out.stride(1) if need_dout else 0,
            din_out.stride(2) if need_dout else 0,
            din_lse.stride(0) if need_dlse else 0,
            din_lse.stride(1) if need_dlse else 0,
            din_lse.stride(2) if need_dlse else 0,
            dsink_partial.stride(0) if need_dsink else 0,
            HAS_DLSE=has_dlse,
            NEED_DOUT=need_dout,
            NEED_DLSE=need_dlse,
            NEED_DSINK=need_dsink,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )

        grad_out = (din_out.squeeze(0) if head_dim == 0 else din_out) if need_dout else None
        grad_lse = (din_lse.squeeze(0) if head_dim == 0 else din_lse) if need_dlse else None
        grad_sink = dsink_partial.sum(dim=0).to(ctx.sink_dtype).view(ctx.sink_shape) if need_dsink else None
        return grad_out, grad_lse, grad_sink, None


def fused_sink_rescale(
    out: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Triton equivalent of ``_rescale`` for dense (head_dim=1) and varlen (head_dim=0) layouts."""
    if (
        not fused_sink_rescale_enabled()
        or not out.is_cuda
        or not lse.is_cuda
        or not sink.is_cuda
        or out.numel() == 0
        or head_dim not in (0, 1)
        or out.ndim != (3 if head_dim == 0 else 4)
        or lse.ndim != (2 if head_dim == 0 else 3)
        or out.dtype not in _SUPPORTED_DTYPES
        or lse.dtype not in _SUPPORTED_DTYPES
        or sink.dtype not in _SUPPORTED_DTYPES
        or out.shape[-1] > 1024
    ):
        sink_r = sink.float().reshape([-1 if d == head_dim else 1 for d in range(lse.dim())])
        gate = torch.sigmoid(lse - sink_r)
        out_r = (out * gate.movedim(head_dim, -1).unsqueeze(-1)).to(out.dtype)
        return out_r, torch.logaddexp(lse, sink_r)
    return _FusedSinkRescale.apply(out, lse, sink, head_dim)
