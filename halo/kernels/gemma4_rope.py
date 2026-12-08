from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fast_launch import _fast_launch


@triton.jit
def _to_bf16_rn(x):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,f", [x], dtype=tl.bfloat16, is_pure=True, pack=1
    )


@triton.jit(do_not_specialize=["sx_b", "sx_s", "sx_h", "sc_b", "sc_s", "ss_b", "ss_s", "so_b", "so_s", "so_h", "S", "H"])
def _gemma4_rope_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr,
    sx_b, sx_s, sx_h, sx_d,
    sc_b, sc_s, ss_b, ss_s,
    so_b, so_s, so_h, so_d,
    S, H, HALF,
    MATCH_BF16: tl.constexpr, OUT_BF16: tl.constexpr, IS_BWD: tl.constexpr, BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0)
    b = bs // S
    s = bs % S
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF

    c_base = cos_ptr + b * sc_b + s * sc_s
    sn_base = sin_ptr + b * ss_b + s * ss_s
    c1f = tl.load(c_base + offs, mask=mask, other=0.0).to(tl.float32)
    c2f = tl.load(c_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)
    s1f = tl.load(sn_base + offs, mask=mask, other=0.0).to(tl.float32)
    s2f = tl.load(sn_base + offs + HALF, mask=mask, other=0.0).to(tl.float32)

    x_tok = x_ptr + b * sx_b + s * sx_s
    o_tok = out_ptr + b * so_b + s * so_s

    for h in range(H):
        x_base = x_tok + h * sx_h
        o_base = o_tok + h * so_h
        x1f = tl.load(x_base + offs * sx_d, mask=mask, other=0.0).to(tl.float32)
        x2f = tl.load(x_base + (offs + HALF) * sx_d, mask=mask, other=0.0).to(tl.float32)

        if MATCH_BF16:
            if IS_BWD:
                p1 = _to_bf16_rn(x1f * c1f).to(tl.float32)
                p2 = _to_bf16_rn(x2f * s2f).to(tl.float32)
                q1 = _to_bf16_rn(x2f * c2f).to(tl.float32)
                q2 = _to_bf16_rn(-x1f * s1f).to(tl.float32)
            else:
                p1 = _to_bf16_rn(x1f * c1f).to(tl.float32)
                p2 = _to_bf16_rn(-x2f * s1f).to(tl.float32)
                q1 = _to_bf16_rn(x2f * c2f).to(tl.float32)
                q2 = _to_bf16_rn(x1f * s2f).to(tl.float32)
            y1 = _to_bf16_rn(p1 + p2)
            y2 = _to_bf16_rn(q1 + q2)
        else:
            if IS_BWD:
                y1f = x1f * c1f + x2f * s2f
                y2f = x2f * c2f - x1f * s1f
            else:
                y1f = x1f * c1f - x2f * s1f
                y2f = x2f * c2f + x1f * s2f
            if OUT_BF16:
                y1 = _to_bf16_rn(y1f)
                y2 = _to_bf16_rn(y2f)
            else:
                y1 = y1f.to(out_ptr.dtype.element_ty)
                y2 = y2f.to(out_ptr.dtype.element_ty)

        tl.store(o_base + offs * so_d, y1, mask=mask)
        tl.store(o_base + (offs + HALF) * so_d, y2, mask=mask)


def _launch_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int, *, is_bwd: bool
) -> torch.Tensor:
    if unsqueeze_dim == 2:
        B, S, H, D = x.shape
        sx_b, sx_s, sx_h, sx_d = x.stride()
    else:
        B, H, S, D = x.shape
        sx_b, sx_h, sx_s, sx_d = x.stride()
    half = D // 2
    out_dtype = x.dtype if (x.dtype == cos.dtype == sin.dtype) else torch.promote_types(x.dtype, torch.promote_types(cos.dtype, sin.dtype))
    if unsqueeze_dim == 2:
        out = torch.empty((B, H, S, D), device=x.device, dtype=out_dtype).transpose(1, 2)
        so_b, so_s, so_h, so_d = out.stride()
    else:
        out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
        so_b, so_h, so_s, so_d = out.stride()
    c = cos if cos.is_contiguous() else cos.contiguous()
    sn = sin if sin.is_contiguous() else sin.contiguous()
    sc_b = c.stride(0) if c.shape[0] > 1 else 0
    ss_b = sn.stride(0) if sn.shape[0] > 1 else 0
    block_half = triton.next_power_of_2(half)
    match_bf16 = x.dtype == torch.bfloat16 and c.dtype == torch.bfloat16 and sn.dtype == torch.bfloat16
    nw = 4 if block_half <= 256 else 8
    al = ((x.data_ptr() | c.data_ptr() | sn.data_ptr() | out.data_ptr() | half) & 15) == 0 and sx_d == 1 and so_d == 1 and half > 1
    ck = (70, x.device.index, x.dtype, c.dtype, sn.dtype, out_dtype, match_bf16, is_bwd, block_half, nw) if al else None
    _fast_launch(_gemma4_rope_kernel, (B * S,), (x, c, sn, out, sx_b, sx_s, sx_h, sx_d, sc_b, c.stride(1), ss_b, sn.stride(1), so_b, so_s, so_h, so_d, S, H, half), key=ck, MATCH_BF16=match_bf16, OUT_BF16=out_dtype == torch.bfloat16, IS_BWD=is_bwd, BLOCK_HALF=block_half, num_warps=nw)
    return out


class _FusedGemma4RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
        ctx.save_for_backward(cos, sin)
        ctx.unsqueeze_dim = unsqueeze_dim
        ctx.x_dtype = x.dtype
        return _launch_rope(x, cos, sin, unsqueeze_dim, is_bwd=False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dx = _launch_rope(grad_out, cos, sin, ctx.unsqueeze_dim, is_bwd=True)
        if dx.dtype != ctx.x_dtype:
            dx = dx.to(ctx.x_dtype)
        return dx, None, None, None


def fused_gemma4_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    if (
        x.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and x.ndim == 4
        and cos.ndim == 3
        and sin.ndim == 3
        and unsqueeze_dim in (1, 2)
        and x.shape[-1] % 2 == 0
        and 2 <= x.shape[-1] <= 1024
        and not cos.requires_grad
        and not sin.requires_grad
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return _FusedGemma4RoPE.apply(x, cos, sin, unsqueeze_dim)
    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * c) + (rot * s)
