"""Fused Triton kernels for Mistral 4 MoE softmax-top-k routing and MLA interleaved RoPE + Llama-4 query scale."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fast_launch import _fast_launch

_MAX_FUSED_EXPERTS = 256
_MAX_FUSED_TOPK = 8


@triton.jit(do_not_specialize=["num_tokens"])
def _softmax_topk_fwd_kernel(
    logits_ptr, bias_ptr, idx_ptr, wt_ptr, num_tokens, stride_r, scale, eps,
    num_experts: tl.constexpr, TOP_K: tl.constexpr, BLOCK_E: tl.constexpr,
    HAS_BIAS: tl.constexpr, NORM_TOPK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        return
    cols = tl.arange(0, BLOCK_E)
    mask = cols < num_experts
    z = tl.load(logits_ptr + row * stride_r + cols, mask=mask, other=-float("inf")).to(tl.float32)
    exp_z = tl.where(mask, tl.exp(z - tl.max(z, axis=0)), 0.0)
    probs = exp_z / tl.sum(exp_z, axis=0)
    sel = probs + tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_BIAS else probs
    sel = tl.where(mask, sel, -float("inf"))

    w_sum = 0.0
    for k in tl.static_range(TOP_K):
        best_idx = tl.argmax(sel, axis=0)
        best_prob = tl.sum(tl.where(cols == best_idx, probs, 0.0), axis=0)
        sel = tl.where(cols == best_idx, -float("inf"), sel)
        tl.store(idx_ptr + row * TOP_K + k, best_idx.to(tl.int64))
        tl.store(wt_ptr + row * TOP_K + k, best_prob)
        w_sum += best_prob

    eff_scale = (scale / (w_sum + eps)) if NORM_TOPK else scale
    for k in tl.static_range(TOP_K):
        tl.store(wt_ptr + row * TOP_K + k, tl.load(wt_ptr + row * TOP_K + k) * eff_scale)


@triton.jit(do_not_specialize=["num_tokens"])
def _softmax_topk_bwd_kernel(
    logits_ptr, idx_ptr, grad_wt_ptr, grad_logits_ptr, num_tokens, stride_r, stride_gr, scale, eps,
    num_experts: tl.constexpr, TOP_K: tl.constexpr, BLOCK_E: tl.constexpr, NORM_TOPK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        return
    cols = tl.arange(0, BLOCK_E)
    mask = cols < num_experts
    z = tl.load(logits_ptr + row * stride_r + cols, mask=mask, other=-float("inf")).to(tl.float32)
    exp_z = tl.where(mask, tl.exp(z - tl.max(z, axis=0)), 0.0)
    probs = exp_z / tl.sum(exp_z, axis=0)

    w_sum = 0.0
    dot_gp = 0.0
    for k in tl.static_range(TOP_K):
        idx_k = tl.load(idx_ptr + row * TOP_K + k).to(tl.int32)
        p_k = tl.sum(tl.where(cols == idx_k, probs, 0.0), axis=0)
        g_k = tl.load(grad_wt_ptr + row * TOP_K + k).to(tl.float32)
        w_sum += p_k
        dot_gp += g_k * p_k

    inv_denom = 1.0 / (w_sum + eps) if NORM_TOPK else 1.0
    dot_gw = (scale * dot_gp * inv_denom) if NORM_TOPK else 0.0
    u_vec = tl.zeros((BLOCK_E,), dtype=tl.float32)
    dot_pu = 0.0
    for k in tl.static_range(TOP_K):
        idx_k = tl.load(idx_ptr + row * TOP_K + k).to(tl.int32)
        p_k = tl.sum(tl.where(cols == idx_k, probs, 0.0), axis=0)
        g_k = tl.load(grad_wt_ptr + row * TOP_K + k).to(tl.float32)
        u_k = ((scale * g_k - dot_gw) * inv_denom) if NORM_TOPK else (scale * g_k)
        u_vec += tl.where(cols == idx_k, u_k, 0.0)
        dot_pu += p_k * u_k

    tl.store(grad_logits_ptr + row * stride_gr + cols, probs * (u_vec - dot_pu), mask=mask)


class _FusedSoftmaxTopkRouting(torch.autograd.Function):
    @staticmethod
    def forward(ctx, router_logits, selection_bias, top_k, norm_topk_prob, scale, eps):
        logits = router_logits if router_logits.stride(-1) == 1 else router_logits.contiguous()
        n_tok, n_exp = logits.shape
        idx = torch.empty((n_tok, top_k), device=logits.device, dtype=torch.int64)
        wt = torch.empty((n_tok, top_k), device=logits.device, dtype=torch.float32)
        if n_tok > 0:
            has_bias = selection_bias is not None
            b_buf = selection_bias.contiguous() if has_bias else logits
            be = max(16, triton.next_power_of_2(n_exp))
            sr = logits.stride(0)
            al = ((logits.data_ptr() | b_buf.data_ptr() | idx.data_ptr() | wt.data_ptr() | sr) & 15) == 0 and sr > 1
            ck = (66, logits.device.index, logits.dtype, b_buf.dtype, n_exp, top_k, be, has_bias, norm_topk_prob) if al else None
            _fast_launch(_softmax_topk_fwd_kernel, (n_tok,), (logits, b_buf, idx, wt, n_tok, sr, float(scale), float(eps)), key=ck, num_experts=n_exp, TOP_K=top_k, BLOCK_E=be, HAS_BIAS=has_bias, NORM_TOPK=norm_topk_prob)  # fmt: skip
        ctx.save_for_backward(logits, idx)
        ctx.meta = (top_k, norm_topk_prob, float(scale), float(eps))
        ctx.mark_non_differentiable(idx)
        return idx, wt

    @staticmethod
    def backward(ctx, _grad_idx, grad_wt):
        logits, idx = ctx.saved_tensors
        top_k, norm_topk, scale, eps = ctx.meta
        n_tok, n_exp = logits.shape
        grad_logits = torch.empty_like(logits)
        if n_tok > 0:
            be = max(16, triton.next_power_of_2(n_exp))
            gw_c = grad_wt if grad_wt.is_contiguous() else grad_wt.contiguous()
            sr, sgr = logits.stride(0), grad_logits.stride(0)
            al = ((logits.data_ptr() | idx.data_ptr() | gw_c.data_ptr() | grad_logits.data_ptr() | sr | sgr) & 15) == 0 and sr > 1 and sgr > 1
            ck = (67, logits.device.index, logits.dtype, gw_c.dtype, n_exp, top_k, be, norm_topk) if al else None
            _fast_launch(_softmax_topk_bwd_kernel, (n_tok,), (logits, idx, gw_c, grad_logits, n_tok, sr, sgr, scale, eps), key=ck, num_experts=n_exp, TOP_K=top_k, BLOCK_E=be, NORM_TOPK=norm_topk)  # fmt: skip
        return grad_logits, None, None, None, None, None


def can_fuse_softmax_topk(router_logits: torch.Tensor, top_k: int) -> bool:
    return (
        router_logits.is_cuda
        and router_logits.ndim == 2
        and 0 < top_k <= _MAX_FUSED_TOPK
        and top_k <= router_logits.shape[-1] <= _MAX_FUSED_EXPERTS
    )


def fused_softmax_topk_routing(
    router_logits: torch.Tensor, selection_bias: torch.Tensor | None, *, top_k: int,
    norm_topk_prob: bool, routed_scaling_factor: float, eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Single-launch fp32 softmax + optional selection bias + top-k + renorm with zero ``[T, E]`` HBM saves."""
    return _FusedSoftmaxTopkRouting.apply(
        router_logits, selection_bias, top_k, norm_topk_prob, routed_scaling_factor, eps
    )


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


@triton.jit(do_not_specialize=["seq_len", "q_sb", "q_sh", "q_ss", "cs_sb", "pos_sb"])
def _mla_rope_scale_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, pos_ptr, q_out_ptr, k_out_ptr,
    seq_len, num_heads, q_sb, q_sh, q_ss, cs_sb, pos_sb, beta, inv_orig_max_pe,
    D_NOPE: tl.constexpr, HALF_ROPE: tl.constexpr, BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr, OUT_BF16: tl.constexpr, IS_BWD: tl.constexpr,
):  # fmt: skip
    bs = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len
    d_rope = 2 * HALF_ROPE
    j = tl.arange(0, BLOCK_HALF)
    rmask = j < HALF_ROPE
    cs_off = b * cs_sb + s * d_rope
    cos_h = tl.load(cos_ptr + cs_off + j, mask=rmask, other=0.0).to(tl.float32)
    sin_h = tl.load(sin_ptr + cs_off + j, mask=rmask, other=0.0).to(tl.float32)

    if head < num_heads:
        scale = 1.0 + beta * tl.log(1.0 + tl.floor(tl.load(pos_ptr + b * pos_sb + s).to(tl.float32) * inv_orig_max_pe))
        d_total = D_NOPE + d_rope
        q_in = b * q_sb + head * q_sh + s * q_ss
        q_out = (b * num_heads + head) * seq_len * d_total + s * d_total
        ni = tl.arange(0, BLOCK_NOPE)
        nmask = ni < D_NOPE
        qn = tl.load(q_ptr + q_in + ni, mask=nmask, other=0.0).to(tl.float32) * scale
        tl.store(q_out_ptr + q_out + ni, _cast_out(qn, q_out_ptr, OUT_BF16), mask=nmask)
        if not IS_BWD:
            q1 = tl.load(q_ptr + q_in + D_NOPE + 2 * j, mask=rmask, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + q_in + D_NOPE + 2 * j + 1, mask=rmask, other=0.0).to(tl.float32)
            tl.store(q_out_ptr + q_out + D_NOPE + j, _cast_out((q1 * cos_h - q2 * sin_h) * scale, q_out_ptr, OUT_BF16), mask=rmask)
            tl.store(q_out_ptr + q_out + D_NOPE + HALF_ROPE + j, _cast_out((q2 * cos_h + q1 * sin_h) * scale, q_out_ptr, OUT_BF16), mask=rmask)
        else:
            ga = tl.load(q_ptr + q_in + D_NOPE + j, mask=rmask, other=0.0).to(tl.float32)
            gb = tl.load(q_ptr + q_in + D_NOPE + HALF_ROPE + j, mask=rmask, other=0.0).to(tl.float32)
            tl.store(q_out_ptr + q_out + D_NOPE + 2 * j, _cast_out((ga * cos_h + gb * sin_h) * scale, q_out_ptr, OUT_BF16), mask=rmask)
            tl.store(q_out_ptr + q_out + D_NOPE + 2 * j + 1, _cast_out((-ga * sin_h + gb * cos_h) * scale, q_out_ptr, OUT_BF16), mask=rmask)
    else:
        k_base = bs * d_rope
        if not IS_BWD:
            k1 = tl.load(k_ptr + k_base + 2 * j, mask=rmask, other=0.0).to(tl.float32)
            k2 = tl.load(k_ptr + k_base + 2 * j + 1, mask=rmask, other=0.0).to(tl.float32)
            tl.store(k_out_ptr + k_base + j, _cast_out(k1 * cos_h - k2 * sin_h, k_out_ptr, OUT_BF16), mask=rmask)
            tl.store(k_out_ptr + k_base + HALF_ROPE + j, _cast_out(k2 * cos_h + k1 * sin_h, k_out_ptr, OUT_BF16), mask=rmask)
        else:
            ga = tl.load(k_ptr + k_base + j, mask=rmask, other=0.0).to(tl.float32)
            gb = tl.load(k_ptr + k_base + HALF_ROPE + j, mask=rmask, other=0.0).to(tl.float32)
            tl.store(k_out_ptr + k_base + 2 * j, _cast_out(ga * cos_h + gb * sin_h, k_out_ptr, OUT_BF16), mask=rmask)
            tl.store(k_out_ptr + k_base + 2 * j + 1, _cast_out(-ga * sin_h + gb * cos_h, k_out_ptr, OUT_BF16), mask=rmask)


def _launch_mla(q_in, k_in, cos_in, sin_in, pos_in, d_nope, d_rope, beta, orig_max_pe, *, is_bwd: bool):
    bsz, num_heads, seq_len, d_total = q_in.shape
    q_in = q_in if q_in.stride(-1) == 1 else q_in.contiguous()
    k_in = k_in.contiguous()
    q_out = torch.empty((bsz, num_heads, seq_len, d_total), device=q_in.device, dtype=q_in.dtype)
    k_out = torch.empty((bsz, 1, seq_len, d_rope), device=k_in.device, dtype=k_in.dtype)
    half_rope = d_rope // 2
    cs_sb = 0 if cos_in.size(0) == 1 else cos_in.stride(0)
    pos_sb = 0 if pos_in.size(0) == 1 else pos_in.stride(0)
    if bsz * seq_len > 0:
        _fast_launch(_mla_rope_scale_kernel, (bsz * seq_len, num_heads + 1), (q_in, k_in, cos_in, sin_in, pos_in, q_out, k_out, seq_len, num_heads, q_in.stride(0), q_in.stride(1), q_in.stride(2), cs_sb, pos_sb, float(beta), 1.0 / float(orig_max_pe)), D_NOPE=d_nope, HALF_ROPE=half_rope, BLOCK_NOPE=max(16, triton.next_power_of_2(d_nope)), BLOCK_HALF=max(16, triton.next_power_of_2(half_rope)), OUT_BF16=q_in.dtype == torch.bfloat16, IS_BWD=is_bwd)  # fmt: skip
    return q_out, k_out


class _FusedMistral4MLARopeScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_states, k_rot, cos, sin, position_ids, d_nope, d_rope, beta, orig_max_pe):
        cos_in, sin_in, pos_in = cos.contiguous(), sin.contiguous(), position_ids.contiguous()
        ctx.save_for_backward(cos_in, sin_in, pos_in)
        ctx.dims = (d_nope, d_rope, float(beta), int(orig_max_pe))
        return _launch_mla(q_states, k_rot, cos_in, sin_in, pos_in, d_nope, d_rope, beta, orig_max_pe, is_bwd=False)

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        cos_in, sin_in, pos_in = ctx.saved_tensors
        d_nope, d_rope, beta, orig_max_pe = ctx.dims
        dq, dk = _launch_mla(grad_q, grad_k, cos_in, sin_in, pos_in, d_nope, d_rope, beta, orig_max_pe, is_bwd=True)
        return dq, dk, None, None, None, None, None, None, None


def fused_mistral4_mla_rope_scale(
    q_states: torch.Tensor, k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    position_ids: torch.Tensor, *, qk_nope_head_dim: int, qk_rope_head_dim: int, beta: float, orig_max_pe: int,
) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Fuse Mistral 4 MLA split, interleaved RoPE, concat, and Llama-4 position query scaling in one Triton launch."""
    return _FusedMistral4MLARopeScale.apply(
        q_states, k_rot, cos, sin, position_ids, qk_nope_head_dim, qk_rope_head_dim, beta, orig_max_pe
    )


@triton.jit(do_not_specialize=["seq_len", "kv_sb", "kv_ss", "kv_sh"])
def _mla_expand_kv_fwd_kernel(
    kv_ptr, kr_ptr, k_out_ptr, v_out_ptr, seq_len, num_heads, kv_sb, kv_ss, kv_sh,
    D_NOPE: tl.constexpr, D_V: tl.constexpr, D_ROPE: tl.constexpr,
    BN: tl.constexpr, BV: tl.constexpr, BR: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len
    d_k = D_NOPE + D_ROPE
    kv_base = b * kv_sb + s * kv_ss + h * kv_sh
    k_base = ((b * num_heads + h) * seq_len + s) * d_k
    v_base = ((b * num_heads + h) * seq_len + s) * D_V
    ni = tl.arange(0, BN)
    nmask = ni < D_NOPE
    tl.store(k_out_ptr + k_base + ni, tl.load(kv_ptr + kv_base + ni, mask=nmask), mask=nmask)
    ri = tl.arange(0, BR)
    rmask = ri < D_ROPE
    tl.store(k_out_ptr + k_base + D_NOPE + ri, tl.load(kr_ptr + bs * D_ROPE + ri, mask=rmask), mask=rmask)
    vi = tl.arange(0, BV)
    vmask = vi < D_V
    tl.store(v_out_ptr + v_base + vi, tl.load(kv_ptr + kv_base + D_NOPE + vi, mask=vmask), mask=vmask)


@triton.jit(do_not_specialize=["seq_len", "dk_sb", "dk_sh", "dk_ss", "dv_sb", "dv_sh", "dv_ss"])
def _mla_expand_kv_bwd_kernel(
    dk_ptr, dv_ptr, dkv_out_ptr, dkr_out_ptr, seq_len, num_heads,
    dk_sb, dk_sh, dk_ss, dv_sb, dv_sh, dv_ss,
    D_NOPE: tl.constexpr, D_V: tl.constexpr, D_ROPE: tl.constexpr,
    BN: tl.constexpr, BV: tl.constexpr, BR: tl.constexpr, OUT_BF16: tl.constexpr,
):
    bs = tl.program_id(0).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len
    d_kv = D_NOPE + D_V
    ni = tl.arange(0, BN)
    nmask = ni < D_NOPE
    vi = tl.arange(0, BV)
    vmask = vi < D_V
    ri = tl.arange(0, BR)
    rmask = ri < D_ROPE
    acc_r = tl.zeros((BR,), dtype=tl.float32)
    dkv_tok = bs * num_heads * d_kv
    for h in range(num_heads):
        dk_base = b * dk_sb + h * dk_sh + s * dk_ss
        dv_base = b * dv_sb + h * dv_sh + s * dv_ss
        dkv_base = dkv_tok + h * d_kv
        tl.store(dkv_out_ptr + dkv_base + ni, tl.load(dk_ptr + dk_base + ni, mask=nmask), mask=nmask)
        tl.store(dkv_out_ptr + dkv_base + D_NOPE + vi, tl.load(dv_ptr + dv_base + vi, mask=vmask), mask=vmask)
        acc_r += tl.load(dk_ptr + dk_base + D_NOPE + ri, mask=rmask, other=0.0).to(tl.float32)
    tl.store(dkr_out_ptr + bs * D_ROPE + ri, _cast_out(acc_r, dkr_out_ptr, OUT_BF16), mask=rmask)


class _FusedMistral4ExpandKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv_b_out: torch.Tensor, k_rot: torch.Tensor, d_nope: int, d_v: int, d_rope: int):
        kv = kv_b_out if kv_b_out.stride(-1) == 1 else kv_b_out.contiguous()
        kr = k_rot.contiguous()
        bsz, seq_len, num_heads, _ = kv.shape
        k_out = torch.empty((bsz, num_heads, seq_len, d_nope + d_rope), device=kv.device, dtype=kv.dtype)
        v_out = torch.empty((bsz, num_heads, seq_len, d_v), device=kv.device, dtype=kv.dtype)
        if bsz * seq_len > 0:
            _fast_launch(_mla_expand_kv_fwd_kernel, (bsz * seq_len, num_heads), (kv, kr, k_out, v_out, seq_len, num_heads, kv.stride(0), kv.stride(1), kv.stride(2)), D_NOPE=d_nope, D_V=d_v, D_ROPE=d_rope, BN=max(16, triton.next_power_of_2(d_nope)), BV=max(16, triton.next_power_of_2(d_v)), BR=max(16, triton.next_power_of_2(d_rope)), num_warps=2)
        ctx.meta = (bsz, seq_len, num_heads, d_nope, d_v, d_rope, kv.dtype, kr.dtype)
        return k_out, v_out

    @staticmethod
    def backward(ctx, grad_k: torch.Tensor, grad_v: torch.Tensor):
        bsz, seq_len, num_heads, d_nope, d_v, d_rope, kv_dtype, kr_dtype = ctx.meta
        gk = grad_k if grad_k.stride(-1) == 1 else grad_k.contiguous()
        gv = grad_v if grad_v.stride(-1) == 1 else grad_v.contiguous()
        dkv = torch.empty((bsz, seq_len, num_heads, d_nope + d_v), device=gk.device, dtype=kv_dtype)
        dkr = torch.empty((bsz, 1, seq_len, d_rope), device=gk.device, dtype=kr_dtype)
        if bsz * seq_len > 0:
            _fast_launch(_mla_expand_kv_bwd_kernel, (bsz * seq_len,), (gk, gv, dkv, dkr, seq_len, num_heads, gk.stride(0), gk.stride(1), gk.stride(2), gv.stride(0), gv.stride(1), gv.stride(2)), D_NOPE=d_nope, D_V=d_v, D_ROPE=d_rope, BN=max(16, triton.next_power_of_2(d_nope)), BV=max(16, triton.next_power_of_2(d_v)), BR=max(16, triton.next_power_of_2(d_rope)), OUT_BF16=kr_dtype == torch.bfloat16, num_warps=4)
        return dkv, dkr, None, None, None


def fused_mistral4_expand_kv(
    kv_b_out: torch.Tensor, k_rot: torch.Tensor, *, d_nope: int, d_v: int, d_rope: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedMistral4ExpandKV.apply(kv_b_out, k_rot, d_nope, d_v, d_rope)


@triton.jit(do_not_specialize=["seq_len", "q_sb", "q_sh", "q_ss", "kv_sb", "kv_ss", "kv_sh", "cs_sb", "pos_sb"])
def _mla_rope_expand_kv_fwd_kernel(
    q_ptr, kv_ptr, kr_ptr, cos_ptr, sin_ptr, pos_ptr, q_out_ptr, k_out_ptr, v_out_ptr,
    seq_len, num_heads, q_sb, q_sh, q_ss, kv_sb, kv_ss, kv_sh, cs_sb, pos_sb, beta, inv_orig_max_pe,
    D_NOPE: tl.constexpr, D_V: tl.constexpr, HALF_ROPE: tl.constexpr,
    BN: tl.constexpr, BV: tl.constexpr, BH: tl.constexpr, OUT_BF16: tl.constexpr,
):  # fmt: skip
    bs = tl.program_id(0).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len
    d_rope = 2 * HALF_ROPE
    d_total = D_NOPE + d_rope
    ni = tl.arange(0, BN)
    nmask = ni < D_NOPE
    vi = tl.arange(0, BV)
    vmask = vi < D_V
    j = tl.arange(0, BH)
    rmask = j < HALF_ROPE
    cs_off = b * cs_sb + s * d_rope
    cos_h = tl.load(cos_ptr + cs_off + j, mask=rmask, other=0.0).to(tl.float32)
    sin_h = tl.load(sin_ptr + cs_off + j, mask=rmask, other=0.0).to(tl.float32)
    scale = 1.0 + beta * tl.log(1.0 + tl.floor(tl.load(pos_ptr + b * pos_sb + s).to(tl.float32) * inv_orig_max_pe))
    k_base = bs * d_rope
    k1 = tl.load(kr_ptr + k_base + 2 * j, mask=rmask, other=0.0).to(tl.float32)
    k2 = tl.load(kr_ptr + k_base + 2 * j + 1, mask=rmask, other=0.0).to(tl.float32)
    kr_a = _cast_out(k1 * cos_h - k2 * sin_h, k_out_ptr, OUT_BF16)
    kr_b = _cast_out(k2 * cos_h + k1 * sin_h, k_out_ptr, OUT_BF16)
    for h in range(num_heads):
        q_in = b * q_sb + h * q_sh + s * q_ss
        kv_in = b * kv_sb + s * kv_ss + h * kv_sh
        bh_s = (b * num_heads + h) * seq_len + s
        q_out = bh_s * d_total
        v_out = bh_s * D_V
        qn = tl.load(q_ptr + q_in + ni, mask=nmask, other=0.0).to(tl.float32) * scale
        tl.store(q_out_ptr + q_out + ni, _cast_out(qn, q_out_ptr, OUT_BF16), mask=nmask)
        q1 = tl.load(q_ptr + q_in + D_NOPE + 2 * j, mask=rmask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + q_in + D_NOPE + 2 * j + 1, mask=rmask, other=0.0).to(tl.float32)
        tl.store(q_out_ptr + q_out + D_NOPE + j, _cast_out((q1 * cos_h - q2 * sin_h) * scale, q_out_ptr, OUT_BF16), mask=rmask)
        tl.store(q_out_ptr + q_out + D_NOPE + HALF_ROPE + j, _cast_out((q2 * cos_h + q1 * sin_h) * scale, q_out_ptr, OUT_BF16), mask=rmask)
        tl.store(k_out_ptr + q_out + ni, tl.load(kv_ptr + kv_in + ni, mask=nmask), mask=nmask)
        tl.store(k_out_ptr + q_out + D_NOPE + j, kr_a, mask=rmask)
        tl.store(k_out_ptr + q_out + D_NOPE + HALF_ROPE + j, kr_b, mask=rmask)
        tl.store(v_out_ptr + v_out + vi, tl.load(kv_ptr + kv_in + D_NOPE + vi, mask=vmask), mask=vmask)


@triton.jit(do_not_specialize=["seq_len", "gq_sb", "gq_sh", "gq_ss", "gk_sb", "gk_sh", "gk_ss", "gv_sb", "gv_sh", "gv_ss", "cs_sb", "pos_sb"])
def _mla_rope_expand_kv_bwd_kernel(
    gq_ptr, gk_ptr, gv_ptr, cos_ptr, sin_ptr, pos_ptr, dq_out_ptr, dkv_out_ptr, dkr_out_ptr,
    seq_len, num_heads, gq_sb, gq_sh, gq_ss, gk_sb, gk_sh, gk_ss, gv_sb, gv_sh, gv_ss,
    cs_sb, pos_sb, beta, inv_orig_max_pe,
    D_NOPE: tl.constexpr, D_V: tl.constexpr, HALF_ROPE: tl.constexpr,
    BN: tl.constexpr, BV: tl.constexpr, BH: tl.constexpr, OUT_BF16: tl.constexpr,
):  # fmt: skip
    bs = tl.program_id(0).to(tl.int64)
    b = bs // seq_len
    s = bs - b * seq_len
    d_rope = 2 * HALF_ROPE
    d_total = D_NOPE + d_rope
    d_kv = D_NOPE + D_V
    ni = tl.arange(0, BN)
    nmask = ni < D_NOPE
    vi = tl.arange(0, BV)
    vmask = vi < D_V
    j = tl.arange(0, BH)
    rmask = j < HALF_ROPE
    cs_off = b * cs_sb + s * d_rope
    cos_h = tl.load(cos_ptr + cs_off + j, mask=rmask, other=0.0).to(tl.float32)
    sin_h = tl.load(sin_ptr + cs_off + j, mask=rmask, other=0.0).to(tl.float32)
    scale = 1.0 + beta * tl.log(1.0 + tl.floor(tl.load(pos_ptr + b * pos_sb + s).to(tl.float32) * inv_orig_max_pe))
    acc_a = tl.zeros((BH,), dtype=tl.float32)
    acc_b = tl.zeros((BH,), dtype=tl.float32)
    dkv_tok = bs * num_heads * d_kv
    for h in range(num_heads):
        gq_in = b * gq_sb + h * gq_sh + s * gq_ss
        gk_in = b * gk_sb + h * gk_sh + s * gk_ss
        gv_in = b * gv_sb + h * gv_sh + s * gv_ss
        dq_out = ((b * num_heads + h) * seq_len + s) * d_total
        dkv_out = dkv_tok + h * d_kv
        qn = tl.load(gq_ptr + gq_in + ni, mask=nmask, other=0.0).to(tl.float32) * scale
        tl.store(dq_out_ptr + dq_out + ni, _cast_out(qn, dq_out_ptr, OUT_BF16), mask=nmask)
        ga = tl.load(gq_ptr + gq_in + D_NOPE + j, mask=rmask, other=0.0).to(tl.float32)
        gb = tl.load(gq_ptr + gq_in + D_NOPE + HALF_ROPE + j, mask=rmask, other=0.0).to(tl.float32)
        tl.store(dq_out_ptr + dq_out + D_NOPE + 2 * j, _cast_out((ga * cos_h + gb * sin_h) * scale, dq_out_ptr, OUT_BF16), mask=rmask)
        tl.store(dq_out_ptr + dq_out + D_NOPE + 2 * j + 1, _cast_out((-ga * sin_h + gb * cos_h) * scale, dq_out_ptr, OUT_BF16), mask=rmask)
        tl.store(dkv_out_ptr + dkv_out + ni, tl.load(gk_ptr + gk_in + ni, mask=nmask), mask=nmask)
        tl.store(dkv_out_ptr + dkv_out + D_NOPE + vi, tl.load(gv_ptr + gv_in + vi, mask=vmask), mask=vmask)
        acc_a += tl.load(gk_ptr + gk_in + D_NOPE + j, mask=rmask, other=0.0).to(tl.float32)
        acc_b += tl.load(gk_ptr + gk_in + D_NOPE + HALF_ROPE + j, mask=rmask, other=0.0).to(tl.float32)
    ra = _cast_out(acc_a, dkr_out_ptr, OUT_BF16).to(tl.float32)
    rb = _cast_out(acc_b, dkr_out_ptr, OUT_BF16).to(tl.float32)
    k_base = bs * d_rope
    tl.store(dkr_out_ptr + k_base + 2 * j, _cast_out(ra * cos_h + rb * sin_h, dkr_out_ptr, OUT_BF16), mask=rmask)
    tl.store(dkr_out_ptr + k_base + 2 * j + 1, _cast_out(-ra * sin_h + rb * cos_h, dkr_out_ptr, OUT_BF16), mask=rmask)


class _FusedMistral4MLARopeExpandKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q_states, kv_b_out, k_rot, cos, sin, position_ids, d_nope, d_v, d_rope, beta, orig_max_pe):
        q_in = q_states if q_states.stride(-1) == 1 else q_states.contiguous()
        kv_in = kv_b_out if kv_b_out.stride(-1) == 1 else kv_b_out.contiguous()
        kr_in = k_rot if k_rot.is_contiguous() else k_rot.contiguous()
        cos_in = cos if cos.is_contiguous() else cos.contiguous()
        sin_in = sin if sin.is_contiguous() else sin.contiguous()
        pos_in = position_ids if position_ids.is_contiguous() else position_ids.contiguous()
        bsz, num_heads, seq_len, d_total = q_in.shape
        q_out = torch.empty((bsz, num_heads, seq_len, d_total), device=q_in.device, dtype=q_in.dtype)
        k_out = torch.empty((bsz, num_heads, seq_len, d_nope + d_rope), device=kv_in.device, dtype=kv_in.dtype)
        v_out = torch.empty((bsz, num_heads, seq_len, d_v), device=kv_in.device, dtype=kv_in.dtype)
        half_rope = d_rope // 2
        cs_sb = 0 if cos_in.size(0) == 1 else cos_in.stride(0)
        pos_sb = 0 if pos_in.size(0) == 1 else pos_in.stride(0)
        if bsz * seq_len > 0:
            bn, bv, bh = max(16, triton.next_power_of_2(d_nope)), max(16, triton.next_power_of_2(d_v)), max(16, triton.next_power_of_2(half_rope))
            nh_sig = 0 if num_heads == 0 else 1 if num_heads == 1 else 2 if (num_heads & 15) == 0 else 3
            al = ((q_in.data_ptr() | kv_in.data_ptr() | kr_in.data_ptr() | cos_in.data_ptr() | sin_in.data_ptr() | pos_in.data_ptr() | q_out.data_ptr() | k_out.data_ptr() | v_out.data_ptr()) & 15) == 0
            ck = (68, q_in.device.index, q_in.dtype, kv_in.dtype, kr_in.dtype, cos_in.dtype, sin_in.dtype, pos_in.dtype, nh_sig, d_nope, d_v, half_rope) if al else None
            _fast_launch(_mla_rope_expand_kv_fwd_kernel, (bsz * seq_len,), (q_in, kv_in, kr_in, cos_in, sin_in, pos_in, q_out, k_out, v_out, seq_len, num_heads, q_in.stride(0), q_in.stride(1), q_in.stride(2), kv_in.stride(0), kv_in.stride(1), kv_in.stride(2), cs_sb, pos_sb, float(beta), 1.0 / float(orig_max_pe)), key=ck, D_NOPE=d_nope, D_V=d_v, HALF_ROPE=half_rope, BN=bn, BV=bv, BH=bh, OUT_BF16=q_in.dtype == torch.bfloat16, num_warps=4)  # fmt: skip
        ctx.save_for_backward(cos_in, sin_in, pos_in)
        ctx.meta = (bsz, seq_len, num_heads, d_nope, d_v, d_rope, float(beta), int(orig_max_pe), q_in.dtype, kv_in.dtype, kr_in.dtype)
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v):
        cos_in, sin_in, pos_in = ctx.saved_tensors
        bsz, seq_len, num_heads, d_nope, d_v, d_rope, beta, orig_max_pe, q_dtype, kv_dtype, kr_dtype = ctx.meta
        gq = grad_q if grad_q.stride(-1) == 1 else grad_q.contiguous()
        gk = grad_k if grad_k.stride(-1) == 1 else grad_k.contiguous()
        gv = grad_v if grad_v.stride(-1) == 1 else grad_v.contiguous()
        dq = torch.empty((bsz, num_heads, seq_len, d_nope + d_rope), device=gq.device, dtype=q_dtype)
        dkv = torch.empty((bsz, seq_len, num_heads, d_nope + d_v), device=gk.device, dtype=kv_dtype)
        dkr = torch.empty((bsz, 1, seq_len, d_rope), device=gk.device, dtype=kr_dtype)
        half_rope = d_rope // 2
        cs_sb = 0 if cos_in.size(0) == 1 else cos_in.stride(0)
        pos_sb = 0 if pos_in.size(0) == 1 else pos_in.stride(0)
        if bsz * seq_len > 0:
            bn, bv, bh = max(16, triton.next_power_of_2(d_nope)), max(16, triton.next_power_of_2(d_v)), max(16, triton.next_power_of_2(half_rope))
            nh_sig = 0 if num_heads == 0 else 1 if num_heads == 1 else 2 if (num_heads & 15) == 0 else 3
            al = ((gq.data_ptr() | gk.data_ptr() | gv.data_ptr() | cos_in.data_ptr() | sin_in.data_ptr() | pos_in.data_ptr() | dq.data_ptr() | dkv.data_ptr() | dkr.data_ptr()) & 15) == 0
            ck = (69, gq.device.index, gq.dtype, gk.dtype, gv.dtype, cos_in.dtype, sin_in.dtype, pos_in.dtype, q_dtype, nh_sig, d_nope, d_v, half_rope) if al else None
            _fast_launch(_mla_rope_expand_kv_bwd_kernel, (bsz * seq_len,), (gq, gk, gv, cos_in, sin_in, pos_in, dq, dkv, dkr, seq_len, num_heads, gq.stride(0), gq.stride(1), gq.stride(2), gk.stride(0), gk.stride(1), gk.stride(2), gv.stride(0), gv.stride(1), gv.stride(2), cs_sb, pos_sb, float(beta), 1.0 / float(orig_max_pe)), key=ck, D_NOPE=d_nope, D_V=d_v, HALF_ROPE=half_rope, BN=bn, BV=bv, BH=bh, OUT_BF16=q_dtype == torch.bfloat16, num_warps=4)  # fmt: skip
        return dq, dkv, dkr, None, None, None, None, None, None, None, None


def fused_mistral4_mla_rope_expand_kv(
    q_states: torch.Tensor, kv_b_out: torch.Tensor, k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    position_ids: torch.Tensor, *, qk_nope_head_dim: int, v_head_dim: int, qk_rope_head_dim: int,
    beta: float, orig_max_pe: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    return _FusedMistral4MLARopeExpandKV.apply(
        q_states, kv_b_out, k_rot, cos, sin, position_ids,
        qk_nope_head_dim, v_head_dim, qk_rope_head_dim, beta, orig_max_pe,
    )
