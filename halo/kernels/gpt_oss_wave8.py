from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fast_launch import _fast_launch

_expert_arange_cache: dict[tuple[int | None, int], torch.Tensor] = {}


def _expert_onehot(eids: torch.Tensor, num_experts: int, dtype: torch.dtype) -> torch.Tensor:
    ver = eids._version
    if (cached := getattr(eids, "_halo_onehot", None)) is not None and cached[0] == ver and cached[1] == num_experts and cached[2] == dtype:
        return cached[3]
    akey = (eids.device.index, num_experts)
    if (ar := _expert_arange_cache.get(akey)) is None:
        if len(_expert_arange_cache) >= 32:
            _expert_arange_cache.clear()
        ar = _expert_arange_cache[akey] = torch.arange(num_experts, device=eids.device).unsqueeze(1)
    oh = (ar == eids).to(dtype)
    eids._halo_onehot = (ver, num_experts, dtype, oh)
    return oh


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


@triton.jit(do_not_specialize=["sq_b", "sq_h", "sq_s", "sk_b", "sk_h", "sk_s", "sqo_b", "sqo_h", "sqo_s", "sko_b", "sko_h", "sko_s", "sc_b", "sc_s", "ss_b", "ss_s", "S", "HQ"])
def _gptoss_rope_qk_kernel(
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
    cf = tl.load(cos_ptr + b * sc_b + s * sc_s + offs, mask=mask, other=0.0).to(tl.float32)
    sf = tl.load(sin_ptr + b * ss_b + s * ss_s + offs, mask=mask, other=0.0).to(tl.float32)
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
            y1 = _to_bf16_rn(_to_bf16_rn(x1 * cf).to(tl.float32) + _to_bf16_rn(x2 * sf).to(tl.float32))
            y2 = _to_bf16_rn(_to_bf16_rn(x2 * cf).to(tl.float32) - _to_bf16_rn(x1 * sf).to(tl.float32))
        else:
            y1 = _to_bf16_rn(_to_bf16_rn(x1 * cf).to(tl.float32) - _to_bf16_rn(x2 * sf).to(tl.float32))
            y2 = _to_bf16_rn(_to_bf16_rn(x2 * cf).to(tl.float32) + _to_bf16_rn(x1 * sf).to(tl.float32))
    else:
        y1f = (x1 * cf + x2 * sf) if IS_BWD else (x1 * cf - x2 * sf)
        y2f = (x2 * cf - x1 * sf) if IS_BWD else (x2 * cf + x1 * sf)
        y1 = _cast_out(y1f, qo_ptr, OUT_BF16)
        y2 = _cast_out(y2f, qo_ptr, OUT_BF16)
    tl.store(o_base + offs * sd_o, y1, mask=mask)
    tl.store(o_base + (offs + HALF) * sd_o, y2, mask=mask)


def _launch_gptoss_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, is_bwd: bool):
    B, HQ, S, D = q.shape
    HK, half = k.shape[1], D // 2
    out_dtype = q.dtype if (q.dtype == cos.dtype == sin.dtype) else torch.promote_types(q.dtype, torch.promote_types(cos.dtype, sin.dtype))
    qo = torch.empty((B, HQ, S, D), device=q.device, dtype=out_dtype)
    ko = torch.empty((B, HK, S, D), device=k.device, dtype=out_dtype)
    c = cos if cos.is_contiguous() else cos.contiguous()
    sn = sin if sin.is_contiguous() else sin.contiguous()
    sc_b, ss_b = (c.stride(0) if c.shape[0] > 1 else 0), (sn.stride(0) if sn.shape[0] > 1 else 0)
    block_half = max(16, triton.next_power_of_2(half))
    match_bf16 = q.dtype == torch.bfloat16 and c.dtype == torch.bfloat16 and sn.dtype == torch.bfloat16
    nw = 2 if block_half <= 64 else 4
    if B * S > 0:
        al = ((q.data_ptr() | k.data_ptr() | c.data_ptr() | sn.data_ptr() | qo.data_ptr() | ko.data_ptr() | half) & 15) == 0 and q.stride(3) == 1 and k.stride(3) == 1 and qo.stride(3) == 1 and ko.stride(3) == 1 and half > 1
        ck = (74, q.device.index, q.dtype, k.dtype, c.dtype, sn.dtype, out_dtype, match_bf16, is_bwd, block_half, nw) if al and q.is_cuda else None
        _fast_launch(_gptoss_rope_qk_kernel, (B * S, HQ + HK), (q, k, c, sn, qo, ko, q.stride(0), q.stride(1), q.stride(2), q.stride(3), k.stride(0), k.stride(1), k.stride(2), k.stride(3), qo.stride(0), qo.stride(1), qo.stride(2), qo.stride(3), ko.stride(0), ko.stride(1), ko.stride(2), ko.stride(3), sc_b, c.stride(1), ss_b, sn.stride(1), S, HQ, half), key=ck, MATCH_BF16=match_bf16, OUT_BF16=out_dtype == torch.bfloat16, IS_BWD=is_bwd, BLOCK_HALF=block_half, num_warps=nw)
    return qo, ko


class _FusedGptOssRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        ctx.save_for_backward(cos, sin)
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        return _launch_gptoss_rope(q, k, cos, sin, is_bwd=False)

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        dq, dk = _launch_gptoss_rope(dq_out, dk_out, cos, sin, is_bwd=True)
        return (dq if dq.dtype == ctx.q_dtype else dq.to(ctx.q_dtype)), (dk if dk.dtype == ctx.k_dtype else dk.to(ctx.k_dtype)), None, None


def fused_gptoss_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        q.is_cuda and k.is_cuda and cos.is_cuda and sin.is_cuda
        and q.ndim == 4 and k.ndim == 4 and cos.ndim == 3 and sin.ndim == 3
        and unsqueeze_dim == 1 and q.shape[-1] == k.shape[-1] and q.shape[-1] == 2 * cos.shape[-1]
        and q.dtype == k.dtype and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not cos.requires_grad and not sin.requires_grad
    ):
        return _FusedGptOssRoPE.apply(q, k, cos, sin)
    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    q1, q2 = torch.chunk(q, 2, dim=-1)
    k1, k2 = torch.chunk(k, 2, dim=-1)
    return torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1), torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)


@triton.jit(do_not_specialize=["n_rows"])
def _bias_clamped_glu_fwd_kernel(
    g_ptr, u_ptr, gb_ptr, ub_ptr, eid_ptr, out_ptr, n_rows, width, sg, su, alpha, limit,
    HAS_BIAS: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_M: tl.constexpr, ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        rvalid = row < n_rows
        mask = cmask & rvalid
        g = tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + row * su + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eid_ptr + row, mask=rvalid, other=0).to(tl.int64)
            g = g + tl.load(gb_ptr + eid * width + cols, mask=mask, other=0.0).to(tl.float32)
            u = u + tl.load(ub_ptr + eid * width + cols, mask=mask, other=0.0).to(tl.float32)
            if OUT_BF16:
                g = _to_bf16_rn(g).to(tl.float32)
                u = _to_bf16_rn(u).to(tl.float32)
        ga = tl.minimum(g, limit)
        ug = tl.minimum(tl.maximum(u, -limit), limit) + 1.0
        out = ga * tl.sigmoid(ga * alpha) * ug
        tl.store(out_ptr + row * width + cols, _cast_out(out, out_ptr, OUT_BF16), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _bias_clamped_glu_bwd_kernel(
    g_ptr, u_ptr, do_ptr, gb_ptr, ub_ptr, eid_ptr, dg_ptr, du_ptr, n_rows, width, sg, su, alpha, limit,
    HAS_BIAS: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_M: tl.constexpr, ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    cmask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        rvalid = row < n_rows
        mask = cmask & rvalid
        g = tl.load(g_ptr + row * sg + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + row * su + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eid_ptr + row, mask=rvalid, other=0).to(tl.int64)
            g = g + tl.load(gb_ptr + eid * width + cols, mask=mask, other=0.0).to(tl.float32)
            u = u + tl.load(ub_ptr + eid * width + cols, mask=mask, other=0.0).to(tl.float32)
            if OUT_BF16:
                g = _to_bf16_rn(g).to(tl.float32)
                u = _to_bf16_rn(u).to(tl.float32)
        do = tl.load(do_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        ga = tl.minimum(g, limit)
        s = tl.sigmoid(ga * alpha)
        glu = ga * s
        ug = tl.minimum(tl.maximum(u, -limit), limit) + 1.0
        dglu = s + ga * alpha * s * (1.0 - s)
        dg = do * ug * dglu * tl.where(g <= limit, 1.0, 0.0)
        du = do * glu * tl.where((u >= -limit) & (u <= limit), 1.0, 0.0)
        tl.store(dg_ptr + row * width + cols, _cast_out(dg, dg_ptr, OUT_BF16), mask=mask)
        tl.store(du_ptr + row * width + cols, _cast_out(du, du_ptr, OUT_BF16), mask=mask)


class _FusedGptOssBiasClampedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, gate_bias, up_bias, eids, offs, alpha, limit):
        g2 = gate if gate.stride(-1) == 1 else gate.contiguous()
        u2 = up if up.stride(-1) == 1 else up.contiguous()
        n_rows, width = g2.shape
        out = torch.empty((n_rows, width), device=g2.device, dtype=g2.dtype)
        has_bias = gate_bias is not None and up_bias is not None
        gb = (gate_bias if gate_bias.is_contiguous() else gate_bias.contiguous()) if has_bias else g2
        ub = (up_bias if up_bias.is_contiguous() else up_bias.contiguous()) if has_bias else g2
        ec = (eids if eids.is_contiguous() else eids.contiguous()) if has_bias else g2
        if n_rows > 0:
            bm, rows = (1024, 4) if width <= 1024 else (512, 8)
            grid, sg, su = (triton.cdiv(n_rows, rows), triton.cdiv(width, bm)), g2.stride(0), u2.stride(0)
            al = ((g2.data_ptr() | u2.data_ptr() | gb.data_ptr() | ub.data_ptr() | ec.data_ptr() | out.data_ptr() | width | sg | su) & 15) == 0 and width > 1 and sg > 1 and su > 1
            ck = (75, g2.device.index, g2.dtype, u2.dtype, gb.dtype, ub.dtype, ec.dtype, has_bias, bm, rows) if al and g2.is_cuda else None
            _fast_launch(_bias_clamped_glu_fwd_kernel, grid, (g2, u2, gb, ub, ec, out, n_rows, width, sg, su, float(alpha), float(limit)), key=ck, HAS_BIAS=has_bias, OUT_BF16=g2.dtype == torch.bfloat16, BLOCK_M=bm, ROWS=rows)
        ctx.save_for_backward(g2, u2, gb if has_bias else None, ub if has_bias else None, ec if has_bias else None, offs if has_bias else None)
        ctx.meta = (float(alpha), float(limit), has_bias, gate_bias.shape[0] if has_bias else 0, gate_bias.dtype if has_bias else g2.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        g2, u2, gate_bias, up_bias, eids, offs = ctx.saved_tensors
        alpha, limit, has_bias, num_experts, bias_dtype = ctx.meta
        n_rows, width = g2.shape
        dg = torch.empty((n_rows, width), device=g2.device, dtype=g2.dtype)
        du = torch.empty((n_rows, width), device=u2.device, dtype=u2.dtype)
        if n_rows > 0:
            bm, rows = (1024, 4) if width <= 1024 else (512, 8)
            grid, sg, su = (triton.cdiv(n_rows, rows), triton.cdiv(width, bm)), g2.stride(0), u2.stride(0)
            do_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
            gb, ub, ec = (gate_bias, up_bias, eids) if has_bias else (g2, g2, g2)
            al = ((g2.data_ptr() | u2.data_ptr() | do_c.data_ptr() | gb.data_ptr() | ub.data_ptr() | ec.data_ptr() | dg.data_ptr() | du.data_ptr() | width | sg | su) & 15) == 0 and width > 1 and sg > 1 and su > 1
            ck = (76, g2.device.index, g2.dtype, u2.dtype, do_c.dtype, gb.dtype, ub.dtype, ec.dtype, has_bias, bm, rows) if al and g2.is_cuda else None
            _fast_launch(_bias_clamped_glu_bwd_kernel, grid, (g2, u2, do_c, gb, ub, ec, dg, du, n_rows, width, sg, su, alpha, limit), key=ck, HAS_BIAS=has_bias, OUT_BF16=g2.dtype == torch.bfloat16, BLOCK_M=bm, ROWS=rows)
        dgb = dub = None
        if has_bias and (ctx.needs_input_grad[2] or ctx.needs_input_grad[3]):
            onehot = _expert_onehot(eids, num_experts, dg.dtype)
            if ctx.needs_input_grad[2]:
                dgb = onehot @ dg
                if dgb.dtype != bias_dtype:
                    dgb = dgb.to(bias_dtype)
            if ctx.needs_input_grad[3]:
                dub = onehot @ du
                if dub.dtype != bias_dtype:
                    dub = dub.to(bias_dtype)
        return dg, du, dgb, dub, None, None, None, None


def fused_gptoss_bias_clamped_glu(gate, up, gate_bias, up_bias, eids, offs, alpha: float, limit: float):
    return _FusedGptOssBiasClampedGLU.apply(gate, up, gate_bias, up_bias, eids, offs, alpha, limit)


@triton.jit(do_not_specialize=["n_src"])
def _post_bias_weighted_unpermute_fwd_kernel(
    src_ptr, bias_ptr, weight_ptr, eids_ptr, inv_map_ptr, out_ptr, n_src, hidden,
    TOP_K: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    cmask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vm = cmask & valid
        v = tl.load(src_ptr + src_row * hidden + cols, mask=vm, other=0.0).to(tl.float32)
        eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
        b = tl.load(bias_ptr + eid * hidden + cols, mask=vm, other=0.0).to(tl.float32)
        vb = _to_bf16_rn(v + b).to(tl.float32) if OUT_BF16 else (v + b)
        w = tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vb * w
    tl.store(out_ptr + row * hidden + cols, _cast_out(acc, out_ptr, OUT_BF16), mask=cmask)


@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _post_bias_weighted_unpermute_bwd_kernel(
    grad_out_ptr, src_ptr, bias_ptr, weight_ptr, token_idx_ptr, eids_ptr, grad_src_ptr, grad_weight_ptr,
    hidden, grad_out_stride, weight_grad, OUT_BF16: tl.constexpr, BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tok = tl.load(token_idx_ptr + row).to(tl.int64)
    w = tl.load(weight_ptr + row).to(tl.float32)
    eid = tl.load(eids_ptr + row).to(tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        g = tl.load(grad_out_ptr + tok * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_src_ptr + row * hidden + cols, _cast_out(g * w, grad_src_ptr, OUT_BF16), mask=mask)
        if weight_grad:
            v = tl.load(src_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(bias_ptr + eid * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            vb = _to_bf16_rn(v + b).to(tl.float32) if OUT_BF16 else (v + b)
            dot += g * vb
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


class _FusedPostBiasWeightedUnpermute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, bias, weight, token_idx, eids, inv_map, offs):
        sc = src if src.is_contiguous() else src.contiguous()
        bc = bias if bias.is_contiguous() else bias.contiguous()
        wc = weight if weight.is_contiguous() else weight.contiguous()
        ec = eids if eids.is_contiguous() else eids.contiguous()
        ic = inv_map if inv_map.is_contiguous() else inv_map.contiguous()
        tc = token_idx if token_idx.is_contiguous() else token_idx.contiguous()
        n_out, top_k = ic.shape
        hidden = sc.shape[-1]
        out = torch.empty((n_out, hidden), device=sc.device, dtype=sc.dtype)
        if n_out > 0:
            al = ((sc.data_ptr() | bc.data_ptr() | wc.data_ptr() | ec.data_ptr() | ic.data_ptr() | out.data_ptr() | hidden) & 15) == 0 and hidden > 1
            ck = (77, sc.device.index, sc.dtype, bc.dtype, wc.dtype, ec.dtype, ic.dtype, top_k) if al and sc.is_cuda else None
            _fast_launch(_post_bias_weighted_unpermute_fwd_kernel, (n_out, triton.cdiv(hidden, 1024)), (sc, bc, wc, ec, ic, out, sc.shape[0], hidden), key=ck, TOP_K=top_k, OUT_BF16=sc.dtype == torch.bfloat16, BLOCK_H=1024, num_warps=8)
        ctx.save_for_backward(sc, bc, wc, tc, ec, offs)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        sc, bc, wc, token_idx, ec, offs = ctx.saved_tensors
        n_src, hidden = sc.shape
        need_w = ctx.needs_input_grad[2]
        grad_src = torch.empty((n_src, hidden), device=sc.device, dtype=sc.dtype)
        grad_w = torch.empty((n_src,), device=sc.device, dtype=torch.float32) if need_w else wc
        gc = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        if n_src > 0:
            al = ((gc.data_ptr() | sc.data_ptr() | bc.data_ptr() | wc.data_ptr() | token_idx.data_ptr() | ec.data_ptr() | grad_src.data_ptr() | grad_w.data_ptr() | hidden) & 15) == 0 and hidden > 1
            ck = (78, sc.device.index, gc.dtype, sc.dtype, bc.dtype, wc.dtype, token_idx.dtype, ec.dtype, grad_w.dtype) if al and sc.is_cuda else None
            _fast_launch(_post_bias_weighted_unpermute_bwd_kernel, (n_src,), (gc, sc, bc, wc, token_idx, ec, grad_src, grad_w, hidden, gc.stride(0), int(need_w)), key=ck, OUT_BF16=sc.dtype == torch.bfloat16, BLOCK_H=1024)
        grad_b = None
        if ctx.needs_input_grad[1]:
            num_experts = bc.shape[0]
            if n_src == 0:
                grad_b = torch.zeros_like(bc)
            else:
                grad_b = _expert_onehot(ec, num_experts, grad_src.dtype) @ grad_src
                if grad_b.dtype != bc.dtype:
                    grad_b = grad_b.to(bc.dtype)
        return grad_src, grad_b, (grad_w if grad_w.dtype == wc.dtype else grad_w.to(wc.dtype)) if need_w else None, None, None, None, None


def fused_gptoss_down_bias_weighted_unpermute(src, bias, weight, token_idx, eids, inv_map, offs):
    return _FusedPostBiasWeightedUnpermute.apply(src, bias, weight, token_idx, eids, inv_map, offs)
