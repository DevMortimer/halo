"""Grouped GEMM with SM100+ broadcast-grad materialization and cached-offset <SM90 dispatch."""

import threading

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.triton_grouped_mm import triton_grouped_mm, triton_grouped_mm_enabled

GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
GROUPED_MM_SMALL_TILE_DIM = 128
_cached_offs_cap: dict[int, bool] = {}
_ts_mm_cache: list = []
_offs_pin_local = threading.local()


def _ts_mm_fwd_impl(mat_a: torch.Tensor, mat_b: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    out = torch.empty((mat_a.shape[0], mat_b.shape[2]), device=mat_a.device, dtype=mat_a.dtype)
    a_parts, b_parts, o_parts = mat_a.split(sizes, 0), mat_b.unbind(0), out.split(sizes, 0)
    for i in range(len(sizes)):
        if sizes[i] > 0:
            torch.mm(a_parts[i], b_parts[i], out=o_parts[i])
    return out


def _ts_mm_bwd_impl(mat_a: torch.Tensor, mat_b: torch.Tensor, grad_output: torch.Tensor, sizes: list[int], need_a: bool, need_b: bool) -> tuple[torch.Tensor, torch.Tensor]:
    g_parts = grad_output.split(sizes, 0)
    grad_a = torch.empty_like(mat_a) if need_a else torch.empty((0,), device=mat_a.device, dtype=mat_a.dtype)
    grad_b = torch.empty_like(mat_b) if need_b else torch.empty((0,), device=mat_b.device, dtype=mat_b.dtype)
    bt_parts = mat_b.transpose(1, 2).unbind(0) if need_a else g_parts
    ga_parts = grad_a.split(sizes, 0) if need_a else g_parts
    at_parts = mat_a.t().split(sizes, 1) if need_b else g_parts
    gb_parts = grad_b.unbind(0) if need_b else g_parts
    for i in range(len(sizes)):
        if sizes[i] > 0:
            gi = g_parts[i]
            if need_a:
                torch.mm(gi, bt_parts[i], out=ga_parts[i])
            if need_b:
                torch.mm(at_parts[i], gi, out=gb_parts[i])
        elif need_b:
            gb_parts[i].zero_()
    return grad_a, grad_b


def _ts_dual_mm_fwd_impl(mat_a: torch.Tensor, mat_b1: torch.Tensor, mat_b2: torch.Tensor, sizes: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    o1 = torch.empty((mat_a.shape[0], mat_b1.shape[2]), device=mat_a.device, dtype=mat_a.dtype)
    o2 = torch.empty((mat_a.shape[0], mat_b2.shape[2]), device=mat_a.device, dtype=mat_a.dtype)
    a_parts, b1_parts, b2_parts = mat_a.split(sizes, 0), mat_b1.unbind(0), mat_b2.unbind(0)
    o1_parts, o2_parts = o1.split(sizes, 0), o2.split(sizes, 0)
    for i in range(len(sizes)):
        if sizes[i] > 0:
            ai = a_parts[i]
            torch.mm(ai, b1_parts[i], out=o1_parts[i])
            torch.mm(ai, b2_parts[i], out=o2_parts[i])
    return o1, o2


def _ts_dual_mm_bwd_impl(mat_a: torch.Tensor, mat_b1: torch.Tensor, mat_b2: torch.Tensor, go1: torch.Tensor, go2: torch.Tensor, sizes: list[int], need_a: bool, need_b1: bool, need_b2: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g1_parts, g2_parts = go1.split(sizes, 0), go2.split(sizes, 0)
    grad_a = torch.empty_like(mat_a) if need_a else torch.empty((0,), device=mat_a.device, dtype=mat_a.dtype)
    ga2 = torch.empty_like(mat_a) if need_a else torch.empty((0,), device=mat_a.device, dtype=mat_a.dtype)
    grad_b1 = torch.empty_like(mat_b1) if need_b1 else torch.empty((0,), device=mat_b1.device, dtype=mat_b1.dtype)
    grad_b2 = torch.empty_like(mat_b2) if need_b2 else torch.empty((0,), device=mat_b2.device, dtype=mat_b2.dtype)
    b1t, b2t = (mat_b1.transpose(1, 2).unbind(0) if need_a else g1_parts), (mat_b2.transpose(1, 2).unbind(0) if need_a else g1_parts)
    ga1_parts, ga2_parts = (grad_a.split(sizes, 0) if need_a else g1_parts), (ga2.split(sizes, 0) if need_a else g1_parts)
    at_parts = mat_a.t().split(sizes, 1) if (need_b1 or need_b2) else g1_parts
    gb1_parts, gb2_parts = (grad_b1.unbind(0) if need_b1 else g1_parts), (grad_b2.unbind(0) if need_b2 else g1_parts)
    for i in range(len(sizes)):
        if sizes[i] > 0:
            g1i, g2i = g1_parts[i], g2_parts[i]
            if need_a:
                torch.mm(g1i, b1t[i], out=ga1_parts[i])
                torch.mm(g2i, b2t[i], out=ga2_parts[i])
            if need_b1 or need_b2:
                ati = at_parts[i]
                if need_b1:
                    torch.mm(ati, g1i, out=gb1_parts[i])
                if need_b2:
                    torch.mm(ati, g2i, out=gb2_parts[i])
        else:
            if need_b1:
                gb1_parts[i].zero_()
            if need_b2:
                gb2_parts[i].zero_()
    if need_a:
        grad_a.add_(ga2)
    return grad_a, grad_b1, grad_b2


def _get_ts_mm():
    if _ts_mm_cache:
        return _ts_mm_cache[0]
    try:
        quad = (torch.jit.script(_ts_mm_fwd_impl), torch.jit.script(_ts_mm_bwd_impl), torch.jit.script(_ts_dual_mm_fwd_impl), torch.jit.script(_ts_dual_mm_bwd_impl))
    except Exception:
        quad = None
    _ts_mm_cache.append(quad)
    return quad


def use_cached_offs_gmm(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if (use := _cached_offs_cap.get(idx := device.index)) is None:
        use = _cached_offs_cap[idx] = torch.cuda.get_device_capability(idx)[0] < 9
    return use


def _offs_to_list(offs: torch.Tensor) -> list[int]:
    if offs.is_cuda and offs.dtype == torch.int32 and offs.ndim == 1 and offs.is_contiguous() and 0 < offs.numel() <= 1024:
        pins = getattr(_offs_pin_local, "bufs", None)
        if pins is None:
            pins = _offs_pin_local.bufs = {}
        n = offs.numel()
        if (buf := pins.get(n)) is None:
            if len(pins) >= 16:
                pins.clear()
            buf = pins[n] = torch.empty(n, dtype=torch.int32, pin_memory=True)
        buf.copy_(offs)
        return buf.tolist()
    return offs.tolist()


def _cached_offs_slices(offs: torch.Tensor, m_rows: int):
    ver = offs._version
    if (cached := getattr(offs, "_halo_cached_slices", None)) is not None and cached[0] == ver:
        return cached[1]
    ol = _offs_to_list(offs)
    if (not ol and m_rows != 0) or (ol and ol[-1] != m_rows):
        return None
    sizes = [end - s for s, end in zip((0, *ol[:-1]), ol, strict=True)] if ol else []
    slices = tuple((e, s, end) for e, (s, end) in enumerate(zip((0, *ol[:-1]), ol, strict=True)) if end > s) if ol else ()
    meta = (slices, sizes)
    offs._halo_cached_slices = (ver, meta)
    return meta


def _ensure_gmm_layout(t: torch.Tensor) -> torch.Tensor:
    s0, s1 = t.stride(-2), t.stride(-1)
    if s0 == 0 or s1 == 0:
        return torch.empty(t.shape, dtype=t.dtype, device=t.device) if t.numel() == 0 else t.contiguous()
    major, es = (s0 if s1 == 1 else (s1 if s0 == 1 else -1)), t.element_size()
    return t.contiguous() if major < 0 or (major * es) % GROUPED_MM_STRIDE_ALIGNMENT_BYTES != 0 or (t.ndim == 3 and (t.stride(0) * es) % GROUPED_MM_STRIDE_ALIGNMENT_BYTES != 0) else t


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    grad_output = _ensure_gmm_layout(grad_output)
    return (F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None), (F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None)


class _GroupedMMFunction(Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None and (offs.dtype != torch.int32 or not offs.is_contiguous() or offs.device != mat_a.device):
            offs = offs.to(device=mat_a.device, dtype=torch.int32).contiguous()
        mat_a, mat_b = _ensure_gmm_layout(mat_a), _ensure_gmm_layout(mat_b)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        return (*grouped_mm_grads(mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]), None)


def _norm_grad_out(g: torch.Tensor) -> torch.Tensor:
    return (g.contiguous() if g.numel() else torch.empty(g.shape, dtype=g.dtype, device=g.device)) if any(st == 0 for st in g.stride()) else g


class _CachedOffsGMM(Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, meta):
        slices, sizes = meta
        ctx.save_for_backward(mat_a, mat_b)
        ctx.meta = meta
        if sizes and (ts := _get_ts_mm()) is not None:
            return ts[0](mat_a, mat_b, sizes)
        out = torch.empty((mat_a.shape[0], mat_b.shape[-1]), device=mat_a.device, dtype=mat_a.dtype)
        for e, s, end in slices:
            torch.mm(mat_a[s:end], mat_b[e], out=out[s:end])
        return out

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b = ctx.saved_tensors
        grad_output = _norm_grad_out(grad_output)
        need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        slices, sizes = ctx.meta
        if sizes and (ts := _get_ts_mm()) is not None:
            ga, gb = ts[1](mat_a, mat_b, grad_output, sizes, need_a, need_b)
            return (ga if need_a else None), (gb if need_b else None), None
        grad_a = torch.empty_like(mat_a) if need_a else None
        grad_b = torch.zeros_like(mat_b) if need_b else None
        for e, s, end in slices:
            if grad_a is not None:
                torch.mm(grad_output[s:end], mat_b[e].t(), out=grad_a[s:end])
            if grad_b is not None:
                torch.mm(mat_a[s:end].t(), grad_output[s:end], out=grad_b[e])
        return grad_a, grad_b, None


class _CachedOffsDualGMM(Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b1, mat_b2, meta):
        slices, sizes = meta
        ctx.save_for_backward(mat_a, mat_b1, mat_b2)
        ctx.meta = meta
        ctx.set_materialize_grads(False)
        if sizes and (ts := _get_ts_mm()) is not None:
            return ts[2](mat_a, mat_b1, mat_b2, sizes)
        o1 = torch.empty((mat_a.shape[0], mat_b1.shape[-1]), device=mat_a.device, dtype=mat_a.dtype)
        o2 = torch.empty((mat_a.shape[0], mat_b2.shape[-1]), device=mat_a.device, dtype=mat_a.dtype)
        for e, s, end in slices:
            ai = mat_a[s:end]
            torch.mm(ai, mat_b1[e], out=o1[s:end])
            torch.mm(ai, mat_b2[e], out=o2[s:end])
        return o1, o2

    @staticmethod
    def backward(ctx, go1, go2):
        mat_a, mat_b1, mat_b2 = ctx.saved_tensors
        need_a, need_b1, need_b2 = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        slices, sizes = ctx.meta
        if go1 is None and go2 is None:
            return None, None, None, None
        ts = _get_ts_mm() if sizes else None
        if go1 is not None and go2 is not None:
            go1, go2 = _norm_grad_out(go1), _norm_grad_out(go2)
            if ts is not None:
                ga, gb1, gb2 = ts[3](mat_a, mat_b1, mat_b2, go1, go2, sizes, need_a, need_b1, need_b2)
                return (ga if need_a else None), (gb1 if need_b1 else None), (gb2 if need_b2 else None), None
            ga1, ga2 = (torch.empty_like(mat_a), torch.empty_like(mat_a)) if need_a else (None, None)
            gb1, gb2 = (torch.zeros_like(mat_b1) if need_b1 else None), (torch.zeros_like(mat_b2) if need_b2 else None)
            for e, s, end in slices:
                if ga1 is not None:
                    torch.mm(go1[s:end], mat_b1[e].t(), out=ga1[s:end])
                    torch.mm(go2[s:end], mat_b2[e].t(), out=ga2[s:end])
                if gb1 is not None:
                    torch.mm(mat_a[s:end].t(), go1[s:end], out=gb1[e])
                if gb2 is not None:
                    torch.mm(mat_a[s:end].t(), go2[s:end], out=gb2[e])
            if ga1 is not None:
                ga1.add_(ga2)
            return ga1, gb1, gb2, None
        mb, go, nb, is_first = (mat_b1, _norm_grad_out(go1), need_b1, True) if go1 is not None else (mat_b2, _norm_grad_out(go2), need_b2, False)
        if ts is not None:
            ga, gb = ts[1](mat_a, mb, go, sizes, need_a, nb)
            ga, gb = (ga if need_a else None), (gb if nb else None)
        else:
            ga, gb = (torch.empty_like(mat_a) if need_a else None), (torch.zeros_like(mb) if nb else None)
            for e, s, end in slices:
                if ga is not None:
                    torch.mm(go[s:end], mb[e].t(), out=ga[s:end])
                if gb is not None:
                    torch.mm(mat_a[s:end].t(), go[s:end], out=gb[e])
        return ga, (gb if is_first else None), (None if is_first else gb), None


def grouped_mm(mat_a, mat_b, *, offs=None):
    if offs is not None and mat_a.is_cuda and mat_a.ndim == 2 and mat_b.ndim == 3 and mat_a.dtype == mat_b.dtype:
        if mat_a.dtype in (torch.bfloat16, torch.float16) and triton_grouped_mm_enabled(mat_a.device):
            return triton_grouped_mm(mat_a, mat_b, offs=offs)
        if use_cached_offs_gmm(mat_a.device) and not torch.compiler.is_compiling():
            meta = _cached_offs_slices(offs, mat_a.shape[0])
            if meta is not None:
                return _CachedOffsGMM.apply(mat_a, mat_b, meta)
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


def grouped_mm_dual(mat_a, mat_b1, mat_b2, *, offs=None):
    if offs is not None and mat_a.is_cuda and mat_a.ndim == 2 and mat_b1.ndim == 3 and mat_b2.ndim == 3 and mat_a.dtype == mat_b1.dtype == mat_b2.dtype and not (mat_a.dtype in (torch.bfloat16, torch.float16) and triton_grouped_mm_enabled(mat_a.device)) and use_cached_offs_gmm(mat_a.device) and not torch.compiler.is_compiling():
        meta = _cached_offs_slices(offs, mat_a.shape[0])
        if meta is not None:
            return _CachedOffsDualGMM.apply(mat_a, mat_b1, mat_b2, meta)
    return grouped_mm(mat_a, mat_b1, offs=offs), grouped_mm(mat_a, mat_b2, offs=offs)


def grouped_mm_cached_offs(mat_a, mat_b, slices: tuple[tuple[int, int, int], ...]):
    return _CachedOffsGMM.apply(mat_a, mat_b, (slices, []))
