"""Grouped GEMM with SM100+ broadcast-grad materialization and cached-offset <SM90 dispatch."""

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.triton_grouped_mm import triton_grouped_mm, triton_grouped_mm_enabled

GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
GROUPED_MM_SMALL_TILE_DIM = 128
_cached_offs_cap: dict[int, bool] = {}
_ts_mm_cache: list = []


def _ts_mm_fwd_impl(mat_a: torch.Tensor, mat_b: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    out = torch.empty((mat_a.shape[0], mat_b.shape[2]), device=mat_a.device, dtype=mat_a.dtype)
    a_parts, b_parts, o_parts = mat_a.split(sizes, 0), mat_b.unbind(0), out.split(sizes, 0)
    for i in range(len(sizes)):
        if sizes[i] > 0:
            torch.mm(a_parts[i], b_parts[i], out=o_parts[i])
    return out


def _ts_mm_bwd_impl(mat_a: torch.Tensor, mat_b: torch.Tensor, grad_output: torch.Tensor, sizes: list[int], need_a: bool, need_b: bool) -> tuple[torch.Tensor, torch.Tensor]:
    g_parts = grad_output.split(sizes, 0)
    if need_a:
        grad_a = torch.empty_like(mat_a)
        bt_parts, ga_parts = mat_b.transpose(1, 2).unbind(0), grad_a.split(sizes, 0)
        for i in range(len(sizes)):
            if sizes[i] > 0:
                torch.mm(g_parts[i], bt_parts[i], out=ga_parts[i])
    else:
        grad_a = torch.empty((0,), device=mat_a.device, dtype=mat_a.dtype)
    if need_b:
        grad_b = torch.empty_like(mat_b)
        at_parts, gb_parts = mat_a.t().split(sizes, 1), grad_b.unbind(0)
        for i in range(len(sizes)):
            if sizes[i] > 0:
                torch.mm(at_parts[i], g_parts[i], out=gb_parts[i])
            else:
                gb_parts[i].zero_()
    else:
        grad_b = torch.empty((0,), device=mat_b.device, dtype=mat_b.dtype)
    return grad_a, grad_b


def _get_ts_mm():
    if _ts_mm_cache:
        return _ts_mm_cache[0]
    try:
        pair = (torch.jit.script(_ts_mm_fwd_impl), torch.jit.script(_ts_mm_bwd_impl))
    except Exception:
        pair = None
    _ts_mm_cache.append(pair)
    return pair


def use_cached_offs_gmm(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if (use := _cached_offs_cap.get(idx := device.index)) is None:
        use = _cached_offs_cap[idx] = torch.cuda.get_device_capability(idx)[0] < 9
    return use


def _cached_offs_slices(offs: torch.Tensor, m_rows: int):
    ver = offs._version
    if (cached := getattr(offs, "_halo_cached_slices", None)) is not None and cached[0] == ver:
        return cached[1]
    ol = offs.tolist()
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
        if any(st == 0 for st in grad_output.stride()):
            grad_output = grad_output.contiguous() if grad_output.numel() else torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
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


def grouped_mm(mat_a, mat_b, *, offs=None):
    if offs is not None and mat_a.is_cuda and mat_a.ndim == 2 and mat_b.ndim == 3 and mat_a.dtype == mat_b.dtype:
        if mat_a.dtype in (torch.bfloat16, torch.float16) and triton_grouped_mm_enabled(mat_a.device):
            return triton_grouped_mm(mat_a, mat_b, offs=offs)
        if use_cached_offs_gmm(mat_a.device) and not torch.compiler.is_compiling():
            meta = _cached_offs_slices(offs, mat_a.shape[0])
            if meta is not None:
                return _CachedOffsGMM.apply(mat_a, mat_b, meta)
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


def grouped_mm_cached_offs(mat_a, mat_b, slices: tuple[tuple[int, int, int], ...]):
    return _CachedOffsGMM.apply(mat_a, mat_b, (slices, []))
