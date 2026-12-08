"""Zero-sync Hopper SM90+ native F.grouped_mm with a minimal <SM90 dev fallback."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import Function

GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
GROUPED_MM_SMALL_TILE_DIM = 128

_cached_offs_cap: dict[int, bool] = {}
_ts_mm_cache: list = []
_sm90_dispatch_stats: dict[str, int] = {
    "native_fwd": 0,
    "native_bwd_da": 0,
    "native_bwd_db": 0,
    "offs_conversions": 0,
    "layout_copies": 0,
    "broadcast_grad_copies": 0,
}


def reset_sm90_grouped_mm_stats() -> None:
    for key in _sm90_dispatch_stats:
        _sm90_dispatch_stats[key] = 0


def get_sm90_grouped_mm_stats() -> dict[str, int]:
    return dict(_sm90_dispatch_stats)


def _ts_mm_fwd_impl(mat_a: torch.Tensor, mat_b: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    out = torch.empty((mat_a.shape[0], mat_b.shape[2]), device=mat_a.device, dtype=mat_a.dtype)
    a_parts, b_parts, o_parts = mat_a.split(sizes, 0), mat_b.unbind(0), out.split(sizes, 0)
    for i in range(len(sizes)):
        if sizes[i] > 0:
            torch.mm(a_parts[i], b_parts[i], out=o_parts[i])
    return out


def _ts_mm_bwd_impl(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    grad_output: torch.Tensor,
    sizes: list[int],
    need_a: bool,
    need_b: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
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
    idx = 0 if device.index is None else int(device.index)
    if (use := _cached_offs_cap.get(idx)) is None:
        use = _cached_offs_cap[idx] = torch.cuda.get_device_capability(idx)[0] < 9
    return use


def _cached_offs_sizes(offs: torch.Tensor, m_rows: int) -> list[int] | None:
    ver = offs._version
    if (cached := getattr(offs, "_halo_cached_sizes", None)) is not None and cached[0] == ver:
        return cached[1]
    ol = offs.tolist()
    if (not ol and m_rows != 0) or (ol and ol[-1] != m_rows):
        return None
    sizes = [end - s for s, end in zip((0, *ol[:-1]), ol, strict=True)] if ol else []
    offs._halo_cached_sizes = (ver, sizes)
    return sizes


def _normalize_offs(offs: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if offs is None:
        return None
    if offs.dtype == torch.int32 and offs.is_contiguous() and offs.device == device:
        return offs
    _sm90_dispatch_stats["offs_conversions"] += 1
    return offs.to(device=device, dtype=torch.int32).contiguous()


def _ensure_gmm_layout(t: torch.Tensor) -> torch.Tensor:
    s0, s1 = t.stride(-2), t.stride(-1)
    if s0 == 0 or s1 == 0:
        _sm90_dispatch_stats["broadcast_grad_copies"] += 1
        return torch.empty(t.shape, dtype=t.dtype, device=t.device) if t.numel() == 0 else t.contiguous()
    es = t.element_size()
    major = s0 if s1 == 1 else (s1 if s0 == 1 else -1)
    if (
        major < 0
        or (major * es) % GROUPED_MM_STRIDE_ALIGNMENT_BYTES != 0
        or (t.ndim == 3 and (t.stride(0) * es) % GROUPED_MM_STRIDE_ALIGNMENT_BYTES != 0)
    ):
        _sm90_dispatch_stats["layout_copies"] += 1
        return t.contiguous()
    return t


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    grad_output = _ensure_gmm_layout(grad_output)
    grad_a = grad_b = None
    if needs_a:
        _sm90_dispatch_stats["native_bwd_da"] += 1
        grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs)
    if needs_b:
        _sm90_dispatch_stats["native_bwd_db"] += 1
        grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        offs = _normalize_offs(offs, mat_a.device)
        mat_a, mat_b = _ensure_gmm_layout(mat_a), _ensure_gmm_layout(mat_b)
        ctx.save_for_backward(mat_a, mat_b, offs)
        _sm90_dispatch_stats["native_fwd"] += 1
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        return (*grouped_mm_grads(mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]), None)


class _CachedOffsGMM(Function):
    @staticmethod
    def forward(ctx, mat_a, mat_b, sizes: list[int]):
        ctx.save_for_backward(mat_a, mat_b)
        ctx.sizes = sizes
        if sizes and (ts := _get_ts_mm()) is not None:
            return ts[0](mat_a, mat_b, sizes)
        return _ts_mm_fwd_impl(mat_a, mat_b, sizes)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b = ctx.saved_tensors
        if any(st == 0 for st in grad_output.stride()):
            grad_output = (
                grad_output.contiguous()
                if grad_output.numel()
                else torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
            )
        need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if ctx.sizes and (ts := _get_ts_mm()) is not None:
            ga, gb = ts[1](mat_a, mat_b, grad_output, ctx.sizes, need_a, need_b)
        else:
            ga, gb = _ts_mm_bwd_impl(mat_a, mat_b, grad_output, ctx.sizes, need_a, need_b)
        return (ga if need_a else None), (gb if need_b else None), None


def grouped_mm(mat_a, mat_b, *, offs=None):
    if (
        offs is not None
        and mat_a.is_cuda
        and mat_a.ndim == 2
        and mat_b.ndim == 3
        and mat_a.dtype == mat_b.dtype
        and use_cached_offs_gmm(mat_a.device)
        and not torch.compiler.is_compiling()
    ):
        sizes = _cached_offs_sizes(offs, mat_a.shape[0])
        if sizes is not None:
            return _CachedOffsGMM.apply(mat_a, mat_b, sizes)
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
