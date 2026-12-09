"""Zero-sync Hopper SM90+ / Blackwell SM100+ native F.grouped_mm with layout and broadcast-grad guards."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import Function

GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
GROUPED_MM_SMALL_TILE_DIM = 128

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


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
