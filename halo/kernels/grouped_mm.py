"""Grouped GEMM with SM90/SM100 layout normalization and cached-offset <SM90 dispatch."""

import torch
import torch.nn.functional as F
from torch.autograd import Function

GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
GROUPED_MM_SMALL_TILE_DIM = 128
_cached_offs_cap: dict[int, bool] = {}


def use_cached_offs_gmm(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if (use := _cached_offs_cap.get(idx := device.index)) is None:
        use = _cached_offs_cap[idx] = torch.cuda.get_device_capability(idx)[0] < 9
    return use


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
    def forward(ctx, mat_a, mat_b, slices):
        out = torch.empty((mat_a.shape[0], mat_b.shape[-1]), device=mat_a.device, dtype=mat_a.dtype)
        for e, s, end in slices:
            torch.mm(mat_a[s:end], mat_b[e], out=out[s:end])
        ctx.save_for_backward(mat_a, mat_b)
        ctx.slices = slices
        return out

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b = ctx.saved_tensors
        if any(st == 0 for st in grad_output.stride()):
            grad_output = grad_output.contiguous() if grad_output.numel() else torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_a = torch.empty_like(mat_a) if need_a else None
        grad_b = torch.zeros_like(mat_b) if need_b else None
        for e, s, end in ctx.slices:
            if grad_a is not None:
                torch.mm(grad_output[s:end], mat_b[e].t(), out=grad_a[s:end])
            if grad_b is not None:
                torch.mm(mat_a[s:end].t(), grad_output[s:end], out=grad_b[e])
        return grad_a, grad_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


def grouped_mm_cached_offs(mat_a, mat_b, slices: tuple[tuple[int, int, int], ...]):
    return _CachedOffsGMM.apply(mat_a, mat_b, slices)
