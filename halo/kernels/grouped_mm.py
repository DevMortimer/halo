"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import torch
import torch.nn.functional as F
from torch.autograd import Function

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128
_CACHED_OFFS_CAP: dict[int, bool] = {}


def use_cached_offs_gmm(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index
    use = _CACHED_OFFS_CAP.get(idx)
    if use is None:
        use = torch.cuda.get_device_capability(idx)[0] < 9
        _CACHED_OFFS_CAP[idx] = use
    return use


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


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
            grad_output = grad_output.contiguous() if grad_output.numel() else torch.empty_like(grad_output)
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
