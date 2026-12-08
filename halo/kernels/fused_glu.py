"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.kernels.fast_launch import _fast_launch

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4 and Qwen/GLM expert widths."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _kernel_args(combine: GluCombine) -> dict:
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
    }


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid, tile = _glu_launch(n_rows, width)
    sg, su = gate.stride(0), up.stride(0)
    al = ((gate.data_ptr() | up.data_ptr() | out.data_ptr() | width | sg | su) & 15) == 0 and width > 1 and sg > 1 and su > 1
    ck = (61, gate.device.index, gate.dtype, up.dtype, combine.activation, combine.clamp_activated, combine.up_plus_one, combine.alpha, combine.limit, tile["BLOCK_M"], tile["ROWS"]) if al and gate.is_cuda else None
    _fast_launch(_glu_fwd_kernel, grid, (gate, up, out, n_rows, width, sg, su), key=ck, alpha=combine.alpha, limit=combine.limit, ACTIVATION=combine.activation, CLAMP_ACTIVATED=combine.clamp_activated, UP_PLUS_ONE=combine.up_plus_one, **tile)
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
) -> None:
    n_rows, width = gate.shape
    grid, tile = _glu_launch(n_rows, width)
    go = grad_out.view(n_rows, width) if grad_out.is_contiguous() else grad_out.contiguous().view(n_rows, width)
    sg, su, sdg, sdu = gate.stride(0), up.stride(0), dgate.stride(0), dup.stride(0)
    al = ((gate.data_ptr() | up.data_ptr() | go.data_ptr() | dgate.data_ptr() | dup.data_ptr() | width | sg | su | sdg | sdu) & 15) == 0 and width > 1 and sg > 1 and su > 1 and sdg > 1 and sdu > 1
    ck = (62, gate.device.index, gate.dtype, up.dtype, go.dtype, combine.activation, combine.clamp_activated, combine.up_plus_one, combine.alpha, combine.limit, tile["BLOCK_M"], tile["ROWS"]) if al and gate.is_cuda else None
    _fast_launch(_glu_bwd_kernel, grid, (gate, up, go, dgate, dup, n_rows, width, sg, su, sdg, sdu), key=ck, alpha=combine.alpha, limit=combine.limit, ACTIVATION=combine.activation, CLAMP_ACTIVATED=combine.clamp_activated, UP_PLUS_ONE=combine.up_plus_one, **tile)


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


@triton.jit(do_not_specialize=["n_rows"])
def _weighted_glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    weight_ptr,
    gbias_ptr,
    ubias_ptr,
    eids_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        row_valid = row < n_rows
        mask = col_mask & row_valid
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eids_ptr + row, mask=row_valid, other=0).to(tl.int64)
            gate = gate + tl.load(gbias_ptr + eid * width + cols, mask=mask, other=0.0).to(tl.float32)
            up = up + tl.load(ubias_ptr + eid * width + cols, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        if HAS_WEIGHT:
            w = tl.load(weight_ptr + row, mask=row_valid, other=0.0).to(tl.float32)
            out = out * w
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "weight_grad"])
def _weighted_glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    weight_ptr,
    gbias_ptr,
    ubias_ptr,
    eids_ptr,
    dgate_ptr,
    dup_ptr,
    dweight_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    weight_grad,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    w = tl.load(weight_ptr + row).to(tl.float32) if HAS_WEIGHT else 1.0
    eid = tl.load(eids_ptr + row).to(tl.int64) if HAS_BIAS else 0
    dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in range(0, width, BLOCK_M):
        cols = start + tl.arange(0, BLOCK_M)
        mask = cols < width
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            gate = gate + tl.load(gbias_ptr + eid * width + cols, mask=mask, other=0.0).to(tl.float32)
            up = up + tl.load(ubias_ptr + eid * width + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        dout_w = dout * w if HAS_WEIGHT else dout
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            act_out = activated * up
            dgate = dout_w * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout_w * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            act_out = activated * up
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout_w * up * activation_grad
            dup = dout_w * activated
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            act_out = activated * up_g
            dglu = s + gate_a * alpha * s * (1.0 - s)
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout_w * up_g * dglu * gate_in
            dup = dout_w * activated * up_in
        if HAS_WEIGHT:  # noqa: SIM102
            if weight_grad:
                dot += tl.where(mask, dout * act_out, 0.0)
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)
    if HAS_WEIGHT:  # noqa: SIM102
        if weight_grad:
            tl.store(dweight_ptr + row, tl.sum(dot, axis=0))


@triton.jit
def _segment_bias_grad_2_kernel(
    dgate_ptr,
    dup_ptr,
    offs_ptr,
    dgbias_ptr,
    dubias_ptr,
    width,
    stride_dgate,
    stride_dup,
    BLOCK_M: tl.constexpr,
):
    col_block = tl.program_id(0)
    e = tl.program_id(1)
    cols = col_block * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = cols < width
    start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    end_m = tl.load(offs_ptr + e)
    acc_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for row in range(start_m, end_m):
        r64 = tl.cast(row, tl.int64)
        acc_g += tl.load(dgate_ptr + r64 * stride_dgate + cols, mask=mask, other=0.0).to(tl.float32)
        acc_u += tl.load(dup_ptr + r64 * stride_dup + cols, mask=mask, other=0.0).to(tl.float32)
    e64 = tl.cast(e, tl.int64)
    tl.store(dgbias_ptr + e64 * width + cols, acc_g, mask=mask)
    tl.store(dubias_ptr + e64 * width + cols, acc_u, mask=mask)


def _weighted_glu_forward(
    gate: torch.Tensor,
    up: torch.Tensor,
    weights: torch.Tensor | None,
    gate_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    eids: torch.Tensor | None,
    combine: GluCombine,
) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows == 0:
        return out
    grid, tile = _glu_launch(n_rows, width)
    w_arg = weights.contiguous() if weights is not None else gate
    has_bias = gate_bias is not None and up_bias is not None and eids is not None
    gb_arg = gate_bias.contiguous() if has_bias else gate
    ub_arg = up_bias.contiguous() if has_bias else gate
    eid_arg = eids.contiguous() if has_bias else gate
    _fast_launch(_weighted_glu_fwd_kernel, grid, (gate, up, w_arg, gb_arg, ub_arg, eid_arg, out, n_rows, width, gate.stride(0), up.stride(0)), HAS_WEIGHT=weights is not None, HAS_BIAS=has_bias, **_kernel_args(combine), **tile)
    return out


def _weighted_glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    weights: torch.Tensor | None,
    gate_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
    eids: torch.Tensor | None,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
    *,
    need_weight_grad: bool,
) -> torch.Tensor | None:
    n_rows, width = gate.shape
    dweight = (
        torch.empty((n_rows,), device=gate.device, dtype=torch.float32)
        if (weights is not None and need_weight_grad)
        else None
    )
    if n_rows == 0:
        return dweight.to(weights.dtype) if dweight is not None else None
    has_bias = gate_bias is not None and up_bias is not None and eids is not None
    w_arg = weights.contiguous() if weights is not None else gate
    gb_arg = gate_bias.contiguous() if has_bias else gate
    ub_arg = up_bias.contiguous() if has_bias else gate
    eid_arg = eids.contiguous() if has_bias else gate
    dw_arg = dweight if dweight is not None else gate
    block_m = 1024 if width > 512 else 512
    _fast_launch(_weighted_glu_bwd_kernel, (n_rows,), (gate, up, grad_out.contiguous().view(n_rows, width), w_arg, gb_arg, ub_arg, eid_arg, dgate, dup, dw_arg, n_rows, width, gate.stride(0), up.stride(0), dgate.stride(0), dup.stride(0), combine.alpha, combine.limit, int(need_weight_grad)), ACTIVATION=combine.activation, CLAMP_ACTIVATED=combine.clamp_activated, UP_PLUS_ONE=combine.up_plus_one, HAS_WEIGHT=weights is not None, HAS_BIAS=has_bias, BLOCK_M=block_m, num_warps=8 if block_m == 1024 else 4)
    return dweight.to(weights.dtype) if dweight is not None else None


def _segment_bias_grad_2(
    dgate: torch.Tensor,
    dup: torch.Tensor,
    offs: torch.Tensor,
    num_experts: int,
    bias_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = dgate.shape[-1]
    if dgate.shape[0] == 0:
        z = torch.zeros((num_experts, width), device=dgate.device, dtype=bias_dtype)
        return z, z.clone()
    dgb = torch.empty((num_experts, width), device=dgate.device, dtype=bias_dtype)
    dub = torch.empty((num_experts, width), device=dgate.device, dtype=bias_dtype)
    block_m = 256
    grid = (triton.cdiv(width, block_m), num_experts)
    _fast_launch(_segment_bias_grad_2_kernel, grid, (dgate, dup, offs.to(torch.int32) if offs.dtype != torch.int32 else offs, dgb, dub, width, dgate.stride(0), dup.stride(0)), BLOCK_M=block_m, num_warps=4)
    return dgb, dub


class _FusedPackedWeightedGLU(torch.autograd.Function):
    """Fused ``weights[:, None] * GLU(gate_up)`` over packed ``[N, 2M]`` with atomic-free ``grad_weights``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, weights: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        w1d = weights.contiguous().view(-1)
        ctx.save_for_backward(rows2d, w1d)
        ctx.combine, ctx.shape, ctx.w_shape = combine, shape, weights.shape
        out = _weighted_glu_forward(rows2d[:, :width], rows2d[:, width:], w1d, None, None, None, combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows2d, w1d = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        dw = _weighted_glu_backward(
            rows2d[:, :width],
            rows2d[:, width:],
            grad_out,
            w1d,
            None,
            None,
            None,
            grad[:, :width],
            grad[:, width:],
            ctx.combine,
            need_weight_grad=ctx.needs_input_grad[1],
        )
        return grad.view(ctx.shape), (dw.view(ctx.w_shape) if dw is not None else None), None


class _FusedBiasWeightedGLU(torch.autograd.Function):
    """Fused ``weights[:, None] * GLU(gate + gbias[eids], up + ubias[eids])`` with segment-sum bias grads."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        gate_bias: torch.Tensor | None,
        up_bias: torch.Tensor | None,
        weights: torch.Tensor,
        eids: torch.Tensor,
        offs: torch.Tensor,
        combine: GluCombine,
    ) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        w1d = weights.contiguous().view(-1)
        ctx.has_bias = gate_bias is not None and up_bias is not None
        ctx.combine, ctx.shape, ctx.w_shape = combine, shape, weights.shape
        ctx.num_experts = gate_bias.shape[0] if ctx.has_bias else 0
        ctx.bias_dtype = gate_bias.dtype if ctx.has_bias else gate.dtype
        ctx.save_for_backward(
            gate2d,
            up2d,
            w1d,
            gate_bias if ctx.has_bias else None,
            up_bias if ctx.has_bias else None,
            eids if ctx.has_bias else None,
            offs if ctx.has_bias else None,
        )
        out = _weighted_glu_forward(gate2d, up2d, w1d, gate_bias, up_bias, eids, combine)
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate2d, up2d, w1d, gate_bias, up_bias, eids, offs = ctx.saved_tensors
        dgate = torch.empty_like(gate2d, memory_format=torch.contiguous_format)
        dup = torch.empty_like(up2d, memory_format=torch.contiguous_format)
        dw = _weighted_glu_backward(
            gate2d,
            up2d,
            grad_out,
            w1d,
            gate_bias,
            up_bias,
            eids,
            dgate,
            dup,
            ctx.combine,
            need_weight_grad=ctx.needs_input_grad[4],
        )
        dgb = dub = None
        if ctx.has_bias and (ctx.needs_input_grad[2] or ctx.needs_input_grad[3]):
            dgb, dub = _segment_bias_grad_2(dgate, dup, offs, ctx.num_experts, ctx.bias_dtype)
            if not ctx.needs_input_grad[2]:
                dgb = None
            if not ctx.needs_input_grad[3]:
                dub = None
        return (
            dgate.view(ctx.shape),
            dup.view(ctx.shape),
            dgb,
            dub,
            dw.view(ctx.w_shape) if dw is not None else None,
            None,
            None,
            None,
        )


class _FusedPackedBiasWeightedGLU(torch.autograd.Function):
    """Packed ``[N, 2M]`` variant of :class:`_FusedBiasWeightedGLU` returning one contiguous ``[N, 2M]`` grad."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        gate_bias: torch.Tensor | None,
        up_bias: torch.Tensor | None,
        weights: torch.Tensor,
        eids: torch.Tensor,
        offs: torch.Tensor,
        combine: GluCombine,
    ) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        w1d = weights.contiguous().view(-1)
        ctx.has_bias = gate_bias is not None and up_bias is not None
        ctx.combine, ctx.shape, ctx.w_shape = combine, shape, weights.shape
        ctx.num_experts = gate_bias.shape[0] if ctx.has_bias else 0
        ctx.bias_dtype = gate_bias.dtype if ctx.has_bias else gate_up.dtype
        ctx.save_for_backward(
            rows2d,
            w1d,
            gate_bias if ctx.has_bias else None,
            up_bias if ctx.has_bias else None,
            eids if ctx.has_bias else None,
            offs if ctx.has_bias else None,
        )
        out = _weighted_glu_forward(rows2d[:, :width], rows2d[:, width:], w1d, gate_bias, up_bias, eids, combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows2d, w1d, gate_bias, up_bias, eids, offs = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        dgate, dup = grad[:, :width], grad[:, width:]
        dw = _weighted_glu_backward(
            rows2d[:, :width],
            rows2d[:, width:],
            grad_out,
            w1d,
            gate_bias,
            up_bias,
            eids,
            dgate,
            dup,
            ctx.combine,
            need_weight_grad=ctx.needs_input_grad[3],
        )
        dgb = dub = None
        if ctx.has_bias and (ctx.needs_input_grad[1] or ctx.needs_input_grad[2]):
            dgb, dub = _segment_bias_grad_2(dgate, dup, offs, ctx.num_experts, ctx.bias_dtype)
            if not ctx.needs_input_grad[1]:
                dgb = None
            if not ctx.needs_input_grad[2]:
                dub = None
        return (
            grad.view(ctx.shape),
            dgb,
            dub,
            dw.view(ctx.w_shape) if dw is not None else None,
            None,
            None,
            None,
        )


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @property
    def name(self) -> str:
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def packed_weighted(self, gate_up: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedWeightedGLU.apply(gate_up, weights, self)
        return self._eager(*gate_up.chunk(2, dim=-1)) * weights.unsqueeze(-1).to(gate_up.dtype)

    def bias_weighted(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
        gate_bias: torch.Tensor | None,
        up_bias: torch.Tensor | None,
        weights: torch.Tensor,
        eids: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedBiasWeightedGLU.apply(gate, up, gate_bias, up_bias, weights, eids, offs, self)
        g = gate if gate_bias is None else gate + gate_bias.index_select(0, eids).to(gate.dtype)
        u = up if up_bias is None else up + up_bias.index_select(0, eids).to(up.dtype)
        return self._eager(g, u) * weights.unsqueeze(-1).to(gate.dtype)

    def packed_bias_weighted(
        self,
        gate_up: torch.Tensor,
        gate_bias: torch.Tensor | None,
        up_bias: torch.Tensor | None,
        weights: torch.Tensor,
        eids: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedBiasWeightedGLU.apply(gate_up, gate_bias, up_bias, weights, eids, offs, self)
        g, u = gate_up.chunk(2, dim=-1)
        if gate_bias is not None:
            g = g + gate_bias.index_select(0, eids).to(g.dtype)
        if up_bias is not None:
            u = u + up_bias.index_select(0, eids).to(u.dtype)
        return self._eager(g, u) * weights.unsqueeze(-1).to(gate_up.dtype)

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
