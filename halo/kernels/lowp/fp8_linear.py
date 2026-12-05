"""Training-time FP8 ``nn.Linear`` on ``torch._scaled_mm``: operands quantized per row in one Triton pass, the row
scales applied to the product afterwards, backward in bf16. A row's scale depends on that row alone, so a micro-batch
split into row slices computes the same product."""

import logging
import re

import torch
import torch.nn as nn
import triton
import triton.language as tl

from halo.kernels.lowp.quantization import E4M3_MAX

logger = logging.getLogger(__name__)

# Below this a layer's GEMM is too small to repay the quantize passes and the scale multiply.
MIN_FEATURES = 2048
# Embeddings and the head are precision-critical; a MoE router is tiny and routes on its logits.
_KEPT_BF16 = re.compile(r"(^|\.)(lm_head|embed\w*|router|gate)(\.|$)")


@triton.jit
def _quantize_rows_kernel(x_ptr, q_ptr, scale_ptr, K, FMAX: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < K
    x = tl.load(x_ptr + row * K + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12) / FMAX
    scaled = tl.minimum(tl.maximum(x / scale, -FMAX), FMAX)  # the cast would turn an overshoot into NaN
    tl.store(q_ptr + row * K + cols, scaled.to(tl.float8e4nv, fp_downcast_rounding="rtne"), mask=mask)
    tl.store(scale_ptr + row, scale)


def quantize_rows(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = t.contiguous()
    rows, k = t.shape
    q = torch.empty_like(t, dtype=torch.float8_e4m3fn)
    scale = torch.empty(rows, dtype=torch.float32, device=t.device)
    _quantize_rows_kernel[(rows,)](t, q, scale, k, FMAX=E4M3_MAX, BLOCK=triton.next_power_of_2(k), num_warps=16)
    return q, scale


class _Fp8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        x8, x_scale = quantize_rows(x)
        w8, w_scale = quantize_rows(weight)
        ctx.save_for_backward(x, weight)
        one = torch.ones((), dtype=torch.float32, device=x.device)
        out = torch._scaled_mm(x8, w8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
        return out.mul_(x_scale[:, None]).mul_(w_scale)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.to(torch.bfloat16)
        dx = grad @ weight if ctx.needs_input_grad[0] else None
        return dx, grad.t() @ x if ctx.needs_input_grad[1] else None


class Fp8Linear(nn.Linear):
    """Retyped from an ``nn.Linear``; eval and ``no_grad`` forwards stay bf16."""

    calls = 0  # forwards that ran FP8, which a run asserts is nonzero so a silent fallback cannot pass as FP8

    def forward(self, x):
        if not (self.training and torch.is_grad_enabled()):
            return super().forward(x)
        flat = x.reshape(-1, self.in_features).to(torch.bfloat16)
        y = _Fp8Matmul.apply(flat, self.weight.to(torch.bfloat16))
        if self.bias is not None:
            y = y + self.bias.to(y.dtype)
        Fp8Linear.calls += 1
        return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)


def selftest(device: torch.device) -> float:
    linear = nn.Linear(MIN_FEATURES, 4096, bias=False, device=device, dtype=torch.bfloat16)
    x = torch.randn(37, MIN_FEATURES, device=device, dtype=torch.bfloat16)
    expected = linear(x).float()
    linear.__class__ = Fp8Linear
    error = ((linear(x).float() - expected).norm() / expected.norm()).item()
    if error > 0.05:  # round-to-nearest e4m3 rows give 3.7%; a truncating or mis-carried cast gives 7% and up
        raise RuntimeError(f"FP8 matmul self-test off by {error:.3f} against bf16.")
    return error


def _is_eligible(name: str, module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and "forward" not in vars(module)  # TP installs its transform there, which a retype cannot reach
        and type(module.weight) is nn.Parameter  # a TP or FSDP2 DTensor weight is not
        and not _KEPT_BF16.search(name)
        and min(module.in_features, module.out_features) >= MIN_FEATURES
        and module.in_features % 16 == module.out_features % 16 == 0  # ``_scaled_mm``'s K and N granularity
    )


def apply_fp8_linear(model: nn.Module) -> list[str]:
    """Retype the eligible linears in place, before FSDP2 wraps them; the names converted. Without FP8 tensor cores it
    converts nothing and says so; a model with no eligible linear raises."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):  # first FP8 tensor cores
        logger.warning("HALO_FP8_LINEAR is set, but this GPU has no FP8 tensor cores: linears stay bf16.")
        return []
    selftest(torch.device("cuda", torch.cuda.current_device()))
    eligible = [(name, module) for name, module in model.named_modules() if _is_eligible(name, module)]
    if not eligible:
        raise RuntimeError(f"HALO_FP8_LINEAR is set, but no nn.Linear has both dimensions >= {MIN_FEATURES}.")
    for _, module in eligible:
        module.__class__ = Fp8Linear
    return [name for name, _ in eligible]
