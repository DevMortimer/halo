#!/usr/bin/env python
"""``HALO_FP8_LINEAR``'s layer on a GPU with FP8 tensor cores: it quantizes each row alone, so a row split leaves the
quantized operands untouched; its forward stays near bf16's and its backward is bf16's; the retype skips what must stay
bf16 and counts the forwards that ran FP8."""

import torch
import torch.nn as nn

from halo.kernels.lowp.fp8_linear import MIN_FEATURES, Fp8Linear, apply_fp8_linear, quantize_rows, selftest
from tests.common.harness import gpu_test_main

ROWS, OUT = 96, 4096


def _relative(a, b) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _named_stack() -> nn.Module:
    big = {"device": "meta", "dtype": torch.bfloat16}
    return nn.ModuleDict(
        {
            "embed_tokens": nn.Linear(MIN_FEATURES, MIN_FEATURES, **big),
            "lm_head": nn.Linear(MIN_FEATURES, MIN_FEATURES, **big),
            "gate": nn.Linear(MIN_FEATURES, MIN_FEATURES, **big),
            "gate_proj": nn.Linear(MIN_FEATURES, OUT, **big),
            "k_proj": nn.Linear(MIN_FEATURES, MIN_FEATURES // 2, **big),
        }
    )


@gpu_test_main(prefix="fp8_linear")
def run(ctx):
    torch.manual_seed(0)
    device, dtype = ctx.device, torch.bfloat16
    x = torch.randn(ROWS, MIN_FEATURES, device=device, dtype=dtype)
    upstream = torch.randn(ROWS, OUT, device=device, dtype=dtype)
    reference = nn.Linear(MIN_FEATURES, OUT, bias=False, device=device, dtype=dtype)
    layer = nn.Linear(MIN_FEATURES, OUT, bias=False, device=device, dtype=dtype)
    layer.load_state_dict(reference.state_dict())
    layer.__class__ = Fp8Linear
    calls_before = Fp8Linear.calls

    x_ref = x.clone().requires_grad_()
    x_fp8 = x.clone().requires_grad_()
    expected = reference(x_ref)
    expected.backward(upstream)
    out = layer(x_fp8)
    out.backward(upstream)
    half = layer(x[: ROWS // 2])

    stack = _named_stack()
    converted = apply_fp8_linear(stack)
    full_q, full_scale = quantize_rows(x)
    half_q, half_scale = quantize_rows(x[: ROWS // 2])
    return {
        "checks": {
            "selftest_passes": selftest(device) < 0.05,
            "row_split_leaves_quantized_rows_bitwise": torch.equal(
                full_q[: ROWS // 2].view(torch.uint8), half_q.view(torch.uint8)
            )
            and torch.equal(full_scale[: ROWS // 2], half_scale),
            "forward_near_bf16": _relative(out, expected) < 0.08,
            "row_split_forward_agrees": _relative(half, out[: ROWS // 2]) < 2e-3,
            "dgrad_is_bf16_matmul": _relative(x_fp8.grad, x_ref.grad) < 1e-3,
            "wgrad_is_bf16_matmul": _relative(layer.weight.grad, reference.weight.grad) < 1e-3,
            "forwards_counted": Fp8Linear.calls - calls_before == 3,
            "retype_skips_kept_modules": converted == ["gate_proj"] and type(stack["lm_head"]) is nn.Linear,
        }
    }


if __name__ == "__main__":
    run()
