"""Permanent SM90 (9, 0) / 141 GiB active-dispatch gate proving Hopper/Blackwell kernels execute."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt
import triton

import halo.kernels.fp8_linear_sm90 as fp8_mod
import halo.kernels.grouped_mm as gmm_mod
from halo.kernels.fp8_linear_sm90 import (
    Sm90Fp8Linear,
    clear_fp8_cache,
    get_fp8_stats,
    install_sm90_fp8_linears,
    reset_fp8_stats,
)
from halo.kernels.grouped_mm import (
    get_sm90_grouped_mm_stats,
    grouped_mm,
    reset_sm90_grouped_mm_stats,
    use_cached_offs_gmm,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _strict_scaled_mm_shim(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    assert mat_a.is_cuda and mat_b.is_cuda
    assert mat_a.dtype == torch.float8_e4m3fn and mat_b.dtype == torch.float8_e4m3fn
    assert mat_a.is_contiguous() and mat_a.stride(-1) == 1
    assert mat_b.stride(-2) == 1, f"mat_b must be col-major, got stride={mat_b.stride()}"
    assert mat_a.shape[0] % 16 == 0 and mat_a.shape[1] % 16 == 0 and mat_b.shape[1] % 16 == 0
    assert scale_a.dtype == torch.float32 and scale_b.dtype == torch.float32
    assert use_fast_accum is True
    out = (mat_a.float() @ mat_b.float()) * (scale_a * scale_b)
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype or torch.bfloat16)


def _strict_grouped_mm_shim(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None = None):
    assert mat_a.is_cuda and mat_b.is_cuda
    assert offs is not None and offs.dtype == torch.int32 and offs.is_contiguous() and offs.device == mat_a.device
    for t in (mat_a, mat_b):
        s0, s1 = t.stride(-2), t.stride(-1)
        major = s0 if s1 == 1 else (s1 if s0 == 1 else -1)
        assert major > 0 and (major * t.element_size()) % 16 == 0
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    if mat_a.ndim == 2 and mat_b.ndim == 3:
        out = torch.empty((mat_a.shape[0], mat_b.shape[-1]), device=mat_a.device, dtype=mat_a.dtype)
        for e, (s, end) in enumerate(zip(starts, ends, strict=True)):
            if end > s:
                torch.mm(mat_a[s:end], mat_b[e], out=out[s:end])
        return out
    out = torch.zeros((len(ends), mat_a.shape[0], mat_b.shape[1]), device=mat_a.device, dtype=mat_a.dtype)
    for e, (s, end) in enumerate(zip(starts, ends, strict=True)):
        if end > s:
            torch.mm(mat_a[:, s:end], mat_b[s:end, :], out=out[e])
    return out


@cuda
def test_sm90_fp8_linear_fires_full_ft_and_frozen_lora():
    dev = torch.device("cuda", 0)
    clear_fp8_cache()
    reset_fp8_stats()
    fp8_mod._triton_fp8_cap.clear()

    class _ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(256, 256, bias=False, device=dev, dtype=torch.bfloat16)
            self.gate_proj = nn.Linear(256, 512, bias=False, device=dev, dtype=torch.bfloat16)
            self.router = nn.Linear(256, 256, bias=False, device=dev, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(256, 256, bias=False, device=dev, dtype=torch.bfloat16)

        def forward(self, x):
            return self.lm_head(self.router(self.q_proj(x))) + self.gate_proj(x).sum() * 0.0

    block = _ToyBlock()
    installed = install_sm90_fp8_linears(block)
    assert installed == 2
    assert isinstance(block.q_proj, Sm90Fp8Linear)
    assert isinstance(block.gate_proj, Sm90Fp8Linear)
    assert not isinstance(block.router, Sm90Fp8Linear)
    assert not isinstance(block.lm_head, Sm90Fp8Linear)

    real_target = triton.runtime.driver.active.get_current_target()
    h200_props = SimpleNamespace(total_memory=141 * 2**30)
    with (
        patch.object(torch.cuda, "get_device_capability", new=lambda *_a, **_kw: (9, 0)),
        patch.object(torch.cuda, "get_device_properties", new=lambda *_a, **_kw: h200_props),
        patch.object(triton.runtime.driver.active, "get_current_target", new=lambda *_a, **_kw: real_target),
        patch.object(torch, "_scaled_mm", new=_strict_scaled_mm_shim),
    ):
        x = torch.randn(32, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.no_grad():
            y_no_grad = block.q_proj(x)
        assert y_no_grad.shape == (32, 256)
        y = block(x)
        y.sum().backward()
        stats_ft = get_fp8_stats()
        assert stats_ft["fwd"] == 3 and stats_ft["bwd_dx"] == 2 and stats_ft["dynamic_w_quants"] == 3
        assert block.q_proj.weight.grad is not None and torch.isfinite(block.q_proj.weight.grad).all()

        block.q_proj.weight.requires_grad_(False)
        reset_fp8_stats()
        for _ in range(3):
            xf = torch.randn(32, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
            block.q_proj(xf).sum().backward()
        stats_lora = get_fp8_stats()
        assert stats_lora["fwd"] == 3 and stats_lora["bwd_dx"] == 3
        assert stats_lora["frozen_misses"] == 1 and stats_lora["frozen_hits"] == 2
        assert stats_lora["dynamic_w_quants"] == 0


@cuda
@pytest.mark.parametrize("use_reentrant", [True, False])
@pytest.mark.parametrize("trainable_weight", [True, False])
def test_sm90_fp8_checkpoint_recompute_scales_bit_identical(use_reentrant: bool, trainable_weight: bool):
    dev = torch.device("cuda", 0)
    clear_fp8_cache()
    reset_fp8_stats()
    fp8_mod._triton_fp8_cap.clear()

    layer = nn.Linear(256, 256, bias=False, device=dev, dtype=torch.bfloat16)
    layer.weight.requires_grad_(trainable_weight)
    assert install_sm90_fp8_linears(layer) == 1
    assert isinstance(layer, Sm90Fp8Linear)

    recorded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _recording_scaled_mm(
        mat_a,
        mat_b,
        *,
        scale_a,
        scale_b,
        bias=None,
        scale_result=None,
        out_dtype=None,
        use_fast_accum=False,
    ):
        out = _strict_scaled_mm_shim(
            mat_a,
            mat_b,
            scale_a=scale_a,
            scale_b=scale_b,
            bias=bias,
            scale_result=scale_result,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
        )
        recorded.append(
            (
                scale_a.detach().clone(),
                scale_b.detach().clone(),
                mat_a.detach().clone(),
                mat_b.detach().clone(),
                out.detach().clone(),
            )
        )
        return out

    h200_props = SimpleNamespace(total_memory=141 * 2**30)
    with (
        patch.object(torch.cuda, "get_device_capability", new=lambda *_a, **_kw: (9, 0)),
        patch.object(torch.cuda, "get_device_properties", new=lambda *_a, **_kw: h200_props),
        patch.object(torch, "_scaled_mm", new=_recording_scaled_mm),
    ):
        x = torch.randn(32, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        y = ckpt.checkpoint(layer, x, use_reentrant=use_reentrant)
        y.backward(torch.randn_like(y))

    assert len(recorded) == 3, f"expected fwd1 + recompute + bwd_dx, got {len(recorded)}"
    fwd1_sa, fwd1_sb, fwd1_a, fwd1_b, fwd1_out = recorded[0]
    rec_sa, rec_sb, rec_a, rec_b, rec_out = recorded[1]
    assert torch.equal(fwd1_sa, rec_sa), "FP8 input scale drifted between forward and checkpoint recompute"
    assert torch.equal(fwd1_sb, rec_sb), "FP8 weight scale drifted between forward and checkpoint recompute"
    assert torch.equal(fwd1_a.view(torch.uint8), rec_a.view(torch.uint8)), "FP8 quantized input drifted on recompute"
    assert torch.equal(fwd1_b.view(torch.uint8), rec_b.view(torch.uint8)), "FP8 quantized weight drifted on recompute"
    assert torch.equal(fwd1_out, rec_out), "FP8 forward output drifted on checkpoint recompute"
    assert x.grad is not None and torch.isfinite(x.grad).all()
    if trainable_weight:
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    else:
        assert layer.weight.grad is None


@cuda
def test_sm90_grouped_mm_zero_sync_native_dispatch():
    dev = torch.device("cuda", 0)
    gmm_mod._cached_offs_cap.clear()
    reset_sm90_grouped_mm_stats()
    with (
        patch.object(torch.cuda, "get_device_capability", new=lambda *_a, **_kw: (9, 0)),
        patch.object(torch.nn.functional, "grouped_mm", new=_strict_grouped_mm_shim),
    ):
        assert use_cached_offs_gmm(dev) is False
        a = torch.randn(32, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(4, 64, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        offs = torch.tensor([8, 16, 24, 32], device=dev, dtype=torch.int32)
        y = grouped_mm(a, b, offs=offs)
        g = torch.randn_like(y)
        y.backward(g)
        stats = get_sm90_grouped_mm_stats()
        assert stats["native_fwd"] == 1
        assert stats["native_bwd_da"] == 1
        assert stats["native_bwd_db"] == 1
        assert stats["offs_conversions"] == 0
        assert stats["layout_copies"] == 0
        assert stats["broadcast_grad_copies"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

