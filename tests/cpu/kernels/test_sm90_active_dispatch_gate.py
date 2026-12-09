"""Permanent SM90 (9, 0) / 141 GiB active-dispatch, memory-lifecycle, FSDP2, and parity gate."""

from __future__ import annotations

import gc
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt
import triton

import halo.kernels.fp8_linear_sm90 as fp8_mod
from halo.kernels.fp8_linear_sm90 import (
    Sm90Fp8Linear,
    can_use_sm90_fp8_linear,
    clear_fp8_cache,
    fp8_mm_bwd_dx,
    fp8_mm_fwd,
    get_fp8_stats,
    get_frozen_weight_fp8,
    install_sm90_fp8_linears,
    reset_fp8_stats,
    sm90_fp8_linear,
)


def _live_fp8_cache_bytes() -> int:
    fn = getattr(fp8_mod, "get_fp8_cache_bytes", None)
    if fn is not None:
        return int(fn())
    return int(sum(getattr(fp8_mod, "_frozen_cache_bytes", {}).values()))
from halo.kernels.grouped_mm import (
    get_sm90_grouped_mm_stats,
    grouped_mm,
    reset_sm90_grouped_mm_stats,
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
def test_sm90_fp8_module_eligibility_and_mamba_skip():
    dev = torch.device("cuda", 0)

    class _Mixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16)
            self.out_proj = nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16)

    class _ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(1024, 1536, bias=False, device=dev, dtype=torch.bfloat16)
            self.small_proj = nn.Linear(256, 256, bias=False, device=dev, dtype=torch.bfloat16)
            self.router = nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16)
            self.mixer = _Mixer()

    block = _ToyBlock()
    installed = install_sm90_fp8_linears(block)
    assert installed == 2
    assert isinstance(block.q_proj, Sm90Fp8Linear)
    assert isinstance(block.up_proj, Sm90Fp8Linear)
    assert not isinstance(block.small_proj, Sm90Fp8Linear)
    assert not isinstance(block.router, Sm90Fp8Linear)
    assert not isinstance(block.lm_head, Sm90Fp8Linear)
    assert not isinstance(block.mixer.in_proj, Sm90Fp8Linear)
    assert not isinstance(block.mixer.out_proj, Sm90Fp8Linear)


@cuda
def test_sm90_fp8_small_m_and_full_ft_threshold_gating(monkeypatch):
    dev = torch.device("cuda", 0)
    clear_fp8_cache()
    reset_fp8_stats()
    real_target = triton.runtime.driver.active.get_current_target()
    h200_props = SimpleNamespace(total_memory=141 * 2**30)
    with (
        patch.object(torch.cuda, "get_device_capability", new=lambda *_a, **_kw: (9, 0)),
        patch.object(torch.cuda, "get_device_properties", new=lambda *_a, **_kw: h200_props),
        patch.object(triton.runtime.driver.active, "get_current_target", new=lambda *_a, **_kw: real_target),
        patch.object(torch, "_scaled_mm", new=_strict_scaled_mm_shim),
    ):
        w_ft = nn.Parameter(torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16), requires_grad=True)
        w_frozen = nn.Parameter(torch.randn(1024, 512, device=dev, dtype=torch.bfloat16), requires_grad=False)

        # Small M=1024 falls back to BF16 for both Full-FT and frozen LoRA base weights.
        x_small = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        sm90_fp8_linear(x_small, w_ft).sum().backward()
        assert get_fp8_stats()["fwd"] == 0 and get_fp8_stats()["bf16_fallbacks"] >= 1

        # M=2048 fires for frozen non-square LoRA base weights (both fwd and bwd_dx), but NOT Full-FT.
        x_med_ft = torch.randn(2048, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        assert not can_use_sm90_fp8_linear(x_med_ft, w_ft)
        x_med_lora = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
        assert can_use_sm90_fp8_linear(x_med_lora, w_frozen)
        go_med_lora = torch.randn(2048, 1024, device=dev, dtype=torch.bfloat16)
        assert can_use_sm90_fp8_linear(go_med_lora, w_frozen, bwd_dx=True)
        y_lora = sm90_fp8_linear(x_med_lora, w_frozen)
        y_lora.backward(go_med_lora)
        assert get_fp8_stats()["fwd"] == 1 and get_fp8_stats()["bwd_dx"] == 1

        # Non-square fused_lora bwd_dx path also works cleanly.
        out_f, _, _, _ = fp8_mm_fwd(x_med_lora.detach(), w_frozen)
        dx_f = fp8_mm_bwd_dx(go_med_lora, *get_frozen_weight_fp8(w_frozen))
        assert out_f.shape == (2048, 1024) and dx_f.shape == (2048, 512)

        # Large compute-bound M=4096, K=1024, N=1024 fires Full-FT FP8 fwd + bwd_dx + BF16 dw.
        reset_fp8_stats()
        x_big = torch.randn(4096, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w_ft.grad = None
        y_big = sm90_fp8_linear(x_big, w_ft)
        y_big.sum().backward()
        st = get_fp8_stats()
        assert st["fwd"] == 1 and st["bwd_dx"] == 1
        assert x_big.grad is not None and w_ft.grad is not None
        assert torch.isfinite(x_big.grad).all() and torch.isfinite(w_ft.grad).all()

        # Env kill-switch disables FP8 immediately.
        monkeypatch.setenv("HALO_SM90_FP8_LINEAR", "0")
        assert not can_use_sm90_fp8_linear(x_big, w_ft)
        assert not can_use_sm90_fp8_linear(x_med_lora, w_frozen)
        assert _live_fp8_cache_bytes() == 0


@cuda
def test_sm90_fp8_ephemeral_zero_leak_and_fsdp2_reshard_safety():
    dev = torch.device("cuda", 0)
    clear_fp8_cache()
    reset_fp8_stats()
    h200_props = SimpleNamespace(total_memory=141 * 2**30)
    with (
        patch.object(torch.cuda, "get_device_capability", new=lambda *_a, **_kw: (9, 0)),
        patch.object(torch.cuda, "get_device_properties", new=lambda *_a, **_kw: h200_props),
        patch.object(torch, "_scaled_mm", new=_strict_scaled_mm_shim),
    ):
        # Simulate FSDP2 unshard -> forward -> reshard (storage resized to 0) -> reuse storage for layer B
        # -> re-unshard layer A for backward -> reshard, asserting 0 leaked bytes and zero stale aliasing.
        torch.manual_seed(7)
        w_a_master = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16) * 0.05
        w_b_master = -w_a_master.clone()
        x = torch.randn(2048, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)

        # Warm up allocator and record baseline memory.
        _ = sm90_fp8_linear(x.detach(), w_a_master)
        gc.collect()
        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated(dev)

        # FSDP2 unshard/reshard cycle with same storage buffer overwritten between layers.
        shared_buf = w_a_master.clone()
        y_a = sm90_fp8_linear(x.detach(), shared_buf)
        shared_buf.copy_(w_b_master)
        y_b = sm90_fp8_linear(x.detach(), shared_buf)
        assert torch.allclose(y_a, -y_b, rtol=1e-2, atol=1e-2), "stale FP8 cache returned wrong layer weight"

        # Resharded zero-storage FSDP2 parameter must cleanly fail the FP8 gate.
        empty_param = torch.empty((1024, 1024), device=dev, dtype=torch.bfloat16)
        empty_param.untyped_storage().resize_(0)
        assert not can_use_sm90_fp8_linear(x.detach(), empty_param)

        # Full FSDP2 unshard -> forward -> reshard (0 bytes) -> re-unshard -> backward -> reshard lifecycle.
        class _MockFSDP2Linear(nn.Module):
            def __init__(self, master: torch.Tensor):
                super().__init__()
                self.master = master
                self.param = nn.Parameter(torch.empty_like(master), requires_grad=False)
                self.reshard()

            def unshard(self):
                self.param.data.untyped_storage().resize_(self.master.untyped_storage().size())
                self.param.data.copy_(self.master)

            def reshard(self):
                self.param.data.untyped_storage().resize_(0)

        fsdp_mod = _MockFSDP2Linear(w_a_master)
        assert not can_use_sm90_fp8_linear(x.detach(), fsdp_mod.param)
        fsdp_x = torch.randn(2048, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
        fsdp_mod.unshard()
        fsdp_y = sm90_fp8_linear(fsdp_x, fsdp_mod.param)
        fsdp_mod.reshard()
        assert fsdp_mod.param.untyped_storage().size() == 0
        fsdp_mod.unshard()
        fsdp_y.sum().backward()
        fsdp_mod.reshard()
        assert fsdp_x.grad is not None and torch.isfinite(fsdp_x.grad).all()
        assert _live_fp8_cache_bytes() == 0
        del fsdp_mod, fsdp_x, fsdp_y

        # Run full forward + backward across 8 frozen layers and verify 0 leaked bytes afterward.
        layers = [nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16) for _ in range(8)]
        for lyr in layers:
            lyr.weight.requires_grad_(False)
            install_sm90_fp8_linears(lyr)
        del lyr
        gc.collect()
        torch.cuda.synchronize()
        before_step = torch.cuda.memory_allocated(dev)

        def _run_step():
            h = torch.randn(2048, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
            for mod in layers:
                h = ckpt.checkpoint(mod, h, use_reentrant=False)
            h.sum().backward()

        _run_step()
        gc.collect()
        torch.cuda.synchronize()
        after_step = torch.cuda.memory_allocated(dev)
        assert _live_fp8_cache_bytes() == 0
        assert after_step <= before_step, f"leaked {after_step - before_step} bytes across step"
        del y_a, y_b, shared_buf, empty_param, layers
        gc.collect()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(dev) <= base_alloc


@cuda
def test_sm90_fp8_loss_parity_and_lt_sm90_native_guard():
    dev = torch.device("cuda", 0)
    clear_fp8_cache()
    reset_fp8_stats()

    # On real < SM89 hardware (e.g., SM86 RTX 3060 Ti), FP8 stays cleanly disabled without patching.
    if torch.cuda.get_device_capability(dev) < (8, 9):
        x_nat = torch.randn(4096, 1024, device=dev, dtype=torch.bfloat16)
        w_nat = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16)
        assert not can_use_sm90_fp8_linear(x_nat, w_nat)
        y_nat = sm90_fp8_linear(x_nat, w_nat)
        assert torch.equal(y_nat, F.linear(x_nat, w_nat))
        assert get_fp8_stats()["fwd"] == 0

    # Under SM90 mock, verify < 0.2% loss parity against BF16 reference on MSE/CE-style objective.
    h200_props = SimpleNamespace(total_memory=141 * 2**30)
    with (
        patch.object(torch.cuda, "get_device_capability", new=lambda *_a, **_kw: (9, 0)),
        patch.object(torch.cuda, "get_device_properties", new=lambda *_a, **_kw: h200_props),
        patch.object(torch, "_scaled_mm", new=_strict_scaled_mm_shim),
    ):
        torch.manual_seed(42)
        x = torch.randn(4096, 1024, device=dev, dtype=torch.bfloat16) * 0.5
        w = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16) * (1.0 / 32.0)
        target = torch.randn(4096, 1024, device=dev, dtype=torch.bfloat16) * 0.5
        ref_out = F.linear(x, w)
        fp8_out = sm90_fp8_linear(x, w)
        ref_loss = F.mse_loss(ref_out.float(), target.float()).item()
        fp8_loss = F.mse_loss(fp8_out.float(), target.float()).item()
        rel_err = abs(fp8_loss - ref_loss) / max(abs(ref_loss), 1e-8)
        assert rel_err < 0.002, f"FP8 loss drift {rel_err:.4%} exceeded 0.2% parity bound"


@cuda
@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize("trainable_weight", [False, True])
def test_sm90_fp8_checkpoint_recompute_scales_are_deterministic(use_reentrant: bool, trainable_weight: bool):
    dev = torch.device("cuda", 0)
    clear_fp8_cache()
    reset_fp8_stats()
    fp8_mod._triton_fp8_cap.clear()

    layer = nn.Linear(1024, 1024, bias=False, device=dev, dtype=torch.bfloat16)
    layer.weight.requires_grad_(trainable_weight)
    assert install_sm90_fp8_linears(layer) == 1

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
        x = torch.randn(4096, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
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
    assert _live_fp8_cache_bytes() == 0


@cuda
def test_sm90_grouped_mm_zero_sync_native_dispatch():
    dev = torch.device("cuda", 0)
    reset_sm90_grouped_mm_stats()
    with patch.object(torch.nn.functional, "grouped_mm", new=_strict_grouped_mm_shim):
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
