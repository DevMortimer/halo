"""Tests for GptOss fused Triton attention-sink rescale and chunked FLCE."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels.gpt_oss_flce import (
    _FLCE_MAX_LOGIT_BYTES_LARGE,
    _FLCE_TARGET_LOGIT_BYTES,
    _flce_chunk_size,
    _flce_logit_budget_bytes,
    gpt_oss_fused_lm_loss,
)
from halo.kernels.gpt_oss_sink_rescale import fused_sink_rescale, fused_sink_rescale_enabled
from halo.models.attention.gpt_oss_sinks import _rescale


def _ref_rescale(out: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor, head_dim: int):
    sink_r = sink.float().reshape([-1 if d == head_dim else 1 for d in range(lse.dim())])
    gate = torch.sigmoid(lse - sink_r)
    out_r = (out * gate.movedim(head_dim, -1).unsqueeze(-1)).to(out.dtype)
    return out_r, torch.logaddexp(lse, sink_r)


def test_gpt_oss_sink_rescale_env_toggle(monkeypatch):
    monkeypatch.delenv("HALO_GPT_OSS_FUSED_SINK_RESCALE", raising=False)
    assert fused_sink_rescale_enabled() is True
    monkeypatch.setenv("HALO_GPT_OSS_FUSED_SINK_RESCALE", "0")
    assert fused_sink_rescale_enabled() is False


def test_gpt_oss_sink_rescale_cpu_parity():
    torch.manual_seed(0)
    out = torch.randn(2, 16, 8, 64, requires_grad=True)
    lse = torch.randn(2, 8, 16, requires_grad=True)
    sink = torch.randn(8, requires_grad=True)
    o_ref, l_ref = _ref_rescale(out, lse, sink, head_dim=1)
    o_got, l_got = _rescale(out, lse, sink, head_dim=1)
    assert torch.allclose(o_got, o_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(l_got, l_ref, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("head_dim", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_dlse", [True, False])
def test_gpt_oss_sink_rescale_cuda_parity(head_dim, dtype, with_dlse):
    torch.manual_seed(13)
    device = torch.device("cuda")
    if head_dim == 0:
        out0 = torch.randn(513, 16, 64, device=device, dtype=dtype)
        lse0 = torch.randn(16, 513, device=device, dtype=torch.float32)
    else:
        out0 = torch.randn(3, 129, 16, 64, device=device, dtype=dtype)
        lse0 = torch.randn(3, 16, 129, device=device, dtype=torch.float32)
    sink0 = torch.randn(16, device=device, dtype=torch.float32)
    dout = torch.randn_like(out0)
    dlse = torch.randn_like(lse0) if with_dlse else None

    o_r, l_r, s_r = out0.clone().requires_grad_(True), lse0.clone().requires_grad_(True), sink0.clone().requires_grad_(True)
    yo_r, yl_r = _ref_rescale(o_r, l_r, s_r, head_dim=head_dim)
    loss_r = (yo_r.float() * dout.float()).sum() + ((yl_r * dlse).sum() if with_dlse else 0.0)
    loss_r.backward()

    o_t, l_t, s_t = out0.clone().requires_grad_(True), lse0.clone().requires_grad_(True), sink0.clone().requires_grad_(True)
    yo_t, yl_t = fused_sink_rescale(o_t, l_t, s_t, head_dim=head_dim)
    loss_t = (yo_t.float() * dout.float()).sum() + ((yl_t * dlse).sum() if with_dlse else 0.0)
    loss_t.backward()

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(yo_t, yo_r, atol=tol, rtol=tol)
    assert torch.allclose(yl_t, yl_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(o_t.grad, o_r.grad, atol=tol, rtol=tol)
    assert torch.allclose(l_t.grad, l_r.grad, atol=tol * 2, rtol=tol * 2)
    assert torch.allclose(s_t.grad, s_r.grad, atol=tol * 4, rtol=tol * 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpt_oss_chunked_flce_cuda_parity(dtype):
    torch.manual_seed(21)
    device = torch.device("cuda")
    batch, seq_len, hidden_dim, vocab = 2, 64, 128, 4096
    h0 = torch.randn(batch, seq_len, hidden_dim, device=device, dtype=dtype) * 0.5
    head_ref = nn.Linear(hidden_dim, vocab, bias=False, device=device, dtype=dtype)
    head_tr = nn.Linear(hidden_dim, vocab, bias=False, device=device, dtype=dtype)
    head_tr.weight.data.copy_(head_ref.weight.data)

    labels = torch.randint(0, vocab, (batch, seq_len), device=device)
    labels[:, :8] = -100

    h_ref = h0.clone().requires_grad_(True)
    logits = head_ref(h_ref)
    loss_ref = F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab).float(), labels[:, 1:].reshape(-1), ignore_index=-100)
    loss_ref.backward()

    h_tr = h0.clone().requires_grad_(True)
    loss_tr, acc, _ = gpt_oss_fused_lm_loss(
        head_tr,
        h_tr,
        labels=labels,
        shift_labels=None,
        num_items_in_batch=None,
        ignore_index=-100,
        return_token_accuracy=True,
        return_predicted_tokens=False,
    )
    loss_tr.backward()

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(loss_tr.float(), loss_ref.float(), atol=tol, rtol=tol)
    assert acc is not None and 0.0 <= float(acc.item()) <= 1.0
    assert torch.allclose(h_tr.grad, h_ref.grad, atol=tol, rtol=tol)
    assert torch.allclose(head_tr.weight.grad, head_ref.weight.grad, atol=tol * 2, rtol=tol * 2)


def test_liger_applier_wires_fast_gpt_oss_lce_forward():
    script = """
import liger_kernel.transformers.monkey_patch as mp
from transformers.models.gpt_oss import modeling_gpt_oss
from halo.model_loading.liger.dispatch import _TOOLKIT_LIGER_APPLIERS

applier = _TOOLKIT_LIGER_APPLIERS["gpt_oss"]
applier(cross_entropy=False, fused_linear_cross_entropy=True, rms_norm=True)
fwd = modeling_gpt_oss.GptOssForCausalLM.forward
assert fwd.__name__ == "fast_gpt_oss_lce_forward", f"expected fast_gpt_oss_lce_forward, got {fwd!r}"
assert getattr(fwd, "_halo_gptoss_fast_flce", False) is True
assert mp.gpt_oss_lce_forward is fwd

applier(cross_entropy=False, fused_linear_cross_entropy=True, rms_norm=True)
assert modeling_gpt_oss.GptOssForCausalLM.forward is fwd
assert mp.gpt_oss_lce_forward is fwd
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_flce_vram_aware_chunk_sizing_and_oom_floor():
    class _FakeProps:
        def __init__(self, total_memory: int):
            self.total_memory = total_memory

    cuda_dev = torch.device("cuda", 0)
    # 141 GiB H200 with 90 GiB allocated -> 4 GiB logit budget -> 8192 active rows fit in 1 single chunk.
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties", return_value=_FakeProps(141 * 1024**3)),
        patch("torch.cuda.memory_allocated", return_value=90 * 1024**3),
    ):
        assert _flce_logit_budget_bytes(cuda_dev) == _FLCE_MAX_LOGIT_BYTES_LARGE
        assert _flce_chunk_size(8192, 201088, 2, device=cuda_dev) == 8192
        assert _flce_chunk_size(12288, 201088, 2, device=cuda_dev) == 6144

    # Tight VRAM on 8 GiB GPU -> floors at 256 MiB (640 rows at V=201088 bf16) for OOM rescue.
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties", return_value=_FakeProps(8 * 1024**3)),
        patch("torch.cuda.memory_allocated", return_value=6 * 1024**3),
    ):
        assert _flce_logit_budget_bytes(cuda_dev) == _FLCE_TARGET_LOGIT_BYTES
        assert _flce_chunk_size(4096, 201088, 2, device=cuda_dev) == 640


def test_gpt_oss_ep_layer_disables_weight_commuting_bias_fusion():
    dummy = EPGptOssMoELayer.__new__(EPGptOssMoELayer)
    assert dummy._supports_fused_bias_weighted_ffn() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
