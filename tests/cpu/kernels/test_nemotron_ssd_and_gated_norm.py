"""Tests for Nemotron-H fused Triton Mamba-2 SSD chunk scan, IEEE-754 gated group RMSNorm, and ReLU2."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.mamba2_ssd import mamba2_triton_enabled, triton_mamba2_chunk_scan
from halo.kernels.nemotron_fused import (
    fused_gated_group_rmsnorm,
    fused_relu2,
    gated_norm_triton_enabled,
    relu2_triton_enabled,
)
from halo.models.families.nemotron_h import _grouped_chunk_scan


def _ref_gated_group_rmsnorm(
    hidden_states: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    if gate is not None:
        x = x * F.silu(gate.to(torch.float32))
    orig_shape = x.shape
    grouped = x.view(*orig_shape[:-1], -1, group_size)
    var = grouped.pow(2).mean(-1, keepdim=True)
    y_hat = (grouped * torch.rsqrt(var + eps)).view(orig_shape).to(input_dtype)
    return weight * y_hat


def test_nemotron_env_toggles(monkeypatch):
    monkeypatch.delenv("HALO_MAMBA2_TRITON", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_GATED_NORM_TRITON", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_RELU2_TRITON", raising=False)
    assert mamba2_triton_enabled() is True
    assert gated_norm_triton_enabled() is True
    assert relu2_triton_enabled() is True

    monkeypatch.setenv("HALO_MAMBA2_TRITON", "0")
    monkeypatch.setenv("HALO_NEMOTRON_GATED_NORM_TRITON", "0")
    monkeypatch.setenv("HALO_NEMOTRON_RELU2_TRITON", "0")
    assert mamba2_triton_enabled() is False
    assert gated_norm_triton_enabled() is False
    assert relu2_triton_enabled() is False


def test_nemotron_gated_group_rmsnorm_and_relu2_cpu_parity():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 64, requires_grad=True)
    gate = torch.randn(2, 16, 64, requires_grad=True)
    w = torch.randn(64, requires_grad=True)

    y_ref = _ref_gated_group_rmsnorm(x, gate, w, group_size=16, eps=1e-5)
    y_out = fused_gated_group_rmsnorm(x, gate, w, group_size=16, eps=1e-5)
    assert torch.allclose(y_out, y_ref, atol=1e-6, rtol=1e-6)

    y_relu2 = fused_relu2(x)
    assert torch.allclose(y_relu2, torch.pow(F.relu(x), 2), atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_gate", [True, False])
def test_nemotron_gated_group_rmsnorm_cuda_parity(dtype, use_gate):
    torch.manual_seed(7)
    device = torch.device("cuda")
    x0 = torch.randn(2, 32, 256, device=device, dtype=dtype)
    g0 = torch.randn(2, 32, 256, device=device, dtype=dtype) if use_gate else None
    w0 = torch.randn(256, device=device, dtype=dtype)
    dy = torch.randn_like(x0)

    x_ref = x0.clone().requires_grad_(True)
    g_ref = g0.clone().requires_grad_(True) if g0 is not None else None
    w_ref = w0.clone().requires_grad_(True)
    y_ref = _ref_gated_group_rmsnorm(x_ref, g_ref, w_ref, group_size=64, eps=1e-5)
    y_ref.backward(dy)

    x_tr = x0.clone().requires_grad_(True)
    g_tr = g0.clone().requires_grad_(True) if g0 is not None else None
    w_tr = w0.clone().requires_grad_(True)
    y_tr = fused_gated_group_rmsnorm(x_tr, g_tr, w_tr, group_size=64, eps=1e-5)
    y_tr.backward(dy)

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(y_tr, y_ref, atol=tol, rtol=tol)
    assert torch.allclose(x_tr.grad, x_ref.grad, atol=tol, rtol=tol)
    assert torch.allclose(w_tr.grad, w_ref.grad, atol=tol * 2, rtol=tol * 2)
    if use_gate:
        assert torch.allclose(g_tr.grad, g_ref.grad, atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nemotron_mamba2_ssd_cuda_parity():
    torch.manual_seed(11)
    device = torch.device("cuda")
    batch, seq_len, n_heads, n_groups, head_dim, state_dim, chunk_size = 2, 128, 8, 2, 32, 32, 64
    x0 = torch.randn(batch, seq_len, n_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.2
    dt0 = torch.randn(batch, seq_len, n_heads, device=device, dtype=torch.float32) * 0.2 - 1.0
    a0 = -torch.rand(n_heads, device=device, dtype=torch.float32) * 1.5 - 0.1
    b0 = torch.randn(batch, seq_len, n_groups, state_dim, device=device, dtype=torch.bfloat16) * 0.2
    c0 = torch.randn(batch, seq_len, n_groups, state_dim, device=device, dtype=torch.bfloat16) * 0.2
    d0 = torch.randn(n_heads, device=device, dtype=torch.float32) * 0.2
    dt_bias0 = torch.randn(n_heads, device=device, dtype=torch.float32) * 0.1
    dy = torch.randn(batch, seq_len, n_heads, head_dim, device=device, dtype=torch.float32) * 0.1

    def clone_req(t):
        return t.clone().detach().requires_grad_(True)

    xr, dtr, ar, br, cr, dr, dbr = map(clone_req, (x0, dt0, a0, b0, c0, d0, dt_bias0))
    y_ref, _ = _grouped_chunk_scan(xr, dtr, ar, br, cr, chunk_size, dr, dbr, None, True, (0.0, float("inf")))
    y_ref.float().backward(dy)

    xt, dtt, at, bt, ct, dt_, dbt = map(clone_req, (x0, dt0, a0, b0, c0, d0, dt_bias0))
    y_tr, _ = triton_mamba2_chunk_scan(
        xt, dtt, at, bt, ct, chunk_size, D=dt_, dt_bias=dbt, dt_softplus=True, dt_limit=(0.0, float("inf"))
    )
    y_tr.float().backward(dy)

    assert torch.allclose(y_tr.float(), y_ref.float(), atol=5e-2, rtol=5e-2)
    for name, g_tr, g_ref in [
        ("dx", xt.grad, xr.grad),
        ("ddt", dtt.grad, dtr.grad),
        ("dA", at.grad, ar.grad),
        ("dB", bt.grad, br.grad),
        ("dC", ct.grad, cr.grad),
        ("dD", dt_.grad, dr.grad),
        ("ddt_bias", dbt.grad, dbr.grad),
    ]:
        cos = F.cosine_similarity(g_tr.float().reshape(-1), g_ref.float().reshape(-1), dim=0).item()
        assert cos > 0.999, f"{name} cosine similarity too low: {cos:.6f}"

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
