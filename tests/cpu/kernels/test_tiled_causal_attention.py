"""Parity and dispatch unit tests for Q-tiled causal wide-head global attention."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from halo.kernels.tiled_causal_attention import tiled_causal_global_attention, warm_tiled_causal_attention_kernels
from halo.models.attention import sdpa_flex_sliding as sfs

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_tiled_causal_global_attention_matches_matmul_global_fwd_and_bwd():
    torch.manual_seed(7)
    batch, heads, kv_heads, seq, dim = 2, 8, 2, 320, 512
    scale = dim**-0.5
    q0 = torch.randn(batch, heads, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    k0 = torch.randn(batch, kv_heads, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    v0 = torch.randn(batch, kv_heads, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    g0 = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16) * 0.1

    qa, ka, va = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    oa = sfs._matmul_global_attention(qa, ka, va, None, scale, True)
    oa.backward(g0)

    qb, kb, vb = [t.clone().requires_grad_(True) for t in (q0, k0, v0)]
    warm_tiled_causal_attention_kernels(dtype=torch.bfloat16, device=q0.device)
    ob = tiled_causal_global_attention(qb, kb, vb, scale)
    ob.backward(g0)

    assert (oa.float() - ob.float()).abs().max().item() < 2e-3
    assert (qa.grad.float() - qb.grad.float()).abs().max().item() < 2e-3
    assert (ka.grad.float() - kb.grad.float()).abs().max().item() < 2e-3
    assert (va.grad.float() - vb.grad.float()).abs().max().item() < 5e-3


@cuda
def test_flex_sliding_routes_wide_head_past_budget_to_tiled_causal(monkeypatch):
    monkeypatch.setattr(sfs, "MATMUL_GLOBAL_BUDGET_BYTES", 1)
    called = []
    orig = sfs.tiled_causal_global_attention

    def spy(q, k, v, scale):
        called.append(tuple(q.shape))
        return orig(q, k, v, scale)

    monkeypatch.setattr(sfs, "tiled_causal_global_attention", spy)
    mod = SimpleNamespace(is_causal=True, num_key_value_groups=2)
    q = torch.randn(1, 4, 128, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, 2, 128, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, 2, 128, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    out, _ = sfs.flex_sliding_attention(mod, q, k, v, None, scaling=512**-0.5, is_causal=True)
    assert called == [(1, 4, 128, 512)]
    assert out.shape == (1, 128, 4, 512)

    # Disabling via env var falls back cleanly to stock SDPA.
    called.clear()
    monkeypatch.setenv("HALO_TILED_GLOBAL_ATTENTION", "0")
    out_off, _ = sfs.flex_sliding_attention(mod, q, k, v, None, scaling=512**-0.5, is_causal=True)
    assert called == []
    assert (out.float() - out_off.float()).abs().max().item() < 2e-3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
