"""Parity and dispatch unit tests for batched Inkling 2 relative FlexAttention."""

from __future__ import annotations

import pytest
import torch

from halo.models.attention import inkling2_relative_flex as irf

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("sliding_window", [128, None], ids=["sliding", "full"])
def test_batched_inkling2_relative_flex_matches_rowwise_bit_exact(monkeypatch, sliding_window):
    torch.manual_seed(11)
    batch, heads, kv_heads, seq, dim, extent = 4, 8, 2, 256, 128, 64
    scale = dim**-0.5
    q0 = torch.randn(batch, heads, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    k0 = torch.randn(batch, kv_heads, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    v0 = torch.randn(batch, kv_heads, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    pb0 = (torch.randn(batch, seq, heads, extent, device="cuda", dtype=torch.bfloat16) * 0.05).transpose(1, 2)
    sinks0 = torch.randn(batch, heads, seq, 1, device="cuda", dtype=torch.bfloat16) * 0.1
    pos = torch.arange(seq, device="cuda").unsqueeze(0)
    g0 = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16) * 0.1

    monkeypatch.setenv("HALO_INKLING_BATCHED_FLEX", "0")
    qa, ka, va, pba, sa = [t.clone().requires_grad_(True) for t in (q0, k0, v0, pb0, sinks0)]
    oa, _ = irf.inkling2_relative_flex_attention(
        None, qa, ka, va, None, scale, sliding_window=sliding_window, position_bias=pba, sinks=sa, position_ids=pos
    )
    oa.backward(g0)

    monkeypatch.setenv("HALO_INKLING_BATCHED_FLEX", "1")
    qb, kb, vb, pbb, sb = [t.clone().requires_grad_(True) for t in (q0, k0, v0, pb0, sinks0)]
    ob, _ = irf.inkling2_relative_flex_attention(
        None, qb, kb, vb, None, scale, sliding_window=sliding_window, position_bias=pbb, sinks=sb, position_ids=pos
    )
    ob.backward(g0)

    assert (oa.float() - ob.float()).abs().max().item() == 0.0
    assert (qa.grad.float() - qb.grad.float()).abs().max().item() < 1e-5
    assert (ka.grad.float() - kb.grad.float()).abs().max().item() < 1e-5
    assert (va.grad.float() - vb.grad.float()).abs().max().item() < 1e-5
    assert (pba.grad.float() - pbb.grad.float()).abs().max().item() < 1e-5
    assert (sa.grad.float() - sb.grad.float()).abs().max().item() < 1e-5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
