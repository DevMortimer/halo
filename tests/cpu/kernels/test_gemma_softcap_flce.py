"""Tests for Gemma 4 register-fused softcapped tanh(z/softcap)*softcap chunked FLCE."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.gemma4_softcap_flce import gemma_softcap_flce_enabled, register_fused_softcap_flce
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.head_transform import HeadTransform


def test_gemma_softcap_flce_env_toggle(monkeypatch):
    monkeypatch.delenv("HALO_SOFTCAP_FLCE", raising=False)
    assert gemma_softcap_flce_enabled() is True
    monkeypatch.setenv("HALO_SOFTCAP_FLCE", "0")
    assert gemma_softcap_flce_enabled() is False


def test_gemma_softcap_flce_cpu_parity():
    torch.manual_seed(0)
    hidden = torch.randn(32, 64, requires_grad=True)
    weight = torch.randn(128, 64, requires_grad=True)
    targets = torch.randint(0, 128, (32,))
    targets[:5] = -100

    loss_got, preds_got = register_fused_softcap_flce(
        hidden, weight, targets, softcap=30.0, reduction="mean", return_predicted_tokens=True
    )
    logits = 30.0 * torch.tanh(F.linear(hidden, weight).float() / 30.0)
    loss_ref = F.cross_entropy(logits, targets, ignore_index=-100, reduction="mean")
    assert torch.allclose(loss_got, loss_ref, atol=1e-6, rtol=1e-6)
    valid = targets != -100
    assert torch.equal(preds_got[valid], logits.argmax(dim=-1)[valid])
    assert (preds_got[~valid] == -1).all()


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_gemma_softcap_flce_one_token_rows_give_zero_loss(device, reduction):
    # A batch of one-token rows leaves no shifted rows; the mean must stay 0 rather than NaN.
    hidden = torch.randn(2, 1, 64, device=device)[:, :-1].requires_grad_(True)
    weight = torch.randn(128, 64, device=device, requires_grad=True)
    targets = torch.zeros(2, 0, dtype=torch.long, device=device)
    loss, preds = register_fused_softcap_flce(
        hidden, weight, targets, softcap=30.0, reduction=reduction, return_predicted_tokens=True
    )
    loss.backward()
    assert float(loss) == 0.0
    assert preds.shape == (0,)
    assert weight.grad is not None and torch.count_nonzero(weight.grad) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("use_bias", [False, True])
def test_gemma_softcap_flce_cuda_parity(dtype, reduction, use_bias):
    torch.manual_seed(31)
    device = torch.device("cuda")
    # Non-power-of-two vocab exercises tail masking across multiple BLOCK_V tiles.
    n_tokens, hidden_dim, vocab = 192, 128, 4099
    h0 = torch.randn(n_tokens, hidden_dim, device=device, dtype=dtype) * 0.6
    w0 = torch.randn(vocab, hidden_dim, device=device, dtype=dtype) * 0.4
    b0 = torch.randn(vocab, device=device, dtype=dtype) * 0.1 if use_bias else None
    targets = torch.randint(0, vocab, (n_tokens,), device=device)
    targets[::9] = -100

    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True) if b0 is not None else None
    raw_logits = F.linear(h_ref, w_ref, b_ref).float()
    capped = 30.0 * torch.tanh(raw_logits / 30.0)
    loss_ref = F.cross_entropy(capped, targets, ignore_index=-100, reduction=reduction)
    loss_ref.backward()

    h_tr = h0.clone().requires_grad_(True)
    w_tr = w0.clone().requires_grad_(True)
    b_tr = b0.clone().requires_grad_(True) if b0 is not None else None
    loss_tr, preds_tr = register_fused_softcap_flce(
        h_tr,
        w_tr,
        targets,
        b_tr,
        softcap=30.0,
        ignore_index=-100,
        reduction=reduction,
        return_predicted_tokens=True,
    )
    loss_tr.backward()

    tol = 2e-4 if dtype == torch.float32 else 3e-2
    assert torch.allclose(loss_tr.float(), loss_ref.float(), atol=tol, rtol=tol)
    valid = targets != -100
    assert (preds_tr[~valid] == -1).all()
    if dtype == torch.float32:
        assert torch.equal(preds_tr[valid], capped.argmax(dim=-1)[valid])
    assert torch.allclose(h_tr.grad, h_ref.grad, atol=tol, rtol=tol)
    assert torch.allclose(w_tr.grad, w_ref.grad, atol=tol * 2, rtol=tol * 2)
    if use_bias:
        assert torch.allclose(b_tr.grad, b_ref.grad, atol=tol * 2, rtol=tol * 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gemma_softcap_flce_fused_head_ce_sum_integration():
    torch.manual_seed(42)
    device = torch.device("cuda")
    head_ref = nn.Linear(64, 512, bias=False, device=device, dtype=torch.bfloat16)
    head_tr = nn.Linear(64, 512, bias=False, device=device, dtype=torch.bfloat16)
    head_tr.weight.data.copy_(head_ref.weight.data)

    h0 = torch.randn(48, 64, device=device, dtype=torch.bfloat16) * 0.5
    targets = torch.randint(0, 512, (48,), device=device)
    targets[:4] = -100
    transform = HeadTransform(softcap=30.0)

    h_ref = h0.clone().requires_grad_(True)
    loss_ref = F.cross_entropy(transform.project(head_ref, h_ref).float(), targets, ignore_index=-100, reduction="sum")
    loss_ref.backward()

    h_tr = h0.clone().requires_grad_(True)
    loss_tr, preds = fused_head_ce_sum(head_tr, transform, h_tr, targets)
    loss_tr.backward()

    assert torch.allclose(loss_tr.float(), loss_ref.float(), atol=3e-2, rtol=3e-2)
    assert preds.shape == targets.shape
    assert torch.allclose(h_tr.grad, h_ref.grad, atol=3e-2, rtol=3e-2)
    assert torch.allclose(head_tr.weight.grad, head_ref.weight.grad, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gemma_softcap_flce_cuda_heavy_ignore_and_denom():
    torch.manual_seed(7)
    device = torch.device("cuda")
    n_tokens, hidden_dim, vocab = 512, 128, 4099
    h0 = torch.randn(n_tokens, hidden_dim, device=device, dtype=torch.bfloat16) * 0.5
    w0 = torch.randn(vocab, hidden_dim, device=device, dtype=torch.bfloat16) * 0.3
    targets = torch.randint(0, vocab, (n_tokens,), device=device)
    targets[:340] = -100  # ~66% prompt/padding masked

    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    logits = F.linear(h_ref, w_ref)
    logits = (torch.tanh(logits / 30.0)) * 30.0
    denom = torch.tensor(344, device=device)
    loss_ref = F.cross_entropy(logits.float(), targets, ignore_index=-100, reduction="sum") / denom.float()
    loss_ref.backward()

    h_tr = h0.clone().requires_grad_(True)
    w_tr = w0.clone().requires_grad_(True)
    loss_tr, preds = register_fused_softcap_flce(
        h_tr, w_tr, targets, softcap=30.0, ignore_index=-100, reduction="sum", denom=denom, return_predicted_tokens=True
    )
    loss_tr.backward()

    assert abs(loss_tr.item() - loss_ref.item()) < 1e-5
    assert (preds[:340] == -1).all()
    assert (h_tr.grad[:340] == 0).all()
    cos_h = F.cosine_similarity(h_tr.grad.float().flatten(), h_ref.grad.float().flatten(), dim=0).item()
    cos_w = F.cosine_similarity(w_tr.grad.float().flatten(), w_ref.grad.float().flatten(), dim=0).item()
    assert cos_h > 0.9999
    assert cos_w > 0.9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gemma_softcap_flce_cuda_all_ignored():
    device = torch.device("cuda")
    h = torch.randn(32, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(256, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.full((32,), -100, device=device, dtype=torch.long)
    loss, preds = register_fused_softcap_flce(h, w, targets, softcap=30.0, return_predicted_tokens=True)
    loss.backward()
    assert loss.item() == 0.0
    assert (preds == -1).all()
    assert (h.grad == 0).all()
    assert (w.grad == 0).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
