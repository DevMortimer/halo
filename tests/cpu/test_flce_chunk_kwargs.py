"""Liger FLCE chunk sizing for small micro-batches."""

import pytest
import torch
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss

from halo.model_loading.liger import cross_entropy as ce

V, H = 151936, 1024
needs_chunk_knob = pytest.mark.skipif(
    not ce._flce_takes_chunk_mem_const(), reason="installed Liger has no chunk_mem_const"
)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@needs_chunk_knob
def test_two_k_token_batch_lifts_the_chunk_from_16_rows_to_the_cap():
    kwargs = ce.flce_chunk_kwargs(2046, H, V)
    assert ce._flce_chunk_rows(2046, H, V, 1) == 16
    assert ce._flce_chunk_rows(2046, H, V, kwargs["chunk_mem_const"]) == ce.flce_chunk_rows_cap()


@needs_chunk_knob
@pytest.mark.parametrize("tokens,hidden", [(16384, 4096), (65536, 1024), (8192, 2048)])
def test_batches_whose_stock_chunk_is_already_large_keep_it(tokens, hidden):
    assert ce._flce_chunk_rows(tokens, hidden, V, 1) >= ce.flce_chunk_rows_cap()
    assert ce.flce_chunk_kwargs(tokens, hidden, V) == {}


@needs_chunk_knob
@pytest.mark.parametrize("tokens", [1, 7, 100, 1023, 2046, 4093])
def test_chunk_never_shrinks_and_never_exceeds_the_cap_unless_stock_does(tokens):
    stock = ce._flce_chunk_rows(tokens, H, V, 1)
    k = ce.flce_chunk_kwargs(tokens, H, V).get("chunk_mem_const", 1)
    rows = ce._flce_chunk_rows(tokens, H, V, k)
    assert rows >= stock and rows <= max(stock, ce.flce_chunk_rows_cap())


def test_env_zero_restores_the_stock_chunk(monkeypatch):
    monkeypatch.setenv("HALO_EXACT_STEP", "0")
    assert ce.flce_chunk_kwargs(2046, H, V) == {}


def test_liger_without_the_knob_gets_no_kwarg(monkeypatch):
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: False)
    assert ce.flce_chunk_kwargs(2046, H, V) == {}


@cuda
@needs_chunk_knob
def test_flce_chunk_lift_keeps_loss_and_grads():
    torch.manual_seed(0)
    tokens, vocab = 700, 8192  # stock chunk is 2 rows at this vocab / hidden ratio
    hidden0 = torch.randn(2, tokens // 2, 256, device="cuda", dtype=torch.bfloat16)
    weight0 = (torch.randn(vocab, 256, device="cuda") * 0.05).to(torch.bfloat16)
    labels = torch.randint(0, vocab, (2, tokens // 2), device="cuda")
    out = {}
    for name, extra in (("stock", {}), ("lifted", {"chunk_mem_const": 8})):
        h, w = hidden0.clone().requires_grad_(), weight0.clone().requires_grad_()
        loss = LigerForCausalLMLoss(hidden_states=h, lm_head_weight=w, labels=labels, hidden_size=256, **extra)
        loss.backward()
        out[name] = (loss.detach().float(), h.grad.float(), w.grad.float())
    assert out["lifted"][0].item() == pytest.approx(out["stock"][0].item(), rel=1e-6)
    for a, b in zip(out["lifted"][1:], out["stock"][1:], strict=True):
        assert (a - b).norm() / b.norm() < 5e-3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
