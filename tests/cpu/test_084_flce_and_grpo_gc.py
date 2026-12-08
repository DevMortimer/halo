"""The chunked fused linear cross-entropy fallback for a Liger without ``chunk_mem_const``, and the dense offline GRPO
dynamic gradient-checkpointing guard."""

import pytest
import torch
import torch.nn as nn
from liger_kernel.transformers.model import loss_utils as liger_loss_utils
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result

from halo.model_loading.liger import cross_entropy as ce

V, H = 151936, 1024
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture
def no_chunk_knob(monkeypatch):
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: False)


# ---------------------------------------------------------------- part A
def _meta(rows, width, dtype=torch.bfloat16):
    return torch.empty(rows, width, device="meta", dtype=dtype)


@pytest.fixture
def on_gpu(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


def test_fallback_chunks_a_small_batch_up_to_the_cap(no_chunk_knob, on_gpu):
    assert ce._fallback_chunk_rows(_meta(2046, H), _meta(V, H), None, None) == ce.flce_chunk_rows_cap()


@pytest.mark.parametrize(
    "tokens,width,bias,softcap,dtype",
    [
        (16384, 4096, None, None, torch.bfloat16),  # Liger's own chunk already reaches the cap
        (2046, H, torch.empty(V, device="meta"), None, torch.bfloat16),
        (2046, H, None, 30.0, torch.bfloat16),
        (2046, H, None, None, torch.float32),  # the weight is bf16
    ],
)
def test_fallback_leaves_what_it_cannot_score_to_liger(no_chunk_knob, on_gpu, tokens, width, bias, softcap, dtype):
    assert ce._fallback_chunk_rows(_meta(tokens, width, dtype), _meta(V, width), bias, softcap) == 0


def test_fallback_stands_down_for_env_off_and_for_a_liger_with_the_knob(monkeypatch, on_gpu):
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: False)
    monkeypatch.setenv("HALO_EXACT_STEP", "0")
    assert ce._fallback_chunk_rows(_meta(2046, H), _meta(V, H), None, None) == 0
    monkeypatch.delenv("HALO_EXACT_STEP")
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: True)
    assert ce._fallback_chunk_rows(_meta(2046, H), _meta(V, H), None, None) == 0


def test_cap_is_64_rows_up_to_16_gib_and_128_above(monkeypatch):
    class Props:
        def __init__(self, gib):
            self.total_memory = gib * 2**30

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for gib, rows in ((8, 64), (16, 64), (80, 128), (141, 128)):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i, gib=gib: Props(gib))
        ce.flce_chunk_rows_cap.cache_clear()
        assert ce.flce_chunk_rows_cap() == rows
    ce.flce_chunk_rows_cap.cache_clear()


def _case(device, tokens=700, vocab=8192, width=256, ignore=True):
    torch.manual_seed(0)
    hidden = torch.randn(2, tokens // 2, width, device=device, dtype=torch.bfloat16)
    weight = (torch.randn(vocab, width, device=device) * 0.05).to(torch.bfloat16)
    labels = torch.randint(0, vocab, (2, tokens // 2), device=device)
    if ignore:
        labels[:, :50] = -100
        labels[0, 200:260] = -100
    return hidden, weight, labels


def _run(hidden0, weight0, labels, chunk_rows, shift_labels=None, **kwargs):
    h, w = hidden0.clone().requires_grad_(), weight0.clone().requires_grad_()
    if chunk_rows:
        loss, accuracy = ce._chunked_causal_lm_loss(h, w, labels, shift_labels, chunk_rows, kwargs)
    else:
        result = LigerForCausalLMLoss(
            hidden_states=h,
            lm_head_weight=w,
            labels=labels,
            shift_labels=shift_labels,
            hidden_size=h.shape[-1],
            **kwargs,
        )
        loss, _, accuracy, _ = unpack_cross_entropy_result(result)
    loss.backward()
    return loss.detach().float(), None if accuracy is None else accuracy.detach(), h.grad.float(), w.grad.float()


@cuda
@pytest.mark.parametrize("items", [None, 600])
@pytest.mark.parametrize("use_shift_labels", [False, True])
def test_chunked_fallback_matches_ligers_loss_accuracy_and_grads(items, use_shift_labels):
    hidden, weight, labels = _case("cuda")
    shift = torch.cat([labels[:, 1:], torch.full_like(labels[:, :1], -100)], 1) if use_shift_labels else None
    kwargs = {"return_token_accuracy": True, **({"num_items_in_batch": items} if items else {})}
    stock = _run(hidden, weight, labels, 0, shift, **kwargs)
    chunked = _run(hidden, weight, labels, 64, shift, **kwargs)
    assert chunked[0].item() == pytest.approx(stock[0].item(), rel=1e-5)
    assert float(chunked[1]) == pytest.approx(float(stock[1]), abs=1e-6)
    for a, b in zip(chunked[2:], stock[2:], strict=True):
        assert (a - b).norm() / b.norm() < 5e-3


@cuda
def test_chunked_fallback_handles_a_ragged_last_chunk_and_an_all_ignored_batch():
    hidden, weight, labels = _case("cuda", tokens=130)
    stock, chunked = _run(hidden, weight, labels, 0), _run(hidden, weight, labels, 64)
    assert chunked[0].item() == pytest.approx(stock[0].item(), rel=1e-5)
    loss, _ = ce._chunked_causal_lm_loss(hidden, weight, torch.full_like(labels, -100), None, 64, {})
    assert loss.item() == 0.0


def test_upstream_forward_scores_through_the_chunked_loss_once_patched(monkeypatch):
    monkeypatch.setattr(liger_loss_utils, "F", liger_loss_utils.F)
    ce.patch_upstream_fused_linear_cross_entropy()
    ce.patch_upstream_fused_linear_cross_entropy()
    scored = liger_loss_utils.F.liger_fused_linear_cross_entropy
    assert scored is ce._chunked_fused_linear_cross_entropy
    assert scored.__wrapped__ is ce.liger_fused_linear_cross_entropy
    assert liger_loss_utils.F.liger_layer_norm is not None  # every other name reads through


def test_upstream_scoring_takes_the_chunk_knob_and_keeps_what_it_cannot_chunk(monkeypatch, on_gpu):
    seen = []
    monkeypatch.setattr(ce, "liger_fused_linear_cross_entropy", lambda *a, **k: seen.append(k) or "upstream")
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: True)
    hidden, weight, target = _meta(2046, H), _meta(V, H), torch.empty(2046, dtype=torch.long, device="meta")
    assert ce._chunked_fused_linear_cross_entropy(hidden, weight, target, reduction="sum") == "upstream"
    assert seen[-1]["chunk_mem_const"] > 1
    ce._chunked_fused_linear_cross_entropy(hidden, weight, target, chunk_mem_const=3)
    assert seen[-1]["chunk_mem_const"] == 3
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: False)
    for kwargs in ({"softcap": 30.0}, {"label_smoothing": 0.1}, {"ignore_index": -1}, {"reduction": "none"}):
        ce._chunked_fused_linear_cross_entropy(hidden, weight, target, **kwargs)
        assert "chunk_mem_const" not in seen[-1]


@cuda
@pytest.mark.parametrize("items", [None, 600])
def test_upstream_forward_loss_takes_the_chunked_path_and_matches_ligers(no_chunk_knob, monkeypatch, items):
    hidden, weight, labels = _case("cuda")
    kwargs = {"return_token_accuracy": True, **({"num_items_in_batch": items} if items else {})}
    stock = _run(hidden, weight, labels, 0, **kwargs)
    monkeypatch.setattr(liger_loss_utils, "F", liger_loss_utils.F)
    ce.patch_upstream_fused_linear_cross_entropy()
    calls = []
    real_apply = ce._ChunkedFusedLinearCrossEntropy.apply
    monkeypatch.setattr(
        ce._ChunkedFusedLinearCrossEntropy, "apply", staticmethod(lambda *a: calls.append(a[3]) or real_apply(*a))
    )
    patched = _run(hidden, weight, labels, 0, **kwargs)
    assert calls == [ce.flce_chunk_rows_cap()]
    assert patched[0].item() == pytest.approx(stock[0].item(), rel=1e-5)
    assert float(patched[1]) == pytest.approx(float(stock[1]), abs=1e-6)
    for a, b in zip(patched[2:], stock[2:], strict=True):
        assert (a - b).norm() / b.norm() < 5e-3


@cuda
def test_fused_head_sum_matches_ligers_with_a_frozen_head(no_chunk_knob, monkeypatch):
    from halo.models.head_transform import HeadTransform

    hidden, weight, labels = _case("cuda")
    head = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
    head.weight.data.copy_(weight)
    rows, targets = hidden.reshape(-1, hidden.shape[-1]), labels.reshape(-1)
    transform = HeadTransform()
    out = {}
    for name, env in (("stock", "0"), ("chunked", "1")):
        monkeypatch.setenv("HALO_EXACT_STEP", env)
        h = rows.clone().requires_grad_()
        loss, predicted = ce.fused_head_ce_sum(head, transform, h, targets, frozen_head=True)
        loss.backward()
        out[name] = (loss.detach(), predicted, h.grad.float())
    assert out["chunked"][0].item() == pytest.approx(out["stock"][0].item(), rel=1e-5)
    assert torch.equal(out["chunked"][1], out["stock"][1])
    assert (out["chunked"][2] - out["stock"][2]).norm() / out["stock"][2].norm() < 5e-3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
