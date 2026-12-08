"""A Gemma 4 multimodal wrapper scores a training forward through the fused head loss and gets the wrapper's own loss,
token accuracy and gradients, with no logits plane."""

import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

from halo.model_loading.liger.multimodal_loss import install_fused_wrapper_loss
from tests.common.models import TINY_GEMMA4_MOE_CONFIG

VISION = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "patch_size": 4,
    "position_embedding_size": 16,
    "pooling_kernel_size": 1,
}
AUDIO = {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "subsampling_conv_channels": [8, 8],
    "conv_kernel_size": 3,
    "attention_chunk_size": 4,
    "attention_context_left": 3,
}


def _wrapper() -> Gemma4ForConditionalGeneration:
    torch.manual_seed(0)
    text = {**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": 3.0, "tie_word_embeddings": True}
    config = Gemma4Config(
        text_config=text, vision_config=dict(VISION), audio_config=dict(AUDIO), tie_word_embeddings=True
    )
    return Gemma4ForConditionalGeneration(config).train()


def _batch() -> dict:
    generator = torch.Generator().manual_seed(2)
    ids = torch.randint(2, 128, (2, 12), generator=generator)
    labels = ids.clone()
    labels[:, :4] = -100
    labels[1, 9:] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


def _grads(model: torch.nn.Module, loss: torch.Tensor) -> dict[str, torch.Tensor]:
    model.zero_grad()
    loss.backward()
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.cpu
@pytest.mark.parametrize("num_items", [None, 7])
def test_fused_loss_matches_the_wrappers_own_loss_and_gradients(num_items):
    model = _wrapper()
    batch = _batch() | ({} if num_items is None else {"num_items_in_batch": torch.tensor(num_items)})
    own = model(**batch)
    own_grads = _grads(model, own.loss)

    assert install_fused_wrapper_loss(model)
    assert not install_fused_wrapper_loss(model)
    fused = model(**batch, skip_logits=None, return_token_accuracy=True)
    assert fused.logits is None
    torch.testing.assert_close(fused.loss, own.loss, atol=1e-5, rtol=1e-5)
    fused_grads = _grads(model, fused.loss)

    assert fused_grads.keys() == own_grads.keys()
    for name, grad in own_grads.items():
        torch.testing.assert_close(fused_grads[name], grad, atol=1e-5, rtol=1e-4, msg=name)

    predicted = own.logits[:, :-1].argmax(dim=-1)
    targets = batch["labels"][:, 1:]
    valid = targets != -100
    expected = ((predicted == targets) & valid).sum() / valid.sum()
    torch.testing.assert_close(fused.token_accuracy, expected)


@pytest.mark.cpu
def test_forwards_that_need_logits_take_the_wrappers_own():
    model = _wrapper()
    install_fused_wrapper_loss(model)
    batch = _batch()
    assert model(**{k: v for k, v in batch.items() if k != "labels"}).logits is not None
    assert model.eval()(**batch).logits is not None
    assert model.train()(**batch, output_router_logits=True).logits is not None
    assert model(**batch, use_token_scaling=True).logits is not None
    assert model(**batch).logits is None


@pytest.mark.cpu
def test_softcap_kernel_off_takes_the_wrappers_own_head(monkeypatch):
    model = _wrapper()
    install_fused_wrapper_loss(model)
    batch = _batch()
    own = model(**batch, skip_logits=False)
    monkeypatch.setenv("HALO_SOFTCAP_FLCE", "0")
    stock = model(**batch)
    assert stock.logits is not None
    torch.testing.assert_close(stock.loss, own.loss)


@pytest.mark.cpu
def test_install_fused_wrapper_loss_handles_fsdp2_class_swap():
    """FSDP2 swaps model.__class__ to a torch-module subclass FSDPGemma4ForConditionalGeneration."""
    model = _wrapper()

    class _FakeFSDP:
        pass

    _FakeFSDP.__module__ = "torch.distributed.fsdp._fully_shard._fsdp_state"
    fsdp_cls = type("FSDPGemma4ForConditionalGeneration", (_FakeFSDP, type(model)), {})
    fsdp_cls.__module__ = "torch.distributed.fsdp._fully_shard._fsdp_state"
    model.__class__ = fsdp_cls

    batch = _batch()
    own = model(**batch)
    assert install_fused_wrapper_loss(model)
    fused = model(**batch, skip_logits=True, return_token_accuracy=True)
    assert fused.logits is None
    torch.testing.assert_close(fused.loss, own.loss, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
