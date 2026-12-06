#!/usr/bin/env python
"""Checkpointing every 2nd decoder layer (the plan's ``every_n_layers=2``) trains bit-for-bit like checkpointing every
layer, and runs the decoder layers 1.5 * L times per step instead of 2 * L: a checkpointed layer's forward runs again
in the backward, an unchecked layer's does not."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, apply_checkpointing_policy, plan_layers

LAYERS, VOCAB, SEQ = 8, 64, 16


def _model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(config).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _step(model: torch.nn.Module) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
    """Loss, gradients and the number of decoder-layer forwards of one forward and backward. Counted on each layer's
    attention, since transformers checkpoints the layer's ``forward`` inside its hooks and its own hooks miss the replay."""
    calls = []
    hooks = [layer.self_attn.register_forward_pre_hook(lambda *_: calls.append(1)) for layer in plan_layers(model)]
    try:
        model.zero_grad(set_to_none=True)
        ids = torch.randint(0, VOCAB, (2, SEQ), generator=torch.Generator().manual_seed(1))
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}, len(calls)


def test_stride_two_matches_full_checkpointing_bitwise_with_a_quarter_fewer_layer_forwards():
    full = _model()
    stride = _model()
    stride.load_state_dict(full.state_dict())
    assert apply_checkpointing_policy(stride, 2) == LAYERS // 2

    loss_full, grads_full, calls_full = _step(full)
    loss_stride, grads_stride, calls_stride = _step(stride)

    assert (loss_full - loss_stride).abs().item() == 0.0
    assert max((grads_full[n] - grads_stride[n]).abs().max().item() for n in grads_full) == 0.0
    assert (calls_full, calls_stride) == (2 * LAYERS, 3 * LAYERS // 2)


@pytest.mark.parametrize("every_n_layers,forwards", [(CHECKPOINTING_OFF, LAYERS), (4, 5 * LAYERS // 4), (1, 2 * LAYERS)])
def test_forward_count_is_one_per_layer_plus_one_per_checkpointed_layer(every_n_layers, forwards):
    model = _model()
    apply_checkpointing_policy(model, every_n_layers)
    assert _step(model)[2] == forwards

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
