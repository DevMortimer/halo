"""Offline GRPO packs a batch's real tokens into one ``[1, N]`` row on ``sdpa``: every row scores as it does padded, no
row reads another's tokens, and each attention call covers one document."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl.trainer.utils import selective_log_softmax

from halo.models.attention.selection import effective_attn_implementation
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

# A one-token completion, an empty one (the collator's masked-out row) and a one-token prompt, left-padded together.
PROMPTS = (3, 5, 5, 1)
COMPLETIONS = (4, 1, 0, 6)


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(config).double().eval()
    assert effective_attn_implementation(model.config) == "sdpa"
    return model


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (2**40, 2**40))
    return object.__new__(OfflineGRPOTrainer)


def _batch(seed: int = 1) -> tuple[torch.Tensor, torch.Tensor, int]:
    generator = torch.Generator().manual_seed(seed)
    prompt_width, completion_width = max(PROMPTS), max(COMPLETIONS)
    input_ids = torch.zeros(len(PROMPTS), prompt_width + completion_width, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, (prompt, completion) in enumerate(zip(PROMPTS, COMPLETIONS, strict=True)):
        real = slice(prompt_width - prompt, prompt_width + completion)
        input_ids[row, real] = torch.randint(1, 64, (prompt + completion,), generator=generator)
        attention_mask[row, real] = 1
    return input_ids, attention_mask, completion_width


@pytest.mark.cpu
def test_packed_rows_score_as_padded_rows(model, trainer):
    input_ids, attention_mask, width = _batch()
    scored = attention_mask[:, -width:].bool()
    with torch.no_grad():
        packed = trainer._fast_packed_logps_impl(model, input_ids, attention_mask, width)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=width + 1).logits
    padded = selective_log_softmax(logits[:, :-1][:, -width:], input_ids[:, -width:])
    assert packed.shape == padded.shape
    assert scored.sum(dim=1).tolist() == list(COMPLETIONS)
    # A left-padded row sits at other positions than its packed copy, and the rotary tables are fp32.
    torch.testing.assert_close(packed[scored], padded[scored], rtol=0, atol=1e-6)


@pytest.mark.cpu
def test_packed_row_keeps_documents_apart(model, trainer):
    input_ids, attention_mask, width = _batch()
    other = input_ids.clone()
    other[0] = torch.where(attention_mask[0].bool(), 63 - input_ids[0], input_ids[0])
    with torch.no_grad():
        first = trainer._fast_packed_logps_impl(model, input_ids, attention_mask, width)
        second = trainer._fast_packed_logps_impl(model, other, attention_mask, width)
    assert not torch.equal(first[0], second[0])
    assert torch.equal(first[1:], second[1:])


@pytest.mark.cpu
def test_packed_row_attends_one_document_per_call_in_forward_and_recompute(model, trainer, monkeypatch):
    input_ids, attention_mask, width = _batch()
    calls = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def recording(query, key, value, attn_mask=None, **kwargs):
        calls.append((query.shape[-2], attn_mask is None, kwargs.get("is_causal")))
        return sdpa(query, key, value, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording)
    model.train()
    model.gradient_checkpointing_enable({"use_reentrant": False})
    trainer._fast_packed_logps_impl(model, input_ids, attention_mask, width).sum().backward()
    # The empty-completion row keeps its prompt; a row attends causally over its own tokens with no mask. Each layer
    # runs twice: its forward, and the recompute backward reads the attention slot for again.
    lengths = [prompt + completion for prompt, completion in zip(PROMPTS, COMPLETIONS, strict=True)]
    assert calls == [(length, True, True) for length in lengths] * (2 * model.config.num_hidden_layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
