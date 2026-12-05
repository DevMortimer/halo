"""Offline GRPO scores a Gemma 4 batch from one packed ``[1, N]`` row of its real tokens: every row's log-probs are the
padded batch's, over documents longer than the sliding window, and no row reads another's tokens."""

import pytest
import torch
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, register_flex_sliding_attention
from halo.trainers.grpo.logprob_scoring import host_scoring_tables
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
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
WINDOW = TINY_GEMMA4_MOE_CONFIG["sliding_window"]
# Prompts and completions past the window, a one-token prompt and an empty completion, left- and right-padded together.
PROMPTS = (30, 9, 22, 1)
COMPLETIONS = (25, 40, 0, 7)


@pytest.fixture
def model():
    torch.manual_seed(0)
    text = {
        **TINY_GEMMA4_MOE_CONFIG,
        "final_logit_softcapping": 3.0,
        "layer_types": ["sliding_attention", "full_attention"],
        "max_position_embeddings": 256,
    }
    config = Gemma4Config(text_config=text, vision_config=dict(VISION), audio_config=None, tie_word_embeddings=True)
    model = Gemma4ForConditionalGeneration(config).eval()
    model.set_attn_implementation(register_flex_sliding_attention())
    return model


@pytest.fixture
def trainer():
    return object.__new__(OfflineGRPOTrainer)


def _batch(seed: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    generator = torch.Generator().manual_seed(seed)
    prompt_width, completion_width = max(PROMPTS), max(COMPLETIONS)
    input_ids = torch.zeros(len(PROMPTS), prompt_width + completion_width, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, (prompt, completion) in enumerate(zip(PROMPTS, COMPLETIONS, strict=True)):
        real = slice(prompt_width - prompt, prompt_width + completion)
        input_ids[row, real] = torch.randint(2, 128, (prompt + completion,), generator=generator)
        attention_mask[row, real] = 1
    return input_ids, attention_mask, attention_mask[:, prompt_width:], completion_width


def _scored(trainer, model, input_ids, attention_mask, width, *, host_tables: bool = True) -> torch.Tensor:
    prompt_mask, completion_mask = attention_mask[:, :-width], attention_mask[:, -width:]
    trainer._prepared_completion_widths, trainer._prepared_row_spans = host_scoring_tables(
        prompt_mask, completion_mask
    )
    if not host_tables:
        trainer._prepared_row_spans = None
    with torch.no_grad():
        return trainer._head_logps(model, input_ids, attention_mask, width)


@pytest.mark.cpu
def test_packed_rows_score_as_padded_rows_past_the_sliding_window(model, trainer, monkeypatch):
    input_ids, attention_mask, completion_mask, width = _batch()
    assert max(p + c for p, c in zip(PROMPTS, COMPLETIONS, strict=True)) > 2 * WINDOW
    assert model.config.text_config._attn_implementation == SDPA_FLEX_SLIDING
    packed = _scored(trainer, model, input_ids, attention_mask, width)
    monkeypatch.setenv("HALO_PACKED_OFFLINE_GRPO", "0")
    padded = _scored(trainer, model, input_ids, attention_mask, width)
    scored = completion_mask.bool()
    assert scored.sum(dim=1).tolist() == list(COMPLETIONS)
    torch.testing.assert_close(packed[scored], padded[scored], rtol=1e-4, atol=1e-4)


@pytest.mark.cpu
def test_packed_row_runs_one_backbone_call_over_the_real_tokens(model, trainer, monkeypatch):
    input_ids, attention_mask, _, width = _batch()
    calls = []
    packed_hidden_state = trainer._packed_hidden_state

    def recording(unwrapped, rows):
        calls.append(rows.input_ids.shape)
        return packed_hidden_state(unwrapped, rows)

    monkeypatch.setattr(trainer, "_packed_hidden_state", recording)
    _scored(trainer, model, input_ids, attention_mask, width)
    real = int(attention_mask.sum()) + sum(1 for p, c in zip(PROMPTS, COMPLETIONS, strict=True) if p + c < 2)
    assert calls == [(1, real)]


@pytest.mark.cpu
def test_packed_row_needs_no_host_tables(model, trainer, monkeypatch):
    """A loader that placed the masks on the device leaves no host spans; the head still scores one packed row."""
    input_ids, attention_mask, _, width = _batch()
    calls = []
    packed_hidden_state = trainer._packed_hidden_state

    def recording(unwrapped, rows):
        calls.append(rows.input_ids.shape)
        return packed_hidden_state(unwrapped, rows)

    monkeypatch.setattr(trainer, "_packed_hidden_state", recording)
    with_tables = _scored(trainer, model, input_ids, attention_mask, width)
    without = _scored(trainer, model, input_ids, attention_mask, width, host_tables=False)
    assert len(calls) == 2
    assert torch.equal(with_tables, without)


@pytest.mark.cpu
def test_packed_row_keeps_documents_apart(model, trainer):
    input_ids, attention_mask, _, width = _batch()
    other = input_ids.clone()
    other[0] = torch.where(attention_mask[0].bool(), 127 - input_ids[0] + 2, input_ids[0])
    first = _scored(trainer, model, input_ids, attention_mask, width)
    second = _scored(trainer, model, other, attention_mask, width)
    assert not torch.equal(first[0], second[0])
    assert torch.equal(first[1:], second[1:])


@pytest.mark.cpu
def test_batch_with_a_hole_in_a_mask_stays_padded():
    prompt_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    completion_mask = torch.tensor([[1, 0, 1], [1, 1, 0]])
    widths, spans = host_scoring_tables(prompt_mask, completion_mask)
    assert spans is None
    assert widths == ((2, 3), [3, 3])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
