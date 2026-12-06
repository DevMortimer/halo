"""Offline GRPO scores real completion tokens from the backbone's hidden state, and the values are the model's own
forward's: the same log-probs and gradients with no ``[B, K, vocab]`` logits plane."""

import pytest
import torch
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    GptOssConfig,
    GptOssForCausalLM,
)
from trl.trainer.utils import selective_log_softmax

import halo.trainers.grpo.logprob_scoring as logprob_scoring
from halo.trainers.full_logits_memory import logits_fit_easily
from halo.trainers.grpo.logprob_scoring import LogprobScoringMixin, completion_widths
from tests.common.chunked_logprobs import EmbeddingBackboneHarness
from tests.common.models import TINY_GEMMA4_MOE_CONFIG, TINY_GPTOSS_CONFIG

PROMPT, WINDOW = 5, 6
COMPLETION_LENGTHS = (6, 3, 1)
GEMMA4_VISION = {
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
GEMMA4_AUDIO = {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "subsampling_conv_channels": [8, 8],
    "conv_kernel_size": 3,
    "attention_chunk_size": 4,
    "attention_context_left": 3,
}


def _gemma4() -> torch.nn.Module:
    config = Gemma4Config(
        text_config={**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": 3.0, "tie_word_embeddings": True},
        vision_config=dict(GEMMA4_VISION),
        audio_config=dict(GEMMA4_AUDIO),
        tie_word_embeddings=True,
    )
    return Gemma4ForConditionalGeneration(config)


def _gpt_oss() -> torch.nn.Module:
    return GptOssForCausalLM(GptOssConfig(**TINY_GPTOSS_CONFIG, pad_token_id=0, eos_token_id=1))


class _Host(LogprobScoringMixin):
    temperature = 1.0


def _rows(vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-padded prompts of 5, 4 and 2 real tokens, then right-padded completions of ``COMPLETION_LENGTHS``."""
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(2, vocab, (3, PROMPT + WINDOW), generator=generator)
    mask = torch.zeros_like(ids)
    for row, (prompt, completion) in enumerate(zip((5, 4, 2), COMPLETION_LENGTHS, strict=True)):
        mask[row, PROMPT - prompt : PROMPT + completion] = 1
    return ids.masked_fill(mask == 0, 0), mask


@pytest.mark.cpu
@pytest.mark.parametrize("build", [_gemma4, _gpt_oss], ids=["gemma4_softcap_composite", "gpt_oss"])
def test_head_logps_match_the_full_logits_path_and_its_gradients(build, monkeypatch):
    # Several chunks over 10 real tokens, so the chunk seams are exercised.
    monkeypatch.setattr(logprob_scoring, "logit_chunk_rows", lambda vocab: 4)
    torch.manual_seed(0)
    model = build().train()
    ids, mask = _rows(model.config.get_text_config().vocab_size)
    completion_mask = mask[:, -WINDOW:].bool()
    targets = ids[:, -WINDOW:]

    def grads(logps: torch.Tensor) -> dict[str, torch.Tensor]:
        model.zero_grad()
        (logps * completion_mask).sum().backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=WINDOW + 1).logits[:, :-1][:, -WINDOW:]
    expected = selective_log_softmax(logits, targets)
    expected_grads = grads(expected)

    scored = _Host()._head_logps(model, ids, mask, WINDOW)
    assert scored.shape == expected.shape
    torch.testing.assert_close(scored[completion_mask], expected[completion_mask], atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(scored[~completion_mask]) == 0
    got_grads = grads(scored)

    assert got_grads.keys() == expected_grads.keys()
    for name, grad in expected_grads.items():
        torch.testing.assert_close(got_grads[name], grad, atol=1e-5, rtol=1e-4, msg=name)


@pytest.mark.cpu
def test_head_logps_scores_only_real_tokens(monkeypatch):
    model = _gpt_oss().train()
    ids, mask = _rows(model.config.vocab_size)
    rows = []
    real_chunks = logprob_scoring.checkpointed_chunks

    def spy(fn, hidden, targets, *, chunk_rows):
        rows.append(hidden.shape[0])
        return real_chunks(fn, hidden, targets, chunk_rows=chunk_rows)

    monkeypatch.setattr(logprob_scoring, "checkpointed_chunks", spy)
    _Host()._head_logps(model, ids, mask, WINDOW)
    assert rows == [sum(COMPLETION_LENGTHS)]


@pytest.mark.cpu
def test_completion_widths_follow_a_leading_run_and_fall_back_to_the_window():
    window = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]])
    assert completion_widths(window, 4) == [4, 2, 1]
    # A hole in one row's real tokens trims no row, as only a leading run can be cut.
    assert completion_widths(torch.tensor([[1, 1, 1, 1], [1, 0, 1, 0]]), 4) == [4, 4]
    # The window is the mask's last columns; the prompt before it is not read.
    assert completion_widths(torch.tensor([[0, 1, 1, 1, 0], [1, 1, 1, 0, 0]]), 3) == [2, 1]
    # A row with no completion keeps one position, so it stays on the autograd graph.
    assert completion_widths(torch.zeros(1, 4, dtype=torch.long), 3) == [1]


@pytest.mark.cpu
def test_chunked_sweep_scores_real_tokens_and_zero_fills_the_tail():
    ids = torch.tensor([[0, 11, 12, 21, 22, 23, 24], [13, 14, 15, 25, 26, 0, 0]])
    mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]])
    completion = mask[:, -4:].bool()

    padded = EmbeddingBackboneHarness("sdpa")
    padded_logps, padded_entropy, _ = padded._chunked_logps_impl(padded.model, ids, mask, 4, 2, True)
    assert torch.count_nonzero(padded_logps[~completion]) == 0
    assert torch.count_nonzero(padded_entropy[~completion]) == 0

    hidden = padded.embed(ids)[:, :-1][:, -4:]
    reference, reference_entropy = padded._head_projector(padded.model).logprobs((hidden,), ids[:, -4:], 1.0, True)
    torch.testing.assert_close(padded_logps[completion], reference[completion])
    torch.testing.assert_close(padded_entropy[completion], reference_entropy[completion])


@pytest.mark.cpu
def test_prepared_completion_widths_skip_host_sync_in_head_and_chunked_scorers(monkeypatch):
    model = _gpt_oss().train()
    ids, mask = _rows(model.config.vocab_size)
    expected_widths = completion_widths(mask, WINDOW)
    expected = _Host()._head_logps(model, ids, mask, WINDOW)

    def fail_sync(*_args, **_kwargs):
        raise AssertionError("completion_widths should not run when _prepared_completion_widths is stashed")

    monkeypatch.setattr(logprob_scoring, "completion_widths", fail_sync)
    host = _Host()
    host._prepared_completion_widths = ((mask.size(0), WINDOW), expected_widths)
    got = host._head_logps(model, ids, mask, WINDOW)
    torch.testing.assert_close(got, expected)

    c_ids = torch.tensor([[0, 11, 12, 21, 22, 23, 24], [13, 14, 15, 25, 26, 0, 0]])
    c_mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]])
    padded = EmbeddingBackboneHarness("sdpa")
    padded._prepared_completion_widths = ((2, 4), [4, 2])
    padded_logps, _, _ = padded._chunked_logps_impl(padded.model, c_ids, c_mask, 4, 1, False)
    completion = c_mask[:, -4:].bool()
    assert torch.count_nonzero(padded_logps[~completion]) == 0


@pytest.mark.cpu
def test_head_logps_skips_checkpoint_when_real_tokens_fit_easily(monkeypatch):
    model = _gpt_oss().train()
    ids, mask = _rows(model.config.vocab_size)
    asked = []

    def fits(tokens, vocab, device, *, bytes_per_logit):
        asked.append((tokens, vocab, bytes_per_logit))
        return True

    def fail_chunks(*_args, **_kwargs):
        raise AssertionError("checkpointed_chunks should not run when logits_fit_easily is True")

    monkeypatch.setattr(logprob_scoring, "logits_fit_easily", fits)
    monkeypatch.setattr(logprob_scoring, "checkpointed_chunks", fail_chunks)
    scored = _Host()._head_logps(model, ids, mask, WINDOW)
    assert scored.shape == (len(COMPLETION_LENGTHS), WINDOW)
    assert asked == [(sum(COMPLETION_LENGTHS), model.config.vocab_size, 2 * logprob_scoring.FULL_LOGITS_BYTES_PER_LOGIT)]


@pytest.mark.cpu
def test_logits_fit_easily_takes_half_of_the_free_and_cached_memory(monkeypatch):
    assert not logits_fit_easily(1, 1, torch.device("cpu"), bytes_per_logit=4)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (60, 200))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 140)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    assert logits_fit_easily(5, 5, torch.device("cuda", 0), bytes_per_logit=2)
    assert not logits_fit_easily(5, 5, torch.device("cuda", 0), bytes_per_logit=4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused selective log-softmax parity")
def test_cuda_fused_selective_log_softmax_head_logps_parity():
    torch.manual_seed(7)
    model = _gpt_oss().to(device="cuda", dtype=torch.bfloat16).train()
    ids, mask = _rows(model.config.vocab_size)
    cmask_cpu = mask[:, -WINDOW:].clone()
    ids, mask = ids.cuda(), mask.cuda()
    completion_mask = mask[:, -WINDOW:].bool()
    targets = ids[:, -WINDOW:]

    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=WINDOW + 1).logits[:, :-1][:, -WINDOW:]
    expected = selective_log_softmax(logits, targets)
    denom = completion_mask.sum().float()
    model.zero_grad()
    ((expected * completion_mask).sum() / denom).backward()
    expected_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}

    host = _Host()
    host._prepared_completion_widths = ((cmask_cpu.size(0), cmask_cpu.size(1)), completion_widths(cmask_cpu, WINDOW))
    scored = host._head_logps(model, ids, mask, WINDOW)
    assert scored.dtype == expected.dtype
    torch.testing.assert_close(scored[completion_mask], expected[completion_mask], atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(scored[~completion_mask]) == 0

    model.zero_grad()
    ((scored * completion_mask).sum() / denom).backward()
    flat_ref, flat_got = [], []
    for name, grad in expected_grads.items():
        got = dict(model.named_parameters())[name].grad
        flat_ref.append(grad.float().reshape(-1))
        flat_got.append(got.float().reshape(-1))
    cos = torch.nn.functional.cosine_similarity(
        torch.cat(flat_ref).unsqueeze(0), torch.cat(flat_got).unsqueeze(0)
    ).item()
    assert cos > 0.9999


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

