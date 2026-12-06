"""Offline GRPO stashes CPU row spans and completion widths in _prepare_inputs so scoring avoids CUDA stream syncs."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Trainer

import halo.trainers.grpo.logprob_scoring as logprob_scoring
from halo.trainers.grpo.logprob_scoring import (
    LogprobScoringMixin,
    completion_widths,
    dense_row_spans,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


class _Host(LogprobScoringMixin):
    temperature = 1.0


@pytest.mark.cpu
def test_completion_widths_follow_leading_run_and_fall_back_on_holes():
    assert completion_widths(torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]]), 4) == [4, 2, 1]
    assert completion_widths(torch.tensor([[1, 1, 1, 1], [1, 0, 1, 0]]), 4) == [4, 4]
    assert completion_widths(torch.zeros(1, 4, dtype=torch.long), 3) == [1]


@pytest.mark.cpu
def test_prepared_row_spans_and_widths_skip_host_sync(monkeypatch):
    prompt_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    comp_mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]])
    full_mask = torch.cat([prompt_mask, comp_mask], dim=1)
    expected_spans = dense_row_spans(full_mask, 4)
    expected_widths = completion_widths(comp_mask, 4)

    monkeypatch.setattr(Trainer, "_prepare_inputs", lambda self, inputs: inputs)
    trainer = object.__new__(OfflineGRPOTrainer)
    batch = {"prompt_attention_mask": prompt_mask, "completion_attention_mask": comp_mask}
    trainer._prepare_inputs(batch)
    assert trainer._prepared_row_spans == ((2, 7, 4), expected_spans)
    assert trainer._prepared_completion_widths == ((2, 4), expected_widths)

    def fail_sync(*_args, **_kwargs):
        raise AssertionError("device-to-host sync should not run when CPU spans/widths are prepared")

    monkeypatch.setattr(logprob_scoring, "dense_row_spans", fail_sync)
    monkeypatch.setattr(logprob_scoring, "completion_widths", fail_sync)
    host = _Host()
    host._prepared_row_spans = trainer._prepared_row_spans
    host._prepared_completion_widths = trainer._prepared_completion_widths
    assert host._row_spans_for(full_mask, 4) == expected_spans
    assert host._completion_widths_for(full_mask, 4) == expected_widths
    assert host._completion_widths_for(full_mask[1:2], 4, rows=slice(1, 2), batch_size=2) == [1]


@pytest.mark.cpu
def test_fast_packed_per_token_logps_is_not_blocked_by_qwen3_class_tp_plan(monkeypatch):
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg)
    assert getattr(model, "_tp_plan", None), "Qwen3ForCausalLM declares a class-level _tp_plan"

    trainer = object.__new__(OfflineGRPOTrainer)
    trainer._armed_completion_term = None
    trainer._armed_candidate_ids = None
    trainer.parallelism_config = SimpleNamespace(is_tp_mode=False)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)

    called = []
    monkeypatch.setattr(
        trainer,
        "_fast_packed_logps_impl",
        lambda unwrapped, ids, mask, k: (called.append(k), torch.zeros(ids.size(0), k))[1],
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    ids = torch.ones((2, 6), dtype=torch.long).as_subclass(_FakeCudaTensor)
    mask = torch.ones((2, 6), dtype=torch.long)
    out = trainer._fast_packed_per_token_logps(model, ids, mask, 4)
    assert out is not None and called == [4]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
