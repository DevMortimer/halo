"""Offline GRPO stashes CPU row spans and completion widths in _prepare_inputs so scoring avoids CUDA stream syncs."""

import pytest
import torch
from transformers import Trainer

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
