#!/usr/bin/env python
"""A micro-batch retried as row slices after an out-of-memory error trains exactly like the whole micro-batch: the same
loss and gradients at ``k`` of 1, 2 and 4, the window's earlier gradients never discarded, and every rank on one ``k``
when only one of them ran out of memory (two gloo ranks)."""

import datetime
import json
import types

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from halo.trainers.loop.sub_batching import GROW_WINDOW_STEPS, SubBatchRescueMixin, split_rows
from tests.common.gloo import run_gloo_ranks

ROWS, WIDTH, VOCAB = 8, 6, 16
IGNORE = -100
PG_TIMEOUT = datetime.timedelta(seconds=30)


class _Trainer(SubBatchRescueMixin):
    SUPPORTS_SUB_BATCHING = True

    def __init__(self, model, *, oom_calls=(), global_step=0, sync_gradients=True):
        self.model = model
        self.oom_calls = set(oom_calls)
        self.calls = 0
        self.shares = []
        self.state = types.SimpleNamespace(global_step=global_step)
        self.accelerator = types.SimpleNamespace(sync_gradients=sync_gradients)
        self.parallelism_config = types.SimpleNamespace(is_cp_mode=False)

    def _extract_output_token_count(self, inputs):
        return (inputs["labels"] != IGNORE).sum()

    def _train_rows(self, model, inputs, num_items_in_batch, window_end):
        self.calls += 1
        self.shares.append(self._sub_batch_share)
        if self.calls in self.oom_calls:
            raise torch.OutOfMemoryError("simulated")
        logits = model(inputs["x"])
        loss = F.cross_entropy(logits.flatten(0, 1), inputs["labels"].flatten(), ignore_index=IGNORE, reduction="sum")
        loss = loss / num_items_in_batch
        loss.backward()
        return loss.detach()


def _batch(dtype=torch.float32, rows=ROWS):
    generator = torch.Generator().manual_seed(0)
    labels = torch.randint(0, VOCAB, (rows, WIDTH), generator=generator)
    labels[torch.rand(rows, WIDTH, generator=generator) < 0.3] = IGNORE
    return {"x": torch.randn(rows, WIDTH, 4, generator=generator).to(dtype), "labels": labels}


def _model(dtype=torch.float32):
    torch.manual_seed(1)
    return nn.Linear(4, VOCAB).to(dtype)


def _step(trainer, batch):
    return trainer._train_micro_batch(trainer.model, batch, (batch["labels"] != IGNORE).sum())


def _grad_gap(a, b):
    return ((a.grad.float() - b.grad.float()).norm() / b.grad.float().norm()).item()


@pytest.fixture(autouse=True)
def _rescue_on(monkeypatch):
    monkeypatch.setenv("HALO_SUB_BATCH_RESCUE", "1")


# bf16 gradients round each slice's partial sum before the slices add, so elementwise they differ by an ulp or two;
# the loss and the gradient norm still agree to 2e-3.
@pytest.mark.parametrize(
    ("dtype", "tolerance", "elementwise"), [(torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-3, 5e-3)]
)
@pytest.mark.parametrize("parts", [2, 4])
def test_slices_match_the_whole_micro_batch(dtype, tolerance, elementwise, parts):
    batch = _batch(dtype)
    whole = _Trainer(_model(dtype))
    loss = _step(whole, batch)
    sliced = _Trainer(_model(dtype))
    sliced._sub_batch_parts = parts
    sliced_loss = _step(sliced, batch)
    assert sliced.calls == parts
    assert sum(sliced.shares) == pytest.approx(1.0)
    assert abs(sliced_loss.item() - loss.item()) / loss.item() < tolerance
    norms = [t.model.weight.grad.float().norm().item() for t in (sliced, whole)]
    assert abs(norms[0] - norms[1]) / norms[1] < tolerance
    assert _grad_gap(sliced.model.weight, whole.model.weight) < elementwise


def test_split_rows_keeps_whole_rows_in_order():
    batch = {**_batch(), "step": 3}
    chunks = split_rows(batch, 4)
    assert torch.equal(torch.cat([c["labels"] for c in chunks]), batch["labels"])
    assert torch.equal(torch.cat([c["x"] for c in chunks]), batch["x"])
    assert {c["step"] for c in chunks} == {3}


def test_an_oom_mid_slices_discards_the_partial_gradients_and_doubles_k():
    batch = _batch()
    reference = _Trainer(_model())
    reference_loss = _step(reference, batch)
    # Call 1 is the whole batch (OOM); at k=2 call 2 trains slice 0 and call 3 runs out of memory after it.
    rescued = _Trainer(_model(), oom_calls={1, 3})
    loss = _step(rescued, batch)
    assert rescued._sub_batch_parts == 4
    assert rescued.calls == 7
    assert loss.item() == pytest.approx(reference_loss.item(), rel=1e-5)
    assert _grad_gap(rescued.model.weight, reference.model.weight) < 1e-5


@pytest.mark.parametrize(
    ("trainer_args", "rows"),
    [
        pytest.param({"global_step": GROW_WINDOW_STEPS}, ROWS, id="k-frozen-after-warmup"),
        pytest.param({"sync_gradients": False}, ROWS, id="only-the-first-micro-batch-of-a-window"),
        pytest.param({}, 1, id="one-row"),
    ],
)
def test_an_oom_it_cannot_rescue_propagates(trainer_args, rows):
    trainer = _Trainer(_model(), oom_calls={1}, **trainer_args)
    if trainer_args.get("sync_gradients") is False:
        trainer._window_micro_steps = 1
    with pytest.raises(torch.OutOfMemoryError):
        _step(trainer, _batch(rows=rows))
    assert trainer._sub_batch_parts == 1


def test_active_dropout_refuses_the_split():
    model = nn.Sequential(nn.Dropout(0.1), nn.Linear(4, VOCAB))
    with pytest.raises(torch.OutOfMemoryError):
        _step(_Trainer(model, oom_calls={1}), _batch())


def test_an_unsupported_trainer_refuses_the_flag():
    trainer = _Trainer(_model())
    trainer.SUPPORTS_SUB_BATCHING = False
    with pytest.raises(RuntimeError, match="cannot split"):
        _step(trainer, _batch())


def _lockstep_worker(rank, result_dir, rows):
    """Rank 1 alone runs out of memory in its first slice; rank 0 would have fit."""
    reference = _Trainer(_model())
    _step(reference, _batch())
    trainer = _Trainer(_model(), oom_calls={1} if rank == 1 else ())
    outcome = {"error": None}
    try:
        _step(trainer, _batch(rows=rows))
        outcome["grad_gap"] = _grad_gap(trainer.model.weight, reference.model.weight) if rows == ROWS else None
    except (torch.OutOfMemoryError, RuntimeError) as error:
        outcome["error"] = type(error).__name__
    outcome |= {"parts": trainer._sub_batch_parts, "calls": trainer.calls}
    with open(f"{result_dir}/{rank}.json", "w") as out:
        json.dump(outcome, out)


def _run_two_ranks(tmp_path, rows):
    run_gloo_ranks(_lockstep_worker, 2, str(tmp_path), rows, pg_timeout=PG_TIMEOUT)
    return [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(2)]


def test_a_rank_that_ran_out_of_memory_takes_its_peer_to_the_same_k(tmp_path):
    rank0, rank1 = _run_two_ranks(tmp_path, ROWS)
    assert (rank0["error"], rank1["error"]) == (None, None)
    assert rank0["parts"] == rank1["parts"] == 2
    # Rank 0 trained the whole batch once, then its two slices; rank 1 lost its first attempt.
    assert (rank0["calls"], rank1["calls"]) == (3, 3)
    assert max(rank0["grad_gap"], rank1["grad_gap"]) < 1e-5


def test_an_unsplittable_oom_on_one_rank_stops_every_rank(tmp_path):
    rank0, rank1 = _run_two_ranks(tmp_path, 1)
    assert rank1["error"] == "OutOfMemoryError"
    assert rank0["error"] == "RuntimeError"
