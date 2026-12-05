#!/usr/bin/env python
"""A micro-batch trained as row slices trains exactly like the whole micro-batch: the same loss and gradients at ``k`` of
1, 2 and 4. One process also retries an out-of-memory error at a doubled ``k``, never discarding the window's earlier
gradients; with two gloo ranks, only one short of memory, both take the same ``k`` and run the same collectives before
and through the forward."""

import datetime
import json
import types

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from halo.trainers import vram_gc_guard
from halo.trainers.loop import sub_batching
from halo.trainers.loop.sub_batching import GROW_WINDOW_STEPS, SubBatchRescueMixin, split_rows
from tests.common.gloo import run_gloo_ranks

ROWS, WIDTH, VOCAB = 8, 6, 16
IGNORE = -100
PG_TIMEOUT = datetime.timedelta(seconds=10)
GIB = 1024**3
# A slice of ``rows`` rows is predicted to peak at ``live + head (0.125 GiB) + rows * ROW_BYTES`` on a 1 GiB device whose
# budget is 0.92 GiB: the whole batch of 8 fits an empty device, and a device holding 0.6 GiB fits only 2 rows.
ROW_BYTES = int(0.09 * GIB)
BUSY_BYTES = int(0.6 * GIB)


def _estimate_row_bytes(model, rows, seq, *, ep_size=1):
    return [rows * ROW_BYTES] * 2, 0


class _Trainer(SubBatchRescueMixin):
    SUPPORTS_SUB_BATCHING = True

    def __init__(self, model, *, oom_calls=(), global_step=0, sync_gradients=True, live_used=None):
        self.model = model
        self.live_used = live_used
        self.args = types.SimpleNamespace(gradient_checkpointing=True, gradient_checkpointing_kwargs=None)
        self.collectives_before_forward = None
        self.oom_calls = set(oom_calls)
        self.calls = 0
        self.shares = []
        self.state = types.SimpleNamespace(global_step=global_step)
        self.accelerator = types.SimpleNamespace(sync_gradients=sync_gradients)
        self.parallelism_config = types.SimpleNamespace(is_cp_mode=False, ep_size=1, pp_size=1)

    def _device_memory(self, inputs):
        return None if self.live_used is None else (self.live_used, GIB)

    def _extract_output_token_count(self, inputs):
        return (inputs["labels"] != IGNORE).sum()

    def _train_rows(self, model, inputs, num_items_in_batch, window_end):
        self.calls += 1
        self.shares.append(self._sub_batch_share)
        if dist.is_initialized():
            if self.collectives_before_forward is None:
                self.collectives_before_forward = dist.all_reduce.count
            dist.all_reduce(torch.ones(1))  # the forward's own collective, which an FSDP2 layer issues per slice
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
    return {
        "x": torch.randn(rows, WIDTH, 4, generator=generator).to(dtype),
        "labels": labels,
        "input_ids": torch.zeros(rows, WIDTH, dtype=torch.long),
    }


def _model(dtype=torch.float32):
    torch.manual_seed(1)
    return nn.Linear(4, VOCAB).to(dtype)


def _step(trainer, batch):
    return trainer._train_micro_batch(trainer.model, batch, (batch["labels"] != IGNORE).sum())


def _grad_gap(a, b):
    return ((a.grad.float() - b.grad.float()).norm() / b.grad.float().norm()).item()


@pytest.fixture(autouse=True)
def _row_bytes_estimate(monkeypatch):
    monkeypatch.setattr(vram_gc_guard, "estimate_layer_activation_bytes", _estimate_row_bytes)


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


def test_split_rows_cuts_min_of_parts_and_rows_slices_within_one_row_of_each_other():
    batch = _batch(rows=7)
    chunks = split_rows(batch, 4)
    assert [len(c["labels"]) for c in chunks] == [1, 2, 2, 2]
    assert torch.equal(torch.cat([c["labels"] for c in chunks]), batch["labels"])
    assert len(split_rows(batch, 16)) == 7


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


@pytest.mark.parametrize("supported", [False, True])
def test_a_trainer_that_cannot_split_or_has_it_off_trains_whole_and_lets_an_oom_through(monkeypatch, supported):
    trainer = _Trainer(_model(), oom_calls={1})
    trainer.SUPPORTS_SUB_BATCHING = supported
    if supported:
        monkeypatch.setenv("HALO_SUB_BATCH_RESCUE", "0")
    with pytest.raises(torch.OutOfMemoryError):
        _step(trainer, _batch())
    assert trainer.calls == 1


def test_free_memory_picks_k_before_the_forward_and_the_slices_match_the_whole():
    batch = _batch()
    whole = _Trainer(_model())
    loss = _step(whole, batch)
    busy = _Trainer(_model(), live_used=BUSY_BYTES)
    sliced_loss = _step(busy, batch)
    assert (busy._sub_batch_parts, busy.calls) == (4, 4)
    assert sliced_loss.item() == pytest.approx(loss.item(), rel=1e-5)
    assert _grad_gap(busy.model.weight, whole.model.weight) < 1e-5


def test_an_all_masked_micro_batch_splits_its_weight_evenly():
    batch = _batch()
    batch["labels"][:] = IGNORE
    trainer = _Trainer(_model())
    trainer._sub_batch_parts = 4
    trainer._train_micro_batch(trainer.model, batch, 1)
    assert trainer.shares == [0.25] * 4


@pytest.mark.parametrize("oom_calls", [(), (3,)], ids=["completed", "raised-mid-slices"])
def test_the_slice_share_is_whole_again_after_the_slices(oom_calls):
    # A step past the grow window cannot retry, so the third slice's error propagates.
    trainer = _Trainer(_model(), oom_calls=oom_calls, global_step=GROW_WINDOW_STEPS)
    trainer._sub_batch_parts = 4
    if oom_calls:
        with pytest.raises(torch.OutOfMemoryError):
            _step(trainer, _batch())
    else:
        _step(trainer, _batch())
    assert max(trainer.shares) < 1.0
    assert trainer._sub_batch_share == 1.0


def _lockstep_worker(rank, result_dir, rows):
    """Rank 1 alone reports a busy device; rank 0 would fit the whole batch. Every all-reduce is counted."""
    vram_gc_guard.estimate_layer_activation_bytes = _estimate_row_bytes
    reduce = dist.all_reduce

    def counting_all_reduce(*args, **kwargs):
        counting_all_reduce.count += 1
        return reduce(*args, **kwargs)

    counting_all_reduce.count = 0
    dist.all_reduce = counting_all_reduce
    reference = _Trainer(_model())
    _step(reference, _batch())
    counting_all_reduce.count = 0
    trainer = _Trainer(_model(), live_used=BUSY_BYTES if rank == 1 else 0)
    _step(trainer, _batch(rows=rows))
    outcome = {
        "parts": trainer._sub_batch_parts,
        "calls": trainer.calls,
        "before_forward": trainer.collectives_before_forward,
        "collectives": counting_all_reduce.count,
        "grad_gap": _grad_gap(trainer.model.weight, reference.model.weight) if rows == ROWS else None,
    }
    with open(f"{result_dir}/{rank}.json", "w") as out:
        json.dump(outcome, out)


def _run_two_ranks(tmp_path, rows):
    run_gloo_ranks(_lockstep_worker, 2, str(tmp_path), rows, pg_timeout=PG_TIMEOUT)
    return [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(2)]


def test_a_rank_short_of_memory_takes_its_peer_to_the_same_k_before_the_first_forward(tmp_path):
    rank0, rank1 = _run_two_ranks(tmp_path, ROWS)
    assert rank0["parts"] == rank1["parts"] == 4
    # One vote precedes any slice, then one collective per slice: no rank is ever a collective ahead.
    assert rank0["before_forward"] == rank1["before_forward"] == 1
    assert rank0["collectives"] == rank1["collectives"] == 1 + 4
    assert rank0["calls"] == rank1["calls"] == 4
    assert max(rank0["grad_gap"], rank1["grad_gap"]) < 1e-5


def test_a_rank_that_cannot_split_keeps_every_rank_whole(tmp_path):
    rank0, rank1 = _run_two_ranks(tmp_path, 1)
    assert rank0["parts"] == rank1["parts"] == 1
    assert rank0["collectives"] == rank1["collectives"] == 1 + 1


@pytest.fixture
def stride_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(sub_batching, "apply_checkpointing_policy", lambda model, every_n: calls.append(every_n) or 1)
    monkeypatch.setenv("HALO_GC_STRIDE", "2")
    return calls


@pytest.mark.parametrize(("rows", "applied"), [(2, [2]), (ROWS, [])], ids=["fits", "does_not_fit"])
def test_gc_stride_engages_only_when_the_guard_predicts_it_fits(stride_calls, rows, applied):
    trainer = _Trainer(_model(), live_used=0)
    batch = _batch(rows=rows)

    _step(trainer, batch)
    _step(trainer, batch)

    assert stride_calls == applied


@pytest.mark.parametrize("refusal", ["off_cuda", "explicit_policy", "unset"])
def test_gc_stride_leaves_every_layer_checkpointed(stride_calls, monkeypatch, refusal):
    trainer = _Trainer(_model(), live_used=None if refusal == "off_cuda" else 0)
    if refusal == "explicit_policy":
        trainer.args.gradient_checkpointing_kwargs = {"every_n_layers": 3}
    if refusal == "unset":
        monkeypatch.delenv("HALO_GC_STRIDE")

    _step(trainer, _batch(rows=2))

    assert stride_calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
