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

from halo.kernels.active_token_flce import (
    active_token_context,
    attach_active_token_meta,
    consume_active_token_plan,
    current_active_token_plan,
)
from halo.trainers.loop import sub_batching
from halo.trainers.loop.sub_batching import GROW_WINDOW_STEPS, SubBatchRescueMixin, split_rows
from tests.common.gloo import run_gloo_ranks

ROWS, WIDTH, VOCAB = 8, 6, 16
IGNORE = -100
PG_TIMEOUT = datetime.timedelta(seconds=10)
GIB = 1024**3
# A slice of ``rows`` rows is predicted to peak at ``live + head (0.25 GiB) + rows * ROW_BYTES`` on a 1 GiB device whose
# budget is 0.92 GiB: the whole batch of 8 fits an empty device, and a device holding 0.49 GiB fits only 2 rows.
ROW_BYTES = int(0.08 * GIB)
BUSY_BYTES = int(0.49 * GIB)


def _estimate_row_bytes(model, rows, seq, *, ep_size=1):
    return [rows * ROW_BYTES] * 2, 0


class _Trainer(SubBatchRescueMixin):
    SUPPORTS_SUB_BATCHING = True

    def __init__(self, model, *, oom_calls=(), global_step=0, sync_gradients=True, live_used=None):
        self.model = model
        self.live_used = live_used
        self.args = types.SimpleNamespace(gradient_checkpointing=True)
        self.collectives_before_forward = None
        self.oom_calls = set(oom_calls)
        self.calls = 0
        self.shares = []
        self.state = types.SimpleNamespace(global_step=global_step)
        self.accelerator = types.SimpleNamespace(sync_gradients=sync_gradients)
        self.parallelism_config = types.SimpleNamespace(is_cp_mode=False, ep_size=1)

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
    monkeypatch.setattr(sub_batching, "estimate_layer_activation_bytes", _estimate_row_bytes)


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
    sub_batching.estimate_layer_activation_bytes = _estimate_row_bytes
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


class _StubSelectiveGuard:
    def __init__(self, *, can_revert: bool = True):
        self.reverted_on_oom = False
        self.revert_steps: list[int] = []
        self._can_revert = can_revert

    def can_revert_on_oom(self) -> bool:
        return self._can_revert and not self.reverted_on_oom

    def revert_to_full_checkpointing(self, model, *, step: int = 0) -> None:
        self.reverted_on_oom = True
        self.revert_steps.append(step)


@pytest.mark.parametrize("global_step", [0, GROW_WINDOW_STEPS + 1], ids=["warmup", "late-spike"])
def test_two_stage_oom_cascade_reverts_selective_gc_before_halving_sub_batch(global_step):
    batch = _batch()
    reference = _Trainer(_model())
    reference_loss = _step(reference, batch)
    # Call 1 OOMs under selective uncheckpointing -> Stage 1 reverts to full GC.
    # Call 2 OOMs under full GC at k=1 -> Stage 2 halves to k=2.
    # Call 4 OOMs on slice 1 at k=2 -> Stage 2 halves to k=4; calls 5..8 succeed.
    rescued = _Trainer(_model(), oom_calls={1, 2, 4}, global_step=global_step)
    guard = _StubSelectiveGuard(can_revert=True)
    rescued._selective_uncheckpoint = guard
    loss = _step(rescued, batch)
    assert guard.reverted_on_oom is True
    assert guard.revert_steps == [global_step]
    assert rescued._sub_batch_parts == 4
    assert rescued.calls == 8
    assert loss.item() == pytest.approx(reference_loss.item(), rel=1e-5)
    assert _grad_gap(rescued.model.weight, reference.model.weight) < 1e-5


def test_proactive_sub_batch_reverts_selective_uncheckpoint_guard():
    batch = _batch()
    busy = _Trainer(_model(), live_used=BUSY_BYTES)
    guard = _StubSelectiveGuard(can_revert=True)
    busy._selective_uncheckpoint = guard
    _step(busy, batch)
    assert busy._sub_batch_parts == 4
    assert guard.reverted_on_oom is True
    assert guard.revert_steps == [0]


def test_offline_grpo_batch_shape_enables_proactive_sub_batching():
    batch = _batch()
    grpo_batch = {
        "x": batch["x"],
        "labels": batch["labels"],
        "prompt_input_ids": torch.zeros(ROWS, 4, dtype=torch.long),
        "completion_input_ids": torch.zeros(ROWS, 2, dtype=torch.long),
    }
    whole = _Trainer(_model())
    whole_loss = _step(whole, grpo_batch)
    busy = _Trainer(_model(), live_used=BUSY_BYTES)
    sliced_loss = _step(busy, grpo_batch)
    assert busy._batch_shape(grpo_batch)[:2] == (ROWS, 6)
    assert (busy._sub_batch_parts, busy.calls) == (4, 4)
    assert sliced_loss.item() == pytest.approx(whole_loss.item(), rel=1e-5)
    assert _grad_gap(busy.model.weight, whole.model.weight) < 1e-5


def test_active_token_plan_row_slice_avoids_token_count_sync_and_preserves_counts():
    batch = _batch(rows=4)
    # Row 0 all ignored, row 1..3 mixed so slices have asymmetric and zero counts.
    batch["labels"][0, :] = IGNORE
    attach_active_token_meta(batch)
    plan = consume_active_token_plan(batch)
    assert plan is not None

    seen_counts: list[int] = []

    class _ZeroSyncPlanTrainer(_Trainer):
        def _extract_output_token_count(self, inputs):
            raise AssertionError("active-token plan row_offsets should avoid _extract_output_token_count")

        def _train_rows(self, model, inputs, num_items_in_batch, window_end):
            sub_plan = current_active_token_plan()
            assert sub_plan is not None
            seen_counts.append(sub_plan.n_active)
            return super()._train_rows(model, inputs, num_items_in_batch, window_end)

    trainer = _ZeroSyncPlanTrainer(_model())
    trainer._sub_batch_parts = 4
    with active_token_context(plan):
        _step(trainer, batch)
    assert seen_counts[0] == 0
    assert sum(seen_counts) == plan.n_active
    assert sum(trainer.shares) == pytest.approx(1.0)
    assert trainer.shares[0] == 0.0


def test_split_rows_preserves_all_ones_mask_tag():
    batch = _batch(rows=4)
    mask = torch.ones(4, WIDTH, dtype=torch.long)
    mask._halo_mask_all_ones = True
    batch["attention_mask"] = mask
    chunks = split_rows(batch, 2)
    assert all(getattr(c["attention_mask"], "_halo_mask_all_ones", False) is True for c in chunks)

    padded = torch.ones(4, WIDTH, dtype=torch.long)
    padded[0, -1] = 0
    padded._halo_mask_all_ones = False
    batch["attention_mask"] = padded
    padded_chunks = split_rows(batch, 2)
    assert all(getattr(c["attention_mask"], "_halo_mask_all_ones", False) is False for c in padded_chunks)


def test_policy_gradient_trainer_skips_slice_token_count_sync():
    class _GrpoLikeTrainer(_Trainer):
        POLICY_GRADIENT_LOSS = True

        def _extract_output_token_count(self, inputs):
            raise AssertionError("policy-gradient trainer must not sync via _extract_output_token_count")

    trainer = _GrpoLikeTrainer(_model())
    trainer._sub_batch_parts = 4
    loss = _step(trainer, _batch())
    assert trainer.calls == 4
    assert torch.isfinite(loss)


def _steady_sync_worker(rank, result_dir):
    """Verify proactive _agreed_parts runs dist.all_reduce MAX in steps 0..1 and 0 collectives from step 2."""
    sub_batching.estimate_layer_activation_bytes = _estimate_row_bytes
    reduce = dist.all_reduce

    def counting_all_reduce(*args, **kwargs):
        counting_all_reduce.count += 1
        return reduce(*args, **kwargs)

    counting_all_reduce.count = 0
    dist.all_reduce = counting_all_reduce
    trainer = _Trainer(_model(), live_used=BUSY_BYTES if rank == 1 else 0)
    batch = _batch(rows=ROWS)
    pre_syncs = []
    for step in range(5):
        trainer.state.global_step = step
        trainer.collectives_before_forward = None
        before = counting_all_reduce.count
        _step(trainer, batch)
        # Subtract the 1 forward collective per slice from total collectives to isolate _agreed_parts votes.
        votes = (counting_all_reduce.count - before) - trainer._sub_batch_parts
        pre_syncs.append(votes)
    with open(f"{result_dir}/{rank}.json", "w") as out:
        json.dump({"parts": trainer._sub_batch_parts, "pre_syncs": pre_syncs}, out)


def test_multirank_agreed_parts_zero_steady_state_syncs_after_step_1(tmp_path):
    run_gloo_ranks(_steady_sync_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    r0, r1 = [json.loads((tmp_path / f"{r}.json").read_text()) for r in range(2)]
    assert GROW_WINDOW_STEPS == 2
    assert r0["parts"] == r1["parts"] == 4
    assert r0["pre_syncs"] == r1["pre_syncs"] == [1, 1, 0, 0, 0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
