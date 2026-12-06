#!/usr/bin/env python
"""Unit tests for zero-sync active-token FLCE index precomputation and slicing."""

from __future__ import annotations

import pickle

import pytest
import torch
import torch.nn.functional as F

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import active_token_flce_enabled
from halo.kernels.active_token_flce import (
    ACTIVE_TOKEN_META_KEY,
    ACTIVE_TOKEN_TENSORS_KEY,
    ActiveTokenCollator,
    ActiveTokenMeta,
    active_token_context,
    attach_active_token_meta,
    consume_active_token_plan,
    resolve_active_token_slice,
    zero_loss_with_grad,
)


def _sample_collate(rows):
    return {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 3, 4], [-100, 6, -100, 8]], dtype=torch.long),
    }


def _all_supervised_collate(rows):
    return {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long),
        "labels": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long),
    }


def test_collator_is_pickleable_and_precomputes_exact_sliced_and_padded_indices():
    wrapped = ActiveTokenCollator(_sample_collate)
    restored = pickle.loads(pickle.dumps(wrapped))
    batch = restored([{"row": 0}])
    assert ACTIVE_TOKEN_META_KEY in batch
    assert ACTIVE_TOKEN_TENSORS_KEY in batch
    meta = batch[ACTIVE_TOKEN_META_KEY]
    assert isinstance(meta, ActiveTokenMeta)
    assert meta.n_active == 4
    assert meta.n_sliced == 6
    assert meta.n_padded == 8
    assert meta.all_supervised is False
    assert meta.row_offsets == (0, 2, 4)

    plan = consume_active_token_plan(batch)
    assert plan is not None
    assert ACTIVE_TOKEN_META_KEY not in batch
    assert ACTIVE_TOKEN_TENSORS_KEY not in batch

    shift_sliced = batch["labels"][:, 1:].reshape(-1)
    shift_padded = F.pad(batch["labels"], (0, 1), value=-100)[:, 1:].reshape(-1)
    assert torch.equal(shift_sliced.index_select(0, plan.idx_sliced), torch.tensor([3, 4, 6, 8]))
    assert torch.equal(shift_padded.index_select(0, plan.idx_padded), torch.tensor([3, 4, 6, 8]))


def test_all_supervised_fast_path_skips_index_tensors():
    batch = ActiveTokenCollator(_all_supervised_collate)([{"row": 0}])
    meta = batch[ACTIVE_TOKEN_META_KEY]
    assert meta.all_supervised is True
    assert meta.n_active == 6
    assert ACTIVE_TOKEN_TENSORS_KEY not in batch

    plan = consume_active_token_plan(batch)
    shift_sliced = batch["labels"][:, 1:].reshape(-1)
    with active_token_context(plan):
        idx, count, is_empty = resolve_active_token_slice(
            shift_sliced.numel(), shift_sliced, -100, device=shift_sliced.device, allow_sync_fallback=False
        )
    assert idx is None
    assert count == 6
    assert is_empty is False


def test_empty_active_tokens_autograd_guard_keeps_valid_zero_grads():
    batch = {
        "labels": torch.full((2, 4), -100, dtype=torch.long),
    }
    attach_active_token_meta(batch)
    assert ACTIVE_TOKEN_TENSORS_KEY not in batch
    plan = consume_active_token_plan(batch)
    assert plan is not None and plan.n_active == 0

    hidden = torch.randn(6, 8, requires_grad=True)
    weight = torch.randn(16, 8, requires_grad=True)
    bias = torch.randn(16, requires_grad=True)
    targets = batch["labels"][:, 1:].reshape(-1)
    with active_token_context(plan):
        idx, count, is_empty = resolve_active_token_slice(
            targets.numel(), targets, -100, device=targets.device, allow_sync_fallback=False
        )
    assert idx is None and count == 0 and is_empty is True

    loss = zero_loss_with_grad(hidden, weight, bias)
    assert loss.dtype == torch.float32
    assert float(loss) == 0.0
    loss.backward()
    assert hidden.grad is not None and torch.all(hidden.grad == 0)
    assert weight.grad is not None and torch.all(weight.grad == 0)
    assert bias.grad is not None and torch.all(bias.grad == 0)


def test_sub_batch_row_slicing_preserves_exact_indices():
    batch = ActiveTokenCollator(_sample_collate)([{"row": 0}])
    plan = consume_active_token_plan(batch)
    assert plan is not None
    sub0 = plan.for_row_slice(0, 1)
    sub1 = plan.for_row_slice(1, 2)
    labels = batch["labels"]
    assert torch.equal(labels[0:1, 1:].reshape(-1).index_select(0, sub0.idx_sliced), torch.tensor([3, 4]))
    assert torch.equal(labels[1:2, 1:].reshape(-1).index_select(0, sub1.idx_sliced), torch.tensor([6, 8]))
    pad0 = F.pad(labels[0:1], (0, 1), value=-100)[:, 1:].reshape(-1)
    pad1 = F.pad(labels[1:2], (0, 1), value=-100)[:, 1:].reshape(-1)
    assert torch.equal(pad0.index_select(0, sub0.idx_padded), torch.tensor([3, 4]))
    assert torch.equal(pad1.index_select(0, sub1.idx_padded), torch.tensor([6, 8]))


def test_env_toggle_and_rank_uniform_registration(monkeypatch):
    monkeypatch.delenv("HALO_ACTIVE_TOKEN_FLCE", raising=False)
    assert active_token_flce_enabled() is True
    assert rank_uniform_settings()["HALO_ACTIVE_TOKEN_FLCE"] is True

    monkeypatch.setenv("HALO_ACTIVE_TOKEN_FLCE", "0")
    assert active_token_flce_enabled() is False
    assert rank_uniform_settings()["HALO_ACTIVE_TOKEN_FLCE"] is False
    batch = _sample_collate([])
    attach_active_token_meta(batch)
    assert ACTIVE_TOKEN_META_KEY not in batch


def test_meta_device_tensors_bypass_safely():
    targets = torch.empty(16, dtype=torch.long, device="meta")
    idx, count, is_empty = resolve_active_token_slice(16, targets, -100, device=torch.device("meta"))
    assert idx is None and count is None and is_empty is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
