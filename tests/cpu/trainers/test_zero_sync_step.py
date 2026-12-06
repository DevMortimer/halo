#!/usr/bin/env python
"""Regression tests for zero-host-sync training-step fast paths (``HALO_ZERO_SYNC_STEP``)."""

from __future__ import annotations

import pickle
import types

import pytest
import torch
import transformers.masking_utils as masking_utils

from halo.env import zero_sync_step_enabled
from halo.models.attention.zero_sync_mask import (
    HOST_BATCH_META_KEY,
    MASK_ALL_ONES_ATTR,
    HostBatchMeta,
    HostMetaCollator,
    build_default_host_batch_meta,
    consume_host_batch_meta,
    install_zero_sync_mask_patches,
    propagate_joined_mask_flag,
    tag_mask_all_ones,
)
from halo.trainers.grpo.offline.trainer import build_offline_grpo_host_batch_meta
from halo.trainers.loop.sub_batching import SubBatchRescueMixin


def _dummy_collate(rows):
    return {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
    }


def test_host_meta_collator_is_pickleable_and_tags_masks():
    wrapped = HostMetaCollator(_dummy_collate, build_default_host_batch_meta)
    restored = pickle.loads(pickle.dumps(wrapped))
    batch = restored([{"a": 1}])
    assert HOST_BATCH_META_KEY in batch
    meta = batch[HOST_BATCH_META_KEY]
    assert isinstance(meta, HostBatchMeta)
    assert meta.mask_all_ones == {"attention_mask": False}

    popped = consume_host_batch_meta(batch)
    assert popped is meta
    assert HOST_BATCH_META_KEY not in batch
    assert getattr(batch["attention_mask"], MASK_ALL_ONES_ATTR) is False


def test_zero_sync_mask_patches_avoid_fast_all_and_match_upstream(monkeypatch):
    install_zero_sync_mask_patches()
    calls = []

    def fail_fast_all(t):
        calls.append(t)
        raise AssertionError("fast_all must not run on a CPU-tagged mask")

    monkeypatch.setattr(masking_utils, "fast_all", fail_fast_all)

    all_ones = torch.ones((2, 8), dtype=torch.long)
    tag_mask_all_ones(all_ones, True)
    assert masking_utils._ignore_causal_mask_sdpa(all_ones, 8, 8, 0, 0) is True
    assert masking_utils._ignore_causal_mask_sdpa(all_ones, 8, 8, 0, 0, local_attention_size=4) is False

    padded = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long)
    tag_mask_all_ones(padded, False)
    assert masking_utils._ignore_causal_mask_sdpa(padded, 4, 4, 0, 0) is False
    assert calls == []

    # Recurrent attention mask fast path avoids torch.all on tagged masks.
    embeds = torch.zeros((2, 4, 8))
    all_ones_4 = torch.ones((2, 4), dtype=torch.long)
    tag_mask_all_ones(all_ones_4, True)
    assert masking_utils.create_recurrent_attention_mask(None, embeds, all_ones_4) is None
    rec = masking_utils.create_recurrent_attention_mask(None, embeds, padded)
    assert rec is not None and torch.equal(rec, padded)


def test_propagate_joined_mask_flag():
    left = torch.ones((2, 3), dtype=torch.long)
    right = torch.tensor([[1, 1], [1, 0]], dtype=torch.long)
    tag_mask_all_ones(left, True)
    tag_mask_all_ones(right, False)
    joined = torch.cat([left, right], dim=1)
    propagate_joined_mask_flag(joined, left, right)
    assert getattr(joined, MASK_ALL_ONES_ATTR) is False


def test_sub_batch_single_slice_skips_output_token_count():
    class _Host(SubBatchRescueMixin):
        SUPPORTS_SUB_BATCHING = True

        def __init__(self):
            self._sub_batch_parts = 1
            self.accelerator = types.SimpleNamespace(sync_gradients=True)
            self.calls = 0

        def _extract_output_token_count(self, inputs):
            raise AssertionError("single-slice sub-batch must not sync via _extract_output_token_count")

        def _train_rows(self, model, inputs, num_items_in_batch, window_end):
            self.calls += 1
            assert self._sub_batch_share == 1.0
            assert window_end is True
            return torch.tensor(1.0)

    host = _Host()
    loss = host._run_slices(None, {"input_ids": torch.ones((2, 4), dtype=torch.long)}, torch.tensor(8))
    assert host.calls == 1
    assert float(loss) == 1.0


def test_zero_sync_step_env_toggle(monkeypatch):
    monkeypatch.delenv("HALO_ZERO_SYNC_STEP", raising=False)
    assert zero_sync_step_enabled() is True
    monkeypatch.setenv("HALO_ZERO_SYNC_STEP", "0")
    assert zero_sync_step_enabled() is False


def test_offline_grpo_host_meta_precomputes_shared_prompt_groups():

    batch = {
        "prompt_input_ids": torch.tensor([[10, 20, 30], [10, 20, 30]]),
        "prompt_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]]),
        "completion_input_ids": torch.tensor([[40, 50, 0], [60, 70, 80]]),
        "completion_attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
    }
    meta = build_offline_grpo_host_batch_meta(batch)
    assert meta is not None
    assert meta.mask_all_ones == {"prompt_attention_mask": True, "completion_attention_mask": False}
    assert meta.completion_widths == ((2, 3), [2, 3])
    assert meta.row_spans is not None
    assert meta.row_spans[1] == ([(0, 5), (0, 6)], [2, 3])
    assert meta.prompt_groups == ((2, 6, 3), [[0, 1]])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
