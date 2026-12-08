"""Zero-sync active-token index precomputation and slicing for fused linear cross-entropy."""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import transformers.masking_utils as transformers_masking_utils

from halo.env import active_token_flce_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

ACTIVE_TOKEN_META_KEY = "_halo_active_token_meta"
ACTIVE_TOKEN_TENSORS_KEY = "_halo_active_token_tensors"
_active_plan_local = threading.local()


@dataclass(frozen=True)
class ActiveTokenMeta:
    n_active: int
    n_sliced: int
    n_padded: int
    all_supervised: bool
    seq_len: int
    is_shift_labels: bool
    row_offsets: tuple[int, ...] = ()
    mask_all_ones: bool = False
    mask_shape: tuple[int, ...] = ()
    has_position_ids: bool = False


@dataclass(frozen=True)
class ActiveTokenPlan:
    n_active: int
    n_sliced: int
    n_padded: int
    all_supervised: bool
    seq_len: int
    is_shift_labels: bool
    row_offsets: tuple[int, ...]
    idx_sliced: torch.Tensor | None
    idx_padded: torch.Tensor | None
    mask_all_ones: bool = False
    mask_shape: tuple[int, ...] = ()
    has_position_ids: bool = False

    def for_row_slice(self, start_row: int, stop_row: int) -> ActiveTokenPlan:
        if not self.row_offsets or start_row < 0 or stop_row >= len(self.row_offsets) or stop_row < start_row:
            return self
        rows = stop_row - start_row
        stride_s = self.seq_len if self.is_shift_labels else max(self.seq_len - 1, 0)
        sub_sliced = rows * stride_s
        sub_padded = rows * self.seq_len
        sub_mask_shape = (rows, self.mask_shape[1]) if len(self.mask_shape) == 2 else ()
        lo = self.row_offsets[start_row]
        hi = self.row_offsets[stop_row]
        sub_k = hi - lo
        if sub_k == sub_sliced:
            return ActiveTokenPlan(n_active=sub_k, n_sliced=sub_sliced, n_padded=sub_padded, all_supervised=True, seq_len=self.seq_len, is_shift_labels=self.is_shift_labels, row_offsets=(), idx_sliced=None, idx_padded=None, mask_all_ones=self.mask_all_ones, mask_shape=sub_mask_shape, has_position_ids=self.has_position_ids)
        if sub_k == 0:
            return ActiveTokenPlan(n_active=0, n_sliced=sub_sliced, n_padded=sub_padded, all_supervised=False, seq_len=self.seq_len, is_shift_labels=self.is_shift_labels, row_offsets=(), idx_sliced=None, idx_padded=None, mask_all_ones=self.mask_all_ones, mask_shape=sub_mask_shape, has_position_ids=self.has_position_ids)
        sub_idx_s = None if self.idx_sliced is None else self.idx_sliced[lo:hi] - (start_row * stride_s)
        sub_idx_p = None if self.idx_padded is None else self.idx_padded[lo:hi] - (start_row * self.seq_len)
        return ActiveTokenPlan(n_active=sub_k, n_sliced=sub_sliced, n_padded=sub_padded, all_supervised=False, seq_len=self.seq_len, is_shift_labels=self.is_shift_labels, row_offsets=(), idx_sliced=sub_idx_s, idx_padded=sub_idx_p, mask_all_ones=self.mask_all_ones, mask_shape=sub_mask_shape, has_position_ids=self.has_position_ids)


def attach_active_token_meta(batch: Any) -> Any:
    if not active_token_flce_enabled() or not isinstance(batch, MutableMapping):
        return batch
    if ACTIVE_TOKEN_META_KEY in batch:
        return batch
    shift_labels = batch.get("shift_labels")
    labels = batch.get("labels")
    is_shift = False
    if torch.is_tensor(shift_labels) and shift_labels.device.type == "cpu" and shift_labels.ndim >= 1:
        source = shift_labels
        is_shift = True
    elif torch.is_tensor(labels) and labels.device.type == "cpu" and labels.ndim >= 2 and labels.shape[-1] > 1:
        source = labels
        is_shift = False
    else:
        return batch
    if source.ndim == 1:
        seq_len = int(source.shape[0])
        rows = source.unsqueeze(0)
    else:
        seq_len = int(source.shape[-1])
        rows = source.reshape(-1, seq_len)
    if is_shift:
        active_mask = rows != LABEL_IGNORE_INDEX
        n_sliced = int(rows.numel())
        n_padded = n_sliced
    else:
        shifted = rows[:, 1:]
        active_mask = shifted != LABEL_IGNORE_INDEX
        n_sliced = int(shifted.numel())
        n_padded = int(rows.numel())
    per_row = active_mask.sum(dim=-1).tolist()
    offsets = [0]
    running = 0
    for count in per_row:
        running += int(count)
        offsets.append(running)
    n_active = running
    all_supervised = n_active == n_sliced
    am = batch.get("attention_mask")
    if torch.is_tensor(am) and am.device.type == "cpu" and am.ndim == 2:
        mask_all_ones = bool((am == 1).all().item())
        mask_shape = tuple(am.shape)
    else:
        mask_all_ones = False
        mask_shape = ()
    batch[ACTIVE_TOKEN_META_KEY] = ActiveTokenMeta(n_active=n_active, n_sliced=n_sliced, n_padded=n_padded, all_supervised=all_supervised, seq_len=seq_len, is_shift_labels=is_shift, row_offsets=tuple(offsets), mask_all_ones=mask_all_ones, mask_shape=mask_shape, has_position_ids="position_ids" in batch)
    if not all_supervised and n_active > 0:
        rc = torch.nonzero(active_mask, as_tuple=False)
        if is_shift:
            idx = (rc[:, 0] * seq_len + rc[:, 1]).to(torch.int64)
            batch[ACTIVE_TOKEN_TENSORS_KEY] = {"sliced": idx}
        else:
            idx_s = (rc[:, 0] * (seq_len - 1) + rc[:, 1]).to(torch.int64)
            idx_p = (rc[:, 0] * seq_len + rc[:, 1]).to(torch.int64)
            batch[ACTIVE_TOKEN_TENSORS_KEY] = {"sliced": idx_s, "padded": idx_p}
    return batch


class ActiveTokenCollator:

    def __init__(self, collator: Callable):
        self.collator = collator
        install_active_mask_patches()

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.collator, name)

    def __call__(self, features: Any) -> Any:
        return attach_active_token_meta(self.collator(features))


def consume_active_token_plan(inputs: Any) -> ActiveTokenPlan | None:
    if not isinstance(inputs, MutableMapping):
        return None
    meta = inputs.pop(ACTIVE_TOKEN_META_KEY, None)
    tensors = inputs.pop(ACTIVE_TOKEN_TENSORS_KEY, None)
    if not isinstance(meta, ActiveTokenMeta) or not active_token_flce_enabled():
        return None
    install_active_mask_patches()
    am = inputs.get("attention_mask")
    if torch.is_tensor(am) and am.ndim == 2 and meta.mask_shape == tuple(am.shape):
        setattr(am, _MASK_ALL_ONES_ATTR, meta.mask_all_ones)
    idx_s = tensors.get("sliced") if isinstance(tensors, Mapping) else None
    idx_p = tensors.get("padded", idx_s) if isinstance(tensors, Mapping) else None
    return ActiveTokenPlan(n_active=meta.n_active, n_sliced=meta.n_sliced, n_padded=meta.n_padded, all_supervised=meta.all_supervised, seq_len=meta.seq_len, is_shift_labels=meta.is_shift_labels, row_offsets=meta.row_offsets, idx_sliced=idx_s, idx_padded=idx_p, mask_all_ones=meta.mask_all_ones, mask_shape=meta.mask_shape, has_position_ids=meta.has_position_ids)


def current_active_token_plan() -> ActiveTokenPlan | None:
    return getattr(_active_plan_local, "plan", None)


@contextmanager
def active_token_context(plan: ActiveTokenPlan | None):
    prev = getattr(_active_plan_local, "plan", None)
    _active_plan_local.plan = plan
    try:
        yield plan
    finally:
        _active_plan_local.plan = prev


def zero_loss_with_grad(hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    zero = hidden.sum() * 0.0
    if weight.requires_grad:
        zero = zero + weight.sum() * 0.0
    if bias is not None and bias.requires_grad:
        zero = zero + bias.sum() * 0.0
    return zero.to(torch.float32)


def resolve_active_token_slice(num_tokens: int, target: torch.Tensor, ignore_index: int, *, device: torch.device, allow_sync_fallback: bool = True, ) -> tuple[torch.Tensor | None, int | None, bool]:
    if not active_token_flce_enabled() or ignore_index != LABEL_IGNORE_INDEX or num_tokens <= 0:
        return None, None, False
    if target.device.type == "meta" or device.type == "meta":
        return None, None, False
    plan = current_active_token_plan()
    if plan is not None and (num_tokens == plan.n_sliced or num_tokens == plan.n_padded):
        if plan.all_supervised:
            return None, plan.n_active, False
        if plan.n_active == 0:
            return None, 0, True
        idx = plan.idx_sliced if num_tokens == plan.n_sliced else plan.idx_padded
        if idx is not None:
            if idx.device != device:
                idx = idx.to(device=device, non_blocking=True)
            return idx, plan.n_active, False
    if allow_sync_fallback and not torch.compiler.is_compiling() and target.numel() == num_tokens:
        valid_idx = torch.nonzero(target != ignore_index, as_tuple=False).squeeze(-1)
        n_active = int(valid_idx.numel())
        if n_active == 0:
            return None, 0, True
        if n_active == num_tokens:
            return None, n_active, False
        return valid_idx, n_active, False
    return None, None, False

_MASK_ALL_ONES_ATTR = "_halo_mask_all_ones"
_MASK_PATCHED_ATTR = "_halo_active_mask_patched"
_mask_patches_installed = False
_sdpa_sliding_cache: dict[tuple, torch.Tensor] = {}


def install_active_mask_patches() -> None:
    global _mask_patches_installed
    if _mask_patches_installed:
        return
    mu = transformers_masking_utils

    orig_pre = getattr(mu, "_preprocess_mask_arguments", None)
    if orig_pre is not None and not getattr(orig_pre, _MASK_PATCHED_ATTR, False):
        @functools.wraps(orig_pre)
        def _pre(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states=None):
            flag = getattr(attention_mask, _MASK_ALL_ONES_ATTR, None) if torch.is_tensor(attention_mask) else None
            res = orig_pre(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states=encoder_hidden_states)
            if flag is not None and active_token_flce_enabled() and torch.is_tensor(res[1]) and res[1].ndim == 2:
                setattr(res[1], _MASK_ALL_ONES_ATTR, flag)
            return res

        setattr(_pre, _MASK_PATCHED_ATTR, True)
        mu._preprocess_mask_arguments = _pre

    orig_ign = getattr(mu, "_ignore_causal_mask_sdpa", None)
    if orig_ign is not None and not getattr(orig_ign, _MASK_PATCHED_ATTR, False):
        @functools.wraps(orig_ign)
        def _ign(padding_mask, q_length, kv_length, q_offset, kv_offset, local_attention_size=None):
            if active_token_flce_enabled() and padding_mask is not None and padding_mask.ndim == 2 and padding_mask.shape[-1] == kv_length and kv_offset == 0 and not mu.is_torchdynamo_exporting() and not mu.is_tracing(padding_mask) and not (isinstance(q_offset, torch.Tensor) and mu.is_tracing(q_offset)):
                flag = getattr(padding_mask, _MASK_ALL_ONES_ATTR, None)
                if flag is None:
                    plan = current_active_token_plan()
                    if plan is not None and plan.mask_all_ones and tuple(padding_mask.shape) == plan.mask_shape:
                        flag = True
                if flag is not None:
                    if local_attention_size is not None and kv_length >= local_attention_size:
                        return False
                    if q_length == 1 or kv_length == q_length:
                        return bool(flag)
            return orig_ign(padding_mask, q_length, kv_length, q_offset, kv_offset, local_attention_size)

        setattr(_ign, _MASK_PATCHED_ATTR, True)
        mu._ignore_causal_mask_sdpa = _ign

    orig_fa = getattr(mu, "flash_attention_mask", None)
    if orig_fa is not None and not getattr(orig_fa, _MASK_PATCHED_ATTR, False):
        @functools.wraps(orig_fa)
        def _fa(batch_size, q_length, kv_length, **kwargs):
            if q_length == kv_length and active_token_flce_enabled():
                am = kwargs.get("attention_mask")
                if am is not None and am.ndim == 2 and am.shape[1] == kv_length:
                    flag = getattr(am, _MASK_ALL_ONES_ATTR, None)
                    if flag is None:
                        plan = current_active_token_plan()
                        if plan is not None and plan.mask_all_ones and tuple(am.shape) == plan.mask_shape:
                            flag = True
                    if flag is True:
                        return None
            return orig_fa(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)

        setattr(_fa, _MASK_PATCHED_ATTR, True)
        mu.flash_attention_mask = _fa

    orig_sw = getattr(mu, "sliding_window_causal_mask_function", None)
    if orig_sw is not None and not getattr(orig_sw, _MASK_PATCHED_ATTR, False):
        @functools.wraps(orig_sw)
        def _sw(sliding_window: int):
            fn = orig_sw(sliding_window)
            fn._halo_sw = int(sliding_window)
            return fn

        setattr(_sw, _MASK_PATCHED_ATTR, True)
        mu.sliding_window_causal_mask_function = _sw

    orig_sdpa = getattr(mu, "sdpa_mask", None)
    if orig_sdpa is not None and not getattr(orig_sdpa, _MASK_PATCHED_ATTR, False):
        @functools.wraps(orig_sdpa)
        def _sdpa(batch_size, q_length, kv_length, q_offset=0, kv_offset=0, mask_function=mu.causal_mask_function, attention_mask=None, local_size=None, allow_is_causal_skip=True, allow_is_bidirectional_skip=False, use_vmap=False, device="cpu", **kwargs):
            sw = getattr(mask_function, "_halo_sw", None)
            if sw is not None and active_token_flce_enabled() and allow_is_causal_skip and not use_vmap and local_size == sw and q_offset == 0 and kv_offset == 0 and q_length == kv_length >= sw and not mu.is_torchdynamo_exporting() and not torch.compiler.is_compiling():
                ok = attention_mask is None or (torch.is_tensor(attention_mask) and attention_mask.ndim == 2 and attention_mask.shape[-1] == kv_length and not mu.is_tracing(attention_mask) and getattr(attention_mask, _MASK_ALL_ONES_ATTR, None) is True)
                if ok:
                    dev = torch.device(device)
                    ckey = (dev.type, dev.index, int(batch_size), int(q_length), sw, attention_mask is not None)
                    if (cached := _sdpa_sliding_cache.get(ckey)) is not None:
                        return cached
                    res = orig_sdpa(batch_size=batch_size, q_length=q_length, kv_length=kv_length, q_offset=q_offset, kv_offset=kv_offset, mask_function=mask_function, attention_mask=attention_mask, local_size=local_size, allow_is_causal_skip=allow_is_causal_skip, allow_is_bidirectional_skip=allow_is_bidirectional_skip, use_vmap=use_vmap, device=device, **kwargs)
                    if torch.is_tensor(res):
                        if len(_sdpa_sliding_cache) >= 32:
                            _sdpa_sliding_cache.clear()
                        _sdpa_sliding_cache[ckey] = res
                    return res
            return orig_sdpa(batch_size=batch_size, q_length=q_length, kv_length=kv_length, q_offset=q_offset, kv_offset=kv_offset, mask_function=mask_function, attention_mask=attention_mask, local_size=local_size, allow_is_causal_skip=allow_is_causal_skip, allow_is_bidirectional_skip=allow_is_bidirectional_skip, use_vmap=use_vmap, device=device, **kwargs)

        setattr(_sdpa, _MASK_PATCHED_ATTR, True)
        mu.sdpa_mask = _sdpa
        gmap = getattr(getattr(mu, "ALL_MASK_ATTENTION_FUNCTIONS", None), "_global_mapping", None)
        if isinstance(gmap, dict):
            for k, v in list(gmap.items()):
                if v is orig_sdpa:
                    gmap[k] = _sdpa
    _mask_patches_installed = True
