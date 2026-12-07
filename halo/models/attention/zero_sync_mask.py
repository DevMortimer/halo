"""Zero-sync host batch metadata and attention/recurrent mask fast paths.

Attaches CPU-inspected ``HostBatchMeta`` before H2D transfer so trainers short-circuit
``transformers.masking_utils`` device-to-host ``fast_all`` checks (``HALO_ZERO_SYNC_STEP=0`` disables)."""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

import torch
import transformers.masking_utils as masking_utils

from halo.env import zero_sync_step_enabled
from halo.kernels.active_token_flce import attach_active_token_meta

MASK_ALL_ONES_ATTR = "_halo_mask_all_ones"
HOST_BATCH_META_KEY = "_halo_host_batch_meta"
_PATCHED_ATTR = "_halo_zero_sync_mask_patched"
_MASK_KEYS = ("attention_mask", "prompt_attention_mask", "completion_attention_mask")


@dataclass
class HostBatchMeta:
    """Non-tensor CPU-computed batch facts carried past ``accelerate.utils.operations.send_to_device``."""

    mask_all_ones: dict[str, bool]
    completion_widths: tuple[tuple[int, int], list[int]] | None = None
    row_spans: tuple[tuple[int, int, int], tuple[list[tuple[int, int]], list[int]]] | None = None
    prompt_groups: tuple[tuple[int, int, int], list[list[int]]] | None = None

    def clone(self) -> HostBatchMeta:
        return HostBatchMeta(
            mask_all_ones=dict(self.mask_all_ones),
            completion_widths=(
                (self.completion_widths[0], list(self.completion_widths[1]))
                if self.completion_widths is not None
                else None
            ),
            row_spans=(
                (self.row_spans[0], (list(self.row_spans[1][0]), list(self.row_spans[1][1])))
                if self.row_spans is not None
                else None
            ),
            prompt_groups=(
                (self.prompt_groups[0], [list(g) for g in self.prompt_groups[1]])
                if self.prompt_groups is not None
                else None
            ),
        )


def compute_mask_all_ones(batch: Mapping[str, Any]) -> dict[str, bool]:
    """Check known 2D CPU mask tensors for all-ones on the host before H2D copy."""
    flags: dict[str, bool] = {}
    for key in _MASK_KEYS:
        tensor = batch.get(key)
        if torch.is_tensor(tensor) and tensor.device.type == "cpu" and tensor.ndim == 2 and tensor.numel() > 0:
            flags[key] = bool((tensor == 1).all())
    return flags


def build_default_host_batch_meta(batch: Mapping[str, Any]) -> HostBatchMeta | None:
    """Top-level pickleable builder for ``DataLoader(num_workers > 0)``."""
    flags = compute_mask_all_ones(batch)
    return HostBatchMeta(mask_all_ones=flags) if flags else None


class HostMetaCollator:
    """Wraps a collator to attach ``HostBatchMeta`` on CPU before H2D transfer. Top-level and pickleable."""

    def __init__(self, collator: Callable, meta_fn: Callable[[Mapping[str, Any]], HostBatchMeta | None]):
        self.collator = collator
        self.meta_fn = meta_fn

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.collator, name)

    def __call__(self, features):
        batch = self.collator(features)
        if isinstance(batch, MutableMapping):
            if zero_sync_step_enabled():
                meta = self.meta_fn(batch)
                if meta is not None:
                    batch[HOST_BATCH_META_KEY] = meta
            attach_active_token_meta(batch)
        return batch


def tag_mask_all_ones(tensor: torch.Tensor | None, all_ones: bool | None) -> None:
    if torch.is_tensor(tensor) and all_ones is not None:
        setattr(tensor, MASK_ALL_ONES_ATTR, bool(all_ones))


def propagate_joined_mask_flag(joined: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> None:
    """Tag a horizontally concatenated mask when both halves carry CPU-known all-ones flags."""
    left_flag = getattr(left, MASK_ALL_ONES_ATTR, None)
    right_flag = getattr(right, MASK_ALL_ONES_ATTR, None)
    if left_flag is not None and right_flag is not None:
        setattr(joined, MASK_ALL_ONES_ATTR, bool(left_flag) and bool(right_flag))


def consume_host_batch_meta(inputs: Any) -> HostBatchMeta | None:
    """Pop ``HOST_BATCH_META_KEY`` from ``inputs`` and attach mask flags onto the device tensors."""
    if not isinstance(inputs, MutableMapping):
        return None
    meta = inputs.pop(HOST_BATCH_META_KEY, None)
    if isinstance(meta, HostBatchMeta) and zero_sync_step_enabled():
        for key, all_ones in meta.mask_all_ones.items():
            tag_mask_all_ones(inputs.get(key), all_ones)
    return meta if isinstance(meta, HostBatchMeta) else None


def _rebind_imported_mask_fn(name: str, orig_fn: Any, wrapped_fn: Any) -> None:
    """Update already-imported ``transformers.models.*`` modules that bound ``name`` directly."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("transformers.models."):
            continue
        if getattr(mod, name, None) is orig_fn:
            setattr(mod, name, wrapped_fn)


def install_zero_sync_mask_patches() -> None:
    """Idempotently wrap ``transformers.masking_utils`` sync checks using CPU-known mask flags."""
    orig_preprocess = getattr(masking_utils, "_preprocess_mask_arguments", None)
    if orig_preprocess is not None and not getattr(orig_preprocess, _PATCHED_ATTR, False):

        @functools.wraps(orig_preprocess)
        def _zero_sync_preprocess_mask_arguments(
            config,
            inputs_embeds,
            attention_mask,
            cache,
            position_ids,
            layer_idx,
            encoder_hidden_states=None,
        ):
            orig_flag = getattr(attention_mask, MASK_ALL_ONES_ATTR, None) if torch.is_tensor(attention_mask) else None
            result = orig_preprocess(
                config,
                inputs_embeds,
                attention_mask,
                cache,
                position_ids,
                layer_idx,
                encoder_hidden_states=encoder_hidden_states,
            )
            if orig_flag is not None and zero_sync_step_enabled():
                out_mask = result[1]
                if torch.is_tensor(out_mask) and out_mask.ndim == 2:
                    setattr(out_mask, MASK_ALL_ONES_ATTR, orig_flag)
            return result

        setattr(_zero_sync_preprocess_mask_arguments, _PATCHED_ATTR, True)
        masking_utils._preprocess_mask_arguments = _zero_sync_preprocess_mask_arguments

    orig_ignore = getattr(masking_utils, "_ignore_causal_mask_sdpa", None)
    if orig_ignore is not None and not getattr(orig_ignore, _PATCHED_ATTR, False):

        @functools.wraps(orig_ignore)
        def _zero_sync_ignore_causal_mask_sdpa(
            padding_mask,
            q_length,
            kv_length,
            q_offset,
            kv_offset,
            local_attention_size=None,
        ):
            if (
                zero_sync_step_enabled()
                and padding_mask is not None
                and getattr(padding_mask, MASK_ALL_ONES_ATTR, None) is not None
                and padding_mask.shape[-1] == kv_length
                and kv_offset == 0
                and not masking_utils.is_torchdynamo_exporting()
                and not masking_utils.is_tracing(padding_mask)
                and not (isinstance(q_offset, torch.Tensor) and masking_utils.is_tracing(q_offset))
            ):
                if local_attention_size is not None and kv_length >= local_attention_size:
                    return False
                if q_length == 1 or kv_length == q_length:
                    return bool(getattr(padding_mask, MASK_ALL_ONES_ATTR))
            return orig_ignore(padding_mask, q_length, kv_length, q_offset, kv_offset, local_attention_size)

        setattr(_zero_sync_ignore_causal_mask_sdpa, _PATCHED_ATTR, True)
        masking_utils._ignore_causal_mask_sdpa = _zero_sync_ignore_causal_mask_sdpa

    orig_recurrent = getattr(masking_utils, "create_recurrent_attention_mask", None)
    if orig_recurrent is not None and not getattr(orig_recurrent, _PATCHED_ATTR, False):

        @functools.wraps(orig_recurrent)
        def _zero_sync_create_recurrent_attention_mask(*args, **kwargs):
            if zero_sync_step_enabled():
                inputs_embeds = kwargs.get("inputs_embeds", args[1] if len(args) > 1 else None)
                attention_mask = kwargs.get("attention_mask", args[2] if len(args) > 2 else None)
                if attention_mask is None or (torch.is_tensor(attention_mask) and attention_mask.ndim != 2):
                    return None
                if inputs_embeds is not None and inputs_embeds.shape[1] == 1:
                    return None
                all_ones = getattr(attention_mask, MASK_ALL_ONES_ATTR, None)
                if (
                    all_ones is not None
                    and inputs_embeds is not None
                    and attention_mask.shape[1] == inputs_embeds.shape[1]
                    and not masking_utils.is_tracing(attention_mask)
                ):
                    return None if all_ones else attention_mask.contiguous()
            return orig_recurrent(*args, **kwargs)

        setattr(_zero_sync_create_recurrent_attention_mask, _PATCHED_ATTR, True)
        masking_utils.create_recurrent_attention_mask = _zero_sync_create_recurrent_attention_mask
        mapping = getattr(masking_utils, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", None)
        if isinstance(mapping, dict) and mapping.get("linear_attention") is orig_recurrent:
            mapping["linear_attention"] = _zero_sync_create_recurrent_attention_mask
        _rebind_imported_mask_fn(
            "create_recurrent_attention_mask", orig_recurrent, _zero_sync_create_recurrent_attention_mask
        )
    elif orig_recurrent is not None and getattr(orig_recurrent, _PATCHED_ATTR, False):
        # A model module may have been imported after the first install call; rebind if it cached the unwrapped fn.
        unwrapped = getattr(orig_recurrent, "__wrapped__", None)
        if unwrapped is not None:
            _rebind_imported_mask_fn("create_recurrent_attention_mask", unwrapped, orig_recurrent)
