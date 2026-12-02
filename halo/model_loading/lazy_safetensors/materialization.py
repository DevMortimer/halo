"""Materializing a planned safetensors checkpoint onto a meta shell, key by key; the expert disk layout is the EP
planner's knowledge and arrives here as plans."""

from __future__ import annotations

import gc
import logging
import os
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from functools import partial

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import PreTrainedModel

from halo.env import lazy_load_workers
from halo.log import KEY_PREVIEW_COUNT
from halo.model_loading.checkpoint_coverage import verify_checkpoint_coverage
from halo.model_loading.dtype import reject_fp8_tensor
from halo.model_loading.lazy_safetensors.conversion import FanIn
from halo.models.introspection.param_roles import fp32_pinned_names

logger = logging.getLogger(__name__)


class WeightAction(Enum):
    EXPERT_SHARD = "expert_shard"
    REPLICATE = "replicate"
    IGNORE = "ignore"


@dataclass
class WeightPlan:
    action: WeightAction
    shard_file: str
    disk_key: str
    model_key: str
    shard_dim: int = 0
    shard_start: int = 0
    shard_end: int = 0
    # Hub-conversion ops applied after the ranged read; a leading fan-in reads its siblings the same way.
    ops: tuple = ()
    # Full extent the model expects along ``shard_dim`` (the config's expert count); 0 is unknown.
    shard_total: int = 0

    @property
    def disk_keys(self) -> tuple[str, ...]:
        """Every checkpoint key this plan reads: its own, then a fan-in's siblings."""
        return (self.disk_key, *(sibling for op in self.ops if isinstance(op, FanIn) for sibling in op.siblings))


def materialize_weight_plan(plan: WeightPlan, read: Callable[[str, WeightPlan], torch.Tensor]) -> torch.Tensor:
    """Read a plan and replay its conversion ops through the caller's whole/ranged tensor reader."""
    tensor = read(plan.disk_key, plan)
    for op in plan.ops:
        if isinstance(op, FanIn):
            tensor = op.combine(tensor, [read(sibling, plan) for sibling in op.siblings])
        else:
            tensor = op(tensor)
    return tensor


def _resolve_owner(model: nn.Module, key: str) -> tuple[nn.Module, str]:
    owner, _, attr = key.rpartition(".")
    return model.get_submodule(owner), attr


def _target_tensor(model: nn.Module, key: str):
    """The live object currently at ``key`` on ``model``, or ``None`` when the path does not resolve."""
    try:
        owner, attr = _resolve_owner(model, key)
    except AttributeError:
        return None
    return getattr(owner, attr, None)


def verify_loaded_shape(
    model: nn.Module,
    model_key: str,
    source: str,
    tensor: torch.Tensor,
    shard_dim: int | None = None,
    shard_len: int | None = None,
) -> None:
    """Refuse a tensor whose shape disagrees with the live target's, since the lazy path installs the disk tensor and
    the checkpoint's shape would win. ``shard_dim``/``shard_len`` also catch a checkpoint with fewer experts than the
    config, where a ranged read past the end returns fewer rows instead of raising."""
    live = _target_tensor(model, model_key)
    if not isinstance(live, torch.Tensor):
        raise RuntimeError(
            f"Lazy load: planned model key {model_key!r} (from {source}) resolves to no tensor on "
            f"the model shell - the plan and the model tree disagree about this key."
        )
    expected = list(live.shape)
    if shard_dim is not None and shard_len is not None:
        expected[shard_dim] = shard_len
    if list(tensor.shape) == expected:
        return
    sliced = "" if shard_dim is None else f" (dim {shard_dim} = this rank's {shard_len}-expert slice)"
    raise RuntimeError(
        f"Lazy load: tensor from {source} has shape {tuple(tensor.shape)} but model tensor "
        f"{model_key!r} expects {tuple(expected)}{sliced}. The checkpoint does not match the "
        f"config.json the model was built from (e.g. a patch_vocab-grown checkpoint paired with "
        f"the base config, or a changed intermediate_size / expert count)."
    )


def assign_tensor_to_model(model: nn.Module, key: str, tensor: torch.Tensor, *, preserve_parameter: bool = False):
    """Install a real tensor, optionally retaining a pre-wrapper plain parameter's tied aliases."""
    owner, attr = _resolve_owner(model, key)
    old = getattr(owner, attr, None)
    if isinstance(old, nn.Parameter):
        if preserve_parameter:
            if type(old) is not nn.Parameter or type(old.data) is not torch.Tensor or old.is_meta:
                raise TypeError(f"Cannot replace storage of {key!r}: expected a real, plain pre-wrapper parameter.")
            old.data = tensor
        else:
            setattr(owner, attr, nn.Parameter(tensor, requires_grad=old.requires_grad))
    elif attr in dict(owner.named_buffers(recurse=False)):
        owner.register_buffer(attr, tensor)
    else:
        setattr(owner, attr, tensor)


def _lazy_load_workers(num_shards: int, device: str) -> int:
    # CPU safetensors reads are zero-copy mmap views; threading only helps GPU H2D overlap.
    if device == "cpu" or num_shards <= 1:
        return 1
    requested = lazy_load_workers(4)
    return max(1, min(requested, 8, os.cpu_count() or 1, num_shards))


class SafetensorsWeightLoader:
    """Materializes weight plans from a checkpoint whose index is weight_map in shard-grouped
    sequential sweeps with bounded shard-level H2D parallelism."""

    def __init__(self, model_path: str, weight_map: dict[str, str], device: str = "cpu"):
        self._model_path = model_path
        self._weight_map = weight_map
        self._device = device
        self._handles: dict = {}
        self._handle_lock = threading.Lock()

    def load_into_model(
        self,
        model: nn.Module,
        plans: list[WeightPlan],
        dtype: torch.dtype | None = None,
        keep_fp32: frozenset[str] = frozenset(),
    ):
        """Assign every non-IGNORE plan's tensor, shape-checked. Float parameters take dtype (FSDP2 rejects
        mixed dtypes in one shard group) except the keep_fp32 masters; a float buffer keeps its stored dtype unless
        the family pins it."""
        pinned = fp32_pinned_names(model, include_buffers=True)
        live = [plan for plan in plans if plan.action != WeightAction.IGNORE]
        main_cuda_dev = torch.cuda.current_device() if torch.cuda.is_available() and self._device != "cpu" else None

        # Pre-resolve target slots on the main thread so shard workers skip repeated module-tree walks and locks.
        owner_cache: dict[str, nn.Module | None] = {}
        slots: dict[str, tuple[nn.Module | None, str, torch.Tensor | None, bool, bool]] = {}
        for plan in live:
            owner_path, _, attr = plan.model_key.rpartition(".")
            if owner_path not in owner_cache:
                try:
                    owner_cache[owner_path] = model.get_submodule(owner_path)
                except AttributeError:
                    owner_cache[owner_path] = None
            owner = owner_cache[owner_path]
            old = getattr(owner, attr, None) if owner is not None else None
            is_param = isinstance(old, nn.Parameter)
            is_buf = owner is not None and (not is_param) and attr in owner._buffers
            slots[plan.model_key] = (owner, attr, old, is_param, is_buf)

        shard_groups: dict[str, list[WeightPlan]] = defaultdict(list)
        cross_shard: list[WeightPlan] = []
        plan_shards: set[str] = set()
        for plan in live:
            plan_shards.add(plan.shard_file)
            key_shards = [self._weight_map.get(dk) for dk in plan.disk_keys]
            if all(s == plan.shard_file for s in key_shards):
                shard_groups[plan.shard_file].append(plan)
            else:
                cross_shard.append(plan)

        def _check_and_prepare(plan: WeightPlan, tensor: torch.Tensor, *, to_device: bool) -> torch.Tensor:
            owner, _attr, old, is_param, _is_buf = slots[plan.model_key]
            sharded = plan.action == WeightAction.EXPERT_SHARD
            if not isinstance(old, torch.Tensor):
                verify_loaded_shape(
                    model,
                    plan.model_key,
                    f"checkpoint key(s) {plan.disk_keys}",
                    tensor,
                    shard_dim=plan.shard_dim if sharded else None,
                    shard_len=plan.shard_end - plan.shard_start if sharded else None,
                )
            else:
                expected = list(old.shape)
                if sharded:
                    expected[plan.shard_dim] = plan.shard_end - plan.shard_start
                if list(tensor.shape) != expected:
                    verify_loaded_shape(
                        model,
                        plan.model_key,
                        f"checkpoint key(s) {plan.disk_keys}",
                        tensor,
                        shard_dim=plan.shard_dim if sharded else None,
                        shard_len=plan.shard_end - plan.shard_start if sharded else None,
                    )
            target_dtype = None
            if tensor.is_floating_point() and is_param:
                reject_fp8_tensor(plan.model_key, tensor, dtype)
                if dtype is not None:
                    target_dtype = torch.float32 if plan.model_key in keep_fp32 else dtype
            elif tensor.is_floating_point() and plan.model_key in pinned:
                target_dtype = torch.float32
            if to_device:
                if target_dtype is not None and target_dtype != tensor.dtype:
                    return tensor.to(device=self._device, dtype=target_dtype, non_blocking=True)
                return tensor.to(device=self._device, non_blocking=True)
            if target_dtype is not None and target_dtype != tensor.dtype:
                return tensor.to(target_dtype)
            return tensor

        def _install(plan: WeightPlan, tensor: torch.Tensor) -> int:
            owner, attr, old, is_param, is_buf = slots[plan.model_key]
            if is_param:
                setattr(owner, attr, nn.Parameter(tensor, requires_grad=old.requires_grad))
            elif is_buf:
                owner.register_buffer(attr, tensor)
            else:
                setattr(owner, attr, tensor)
            return int(plan.action == WeightAction.EXPERT_SHARD)

        use_cpu_stage = self._device != "cpu"

        def _load_shard_group(item: tuple[str, list[WeightPlan]]) -> int:
            shard_file, group = item
            if main_cuda_dev is not None:
                torch.cuda.set_device(main_cuda_dev)
            shard_path = os.path.join(self._model_path, shard_file)
            local_sharded = 0
            cached = self._handles.get(shard_file)
            if cached is not None:
                for plan in group:
                    tensor = materialize_weight_plan(plan, partial(self._read_from_handle, cached))
                    tensor = _check_and_prepare(plan, tensor, to_device=False)
                    local_sharded += _install(plan, tensor)
                return local_sharded
            read_dev = "cpu" if use_cpu_stage else self._device
            with safe_open(shard_path, framework="pt", device=read_dev) as handle:
                for plan in group:
                    tensor = materialize_weight_plan(plan, partial(self._read_from_handle, handle))
                    tensor = _check_and_prepare(plan, tensor, to_device=use_cpu_stage)
                    local_sharded += _install(plan, tensor)
            return local_sharded

        try:
            for shard_file in sorted(plan_shards):
                if not os.path.exists(os.path.join(self._model_path, shard_file)):
                    self._handle(shard_file)

            ordered_groups = sorted(shard_groups.items(), key=lambda kv: kv[0])
            workers = _lazy_load_workers(len(ordered_groups), self._device) if ordered_groups else 1
            expert_sharded = 0
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for count in pool.map(_load_shard_group, ordered_groups):
                        expert_sharded += count
            else:
                for item in ordered_groups:
                    expert_sharded += _load_shard_group(item)

            for plan in cross_shard:
                tensor = materialize_weight_plan(plan, self._read)
                tensor = _check_and_prepare(plan, tensor, to_device=False)
                expert_sharded += _install(plan, tensor)

            if main_cuda_dev is not None:
                torch.cuda.synchronize(main_cuda_dev)
            logger.info(
                f"Loaded {len(live)} parameters ({expert_sharded} expert-sharded) "
                f"across {len(plan_shards)} shards (workers={workers}) to device={self._device}"
            )
        finally:
            self._handles.clear()

    def _handle(self, shard_file: str):
        handle = self._handles.get(shard_file)
        if handle is not None:
            return handle
        with self._handle_lock:
            handle = self._handles.get(shard_file)
            if handle is None:
                handle = self._handles[shard_file] = safe_open(
                    os.path.join(self._model_path, shard_file), framework="pt", device=self._device
                )
            return handle

    def _read_from_handle(self, handle, disk_key: str, plan: WeightPlan) -> torch.Tensor:
        s = handle.get_slice(disk_key)
        if plan.action != WeightAction.EXPERT_SHARD:
            return s[...]

        shape = s.get_shape()
        if plan.shard_total and shape[plan.shard_dim] != plan.shard_total:
            # A longer axis satisfies the ranged reads without error and no rank would own the extra
            # experts; a shorter one returns fewer rows and is caught by the post-read shape check.
            raise RuntimeError(
                f"Lazy load: checkpoint key {disk_key!r} holds {shape[plan.shard_dim]} "
                f"experts on dim {plan.shard_dim}, but the config declares {plan.shard_total}. "
                f"The expert-parallel split covers only the config's count, so the extra experts "
                f"would be dropped in silence. Load this checkpoint with its own config.json."
            )
        idx = [slice(None)] * len(shape)
        idx[plan.shard_dim] = slice(plan.shard_start, plan.shard_end)
        return s[tuple(idx)]

    def _read(self, disk_key: str, plan: WeightPlan) -> torch.Tensor:
        """disk_key read the way plan reads its own key: whole, or this rank's expert slice."""
        shard_file = self._weight_map.get(disk_key)
        if shard_file is None:
            raise RuntimeError(
                f"Lazy load: planned checkpoint key {disk_key!r} (for model tensor {plan.model_key!r}) "
                f"is absent from the safetensors index at {self._model_path}."
            )
        return self._read_from_handle(self._handle(shard_file), disk_key, plan)


def materialize_empty_like(model: nn.Module, key: str, device: str, dtype: torch.dtype | None) -> None:
    """Give ``key`` uninitialized storage shaped like its meta tensor. A float parameter takes the run's dtype; a
    buffer keeps its own, since integer indices would be corrupted and a float one may be fp32 by design."""
    owner, attr = _resolve_owner(model, key)
    old = getattr(owner, attr)
    follows_run_dtype = dtype is not None and old.is_floating_point() and isinstance(old, nn.Parameter)
    target_dtype = dtype if follows_run_dtype else old.dtype
    assign_tensor_to_model(model, key, torch.empty_like(old, device=device, dtype=target_dtype))


def stranded_on_meta(model: nn.Module, context: str) -> str | None:
    """Why a parameter or buffer of a loaded ``model`` is still on meta, or ``None``. Equal layer shapes hide one until
    the first forward, and allocating it would train uninitialized memory."""
    stranded = sorted(name for name, tensor in model.state_dict().items() if tensor is not None and tensor.is_meta)
    if not stranded:
        return None
    return (
        f"{context}: {len(stranded)} parameter(s)/buffer(s) were never materialized and remain on the meta device, "
        f"so they would train as garbage or fail at the first forward. First few: {stranded[:KEY_PREVIEW_COUNT]}."
    )


def _nearest_init_weights(model: nn.Module, owner: str) -> Callable[[nn.Module], None]:
    """The ``_init_weights`` of the closest ``PreTrainedModel`` at or above ``owner``, as ``from_pretrained`` dispatches
    them: a composite's own knows nothing of a parameter its tower declares and leaves it uninitialized."""
    init_weights, module = model._init_weights, model
    for name in owner.split(".") if owner else ():
        module = getattr(module, name)
        if isinstance(module, PreTrainedModel):
            init_weights = module._init_weights
    return init_weights


def init_checkpoint_absent_modules(
    model: nn.Module,
    planned: set[str],
    device: str,
    context: str,
    *,
    dtype: torch.dtype | None = None,
) -> list[str]:
    """Random-init live tensors the checkpoint lacks, identically on every rank; returns their keys. A partially absent
    module raises, as ``_init_weights`` writes all its parameters; an absence in the backbone raises through the
    coverage gate."""
    # keep_vars, so a tied tensor is one object under both names: the post-load tie_weights() restores the
    # shadow, and drawing it here would allocate a second vocab-sized tensor only to discard it.
    state = model.state_dict(keep_vars=True)
    planned_tensors = {id(state[key]) for key in planned if key in state}
    absent = sorted(key for key, value in state.items() if key not in planned and id(value) not in planned_tensors)
    if not absent:
        return []

    by_owner: dict[str, set[str]] = defaultdict(set)
    for key in absent:
        by_owner[key.rpartition(".")[0]].add(key)

    # Partial absence first: every partially absent module is also an unexpected one, so the coverage gate
    # would otherwise mask the more specific diagnosis.
    for owner, keys in sorted(by_owner.items()):
        owned = {f"{owner}.{name}" if owner else name for name in model.get_submodule(owner).state_dict()}
        if owned - set(absent):
            raise RuntimeError(
                f"{context}: module {owner!r} is only PARTIALLY absent from the checkpoint "
                f"({len(keys)} of {len(owned)} tensors missing), so initializing it would overwrite "
                f"the tensors that did load, and skipping it would leave the rest on the meta "
                f"device. Missing: {sorted(keys)[:KEY_PREVIEW_COUNT]}."
            )

    verify_checkpoint_coverage(model, absent, source=context)

    if not callable(getattr(model, "_init_weights", None)):
        raise RuntimeError(
            f"{context}: {len(absent)} live tensor(s) are absent from the checkpoint and "
            f"{type(model).__name__} exposes no _init_weights to initialize them the way "
            f"from_pretrained would. First few: {absent[:KEY_PREVIEW_COUNT]}."
        )

    for owner, keys in sorted(by_owner.items()):
        module = model.get_submodule(owner)
        for key in sorted(keys):
            materialize_empty_like(model, key, device, dtype)
        module.apply(_nearest_init_weights(model, owner))

    logger.info(
        f"{context}: initialized {len(absent)} tensor(s) absent from the checkpoint: {absent[:KEY_PREVIEW_COUNT]}"
    )
    return absent


def stream_planned_weights(
    model: nn.Module,
    plans: list[WeightPlan],
    planned: set[str],
    *,
    model_path: str,
    weight_map: dict[str, str],
    device: str,
    dtype: torch.dtype | None,
    keep_fp32: frozenset[str],
    run: Callable[[Callable[[], object]], object],
    label: str,
) -> None:
    """A lazy load's tail: random-init what the checkpoint lacks, then stream ``plans``. Each step goes through
    ``run``, the caller's deferred-failure guard, since both raise rank-locally between its collectives."""
    # Before the stream, with the planned set final: a task head the checkpoint lacks (``score`` on a CausalLM
    # base) is nobody else's to initialize, and the trainer's meta sweep would hand it per-rank garbage.
    run(partial(init_checkpoint_absent_modules, model, planned, device, label, dtype=dtype))
    loader = SafetensorsWeightLoader(model_path, weight_map, device=device)
    run(partial(loader.load_into_model, model, plans, dtype=dtype, keep_fp32=keep_fp32))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
