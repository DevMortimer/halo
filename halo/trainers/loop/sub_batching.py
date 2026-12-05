"""Sub-batched training steps: in the first optimizer steps a micro-batch that will not fit in memory trains as ``k``
row slices whose losses, each over the step's ``num_items_in_batch``, add up to the whole micro-batch's. ``k`` is agreed
by every rank before the forward; only a single process also catches an out-of-memory error and doubles ``k``, as a
rank that raised mid-forward would strand its peers in a collective."""

import gc
import logging
from collections import Counter
from itertools import pairwise
from typing import ClassVar

import torch
import torch.nn as nn

from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.env import gc_stride, sub_batch_rescue_enabled
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, apply_checkpointing_policy
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import get_global_rank, is_multi_rank_run
from halo.trainers.vram_gc_guard import DYNAMIC_GC_VRAM_THRESHOLD, predict_gc_policy

logger = logging.getLogger(__name__)

# Adam's state first exists after step 0, so a step-0 fit can still OOM at step 1; later ``k`` is frozen.
GROW_WINDOW_STEPS = 3


def split_rows(inputs: dict, parts: int) -> list[dict]:
    """``min(parts, rows)`` runs of whole rows in order as views, their lengths within one of each other, on the leading
    dimension most tensors share; other entries are shared. Ranks with the same ``parts`` and row counts that differ
    still cut the same number of slices."""
    rows = Counter(v.shape[0] for v in inputs.values() if torch.is_tensor(v) and v.ndim).most_common(1)[0][0]
    parts = min(parts, rows)
    bounds = [rows * i // parts for i in range(parts + 1)]
    return [
        {k: v[lo:hi] if torch.is_tensor(v) and v.ndim and v.shape[0] == rows else v for k, v in inputs.items()}
        for lo, hi in pairwise(bounds)
    ]


class SubBatchRescueMixin:
    # A trainer declares it only after checking its loss is a token sum over the step's ``num_items_in_batch``.
    SUPPORTS_SUB_BATCHING: ClassVar[bool] = False

    _sub_batch_parts = 1
    _sub_batch_share = 1.0  # the slice's fraction of the micro-batch's loss tokens, which weighs a router aux loss
    _window_micro_steps = 0
    _gc_stride_settled = False

    def _train_micro_batch(self, model, inputs, num_items_in_batch):
        """COLLECTIVE while ``k`` may still grow. The micro-batch's loss, summed over its slices."""
        if not self._gc_stride_settled:
            self._settle_gc_stride(model, inputs)
        if not (sub_batch_rescue_enabled() and self.SUPPORTS_SUB_BATCHING) or self.parallelism_config.is_cp_mode:
            return self._train_rows(model, inputs, num_items_in_batch, self.accelerator.sync_gradients)
        growing = self.state.global_step < GROW_WINDOW_STEPS
        if growing:
            self._sub_batch_parts = self._agreed_parts(model, inputs, num_items_in_batch)
        # A retry discards the window's gradients, so it runs only on the window's first micro-batch.
        retry = growing and self._window_micro_steps == 0 and not is_multi_rank_run()
        while True:
            try:
                loss = self._run_slices(model, inputs, num_items_in_batch)
                break
            except torch.OutOfMemoryError:
                if not (retry and self._can_split_further(model, inputs, num_items_in_batch)):
                    raise
            # Outside the handler, which holds the failed forward's frames and so its activations.
            self._sub_batch_parts *= 2
            model.zero_grad(set_to_none=True)
            reshard_fsdp2_modules(model)
            gc.collect()
            torch.cuda.empty_cache()
            logger.warning(f"Out of memory at step {self.state.global_step}; k={self._sub_batch_parts}.")
        self._window_micro_steps = 0 if self.accelerator.sync_gradients else self._window_micro_steps + 1
        return loss

    def _settle_gc_stride(self, model, inputs) -> None:
        """COLLECTIVE, once before the first forward. ``HALO_GC_STRIDE=N`` turns a run that checkpoints every layer into
        one that checkpoints every ``N``-th, when the guard predicts that fits on every rank. Only the layers' flags
        move, so the router and its top-k run as before and recompute less."""
        self._gc_stride_settled = True
        stride = gc_stride()
        if (
            stride < 2
            or not self.args.gradient_checkpointing
            or "every_n_layers" in (self.args.gradient_checkpointing_kwargs or {})
            or self.parallelism_config.pp_size > 1
        ):
            return
        memory = self._device_memory(inputs)
        try:
            fits = memory is not None and (
                predict_gc_policy(
                    model,
                    rows=self._batch_rows(inputs),
                    seq=int(inputs["input_ids"].shape[1]),
                    live_used=memory[0],
                    total=memory[1],
                    ep_size=self.parallelism_config.ep_size,
                    first_step=self.state.global_step == 0,
                    policies=(stride, 1),
                )[0]
                == stride
            )
        except Exception:  # a rank-local raise here would strand its peers in the all-reduce
            logger.exception("GC stride estimate failed; checkpointing every layer.")
            fits = False
        (refused,) = rank_max([int(not fits)])
        if not refused:
            logger.warning(
                f"HALO_GC_STRIDE={stride}: {apply_checkpointing_policy(model, stride)} layers checkpointed."
            )

    def _run_slices(self, model, inputs, num_items_in_batch):
        chunks = split_rows(inputs, self._sub_batch_parts)
        tokens = [float(self._extract_output_token_count(chunk)) for chunk in chunks]
        total = sum(tokens)
        loss = None
        try:
            for i, (chunk, count) in enumerate(zip(chunks, tokens, strict=True)):
                # An all-masked micro-batch has no tokens to weigh by: its slices share it evenly.
                self._sub_batch_share = count / total if total > 0.0 else 1.0 / len(chunks)
                window_end = self.accelerator.sync_gradients and i == len(chunks) - 1
                part = self._train_rows(model, dict(chunk), num_items_in_batch, window_end)
                loss = part if loss is None else loss + part
        finally:
            # Eval and later steps run whole and read the class default, not the last slice's fraction.
            self._sub_batch_share = 1.0
        return loss

    def _can_split_further(self, model, inputs, num_items_in_batch) -> bool:
        parts = self._sub_batch_parts
        return (
            num_items_in_batch is not None
            and len(split_rows(inputs, 2 * parts)) > len(split_rows(inputs, parts))
            and not any(isinstance(m, nn.Dropout) and m.p > 0 for m in model.modules())  # a sliced draw is not a slice
        )

    def _agreed_parts(self, model, inputs, num_items_in_batch) -> int:
        """COLLECTIVE. ``k`` for this micro-batch: the most any rank's free memory asks for, one all-reduce on every
        rank before the forward. Unchanged when a rank cannot split, or ranks hold different row counts, which would
        cut different slice counts."""
        parts = self._sub_batch_parts
        rows = self._batch_rows(inputs)
        splittable = rows > 1 and self._can_split_further(model, inputs, num_items_in_batch)
        wanted = self._parts_that_fit(model, inputs, rows) if splittable else parts
        wanted, most_rows, neg_fewest_rows, refused = rank_max([wanted, rows, -rows, int(not splittable)])
        if refused or most_rows != -neg_fewest_rows or wanted <= parts:
            return parts
        logger.warning(f"RANK {get_global_rank()}: k={wanted} at step {self.state.global_step} to fit in memory.")
        return min(wanted, most_rows)

    @staticmethod
    def _batch_rows(inputs) -> int:
        tokens = inputs.get("input_ids")
        return int(tokens.shape[0]) if torch.is_tensor(tokens) and tokens.ndim == 2 else 0

    def _parts_that_fit(self, model, inputs, rows: int) -> int:
        """The smallest power-of-two ``k`` at least the current one whose slice is predicted to fit in this rank's free
        memory by the dynamic-GC guard's estimate, with the head loss taken as chunked and not unfused. Peers' ``k``
        take part by the all-reduce; an estimate that raises must not strand them, so it asks for no growth."""
        memory = self._device_memory(inputs)
        parts = self._sub_batch_parts
        if memory is None:
            return parts
        live_used, total = memory
        seq = int(inputs["input_ids"].shape[1])
        try:
            # Checkpointing, if a trainer or the guard turns it on, is what lets a slice fit at all.
            can_checkpoint = self.args.gradient_checkpointing or getattr(self, "_vram_gc_guard", None) is not None
            while parts < rows:
                policy, predicted = predict_gc_policy(
                    model,
                    rows=-(-rows // parts),
                    seq=seq,
                    live_used=live_used,
                    total=total,
                    ep_size=self.parallelism_config.ep_size,
                    first_step=self.state.global_step == 0,
                )
                if predicted <= total * DYNAMIC_GC_VRAM_THRESHOLD and (can_checkpoint or policy == CHECKPOINTING_OFF):
                    break
                parts *= 2
        except Exception:  # a rank-local raise here would strand its peers in the all-reduce
            logger.exception(f"Sub-batch memory estimate failed; keeping k={self._sub_batch_parts}.")
            return self._sub_batch_parts
        return min(parts, rows)

    @staticmethod
    def _device_memory(inputs) -> tuple[int, int] | None:
        """``(live_used, total)`` bytes of the batch's CUDA device: what is in use beyond the allocator's reusable
        cache. None off CUDA."""
        tokens = inputs.get("input_ids")
        if not torch.is_tensor(tokens) or tokens.device.type != "cuda":
            return None
        free, total = torch.cuda.mem_get_info(tokens.device)
        cached = max(0, torch.cuda.memory_reserved(tokens.device) - torch.cuda.memory_allocated(tokens.device))
        return max(0, total - free - cached), total
