"""Sub-batched training steps: a micro-batch that runs out of memory in the first optimizer steps is retried as ``k``
row slices, ``k`` agreed by every rank. Slice losses divide by the step's ``num_items_in_batch`` and so add up to the
full micro-batch's; the data order and ``batch_digests`` never see the split."""

import gc
import logging
from collections import Counter
from typing import ClassVar

import torch
import torch.nn as nn

from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.env import env_flag
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

# Adam's state first exists after step 0, so a step-0 fit can still OOM at step 1; later ``k`` is frozen.
GROW_WINDOW_STEPS = 3


def split_rows(inputs: dict, parts: int) -> list[dict]:
    """Whole rows in order as views, on the leading dimension most tensors share; other entries are shared."""
    rows = Counter(v.shape[0] for v in inputs.values() if torch.is_tensor(v) and v.ndim).most_common(1)[0][0]
    step = -(-rows // parts)
    return [
        {
            k: v[lo : lo + step] if torch.is_tensor(v) and v.ndim and v.shape[0] == rows else v
            for k, v in inputs.items()
        }
        for lo in range(0, rows, step)
    ]


class SubBatchRescueMixin:
    # A trainer declares it only after checking its loss is a token sum over the step's ``num_items_in_batch``.
    SUPPORTS_SUB_BATCHING: ClassVar[bool] = False

    _sub_batch_parts = 1
    _sub_batch_share = 1.0  # the slice's fraction of the micro-batch's loss tokens, which weighs a router aux loss
    _window_micro_steps = 0

    def _train_micro_batch(self, model, inputs, num_items_in_batch):
        """COLLECTIVE while ``k`` may still grow. The micro-batch's loss, summed over its slices."""
        if not env_flag("HALO_SUB_BATCH_RESCUE"):
            return self._train_rows(model, inputs, num_items_in_batch, self.accelerator.sync_gradients)
        if not self.SUPPORTS_SUB_BATCHING or self.parallelism_config.is_cp_mode:
            raise RuntimeError(
                f"HALO_SUB_BATCH_RESCUE is set, but {type(self).__name__} cannot split its micro-batches."
            )
        # A rescue discards the window's gradients, so it runs only on the window's first micro-batch.
        rescuing = self.state.global_step < GROW_WINDOW_STEPS and self._window_micro_steps == 0
        while True:
            loss, failure = self._run_slices(model, inputs, num_items_in_batch, rescuing)
            if not rescuing or not self._agree_to_grow(model, inputs, num_items_in_batch, failure):
                break
            loss = failure = None  # a held OOM keeps its frames, and their activations, alive
            gc.collect()
            torch.cuda.empty_cache()
        self._window_micro_steps = 0 if self.accelerator.sync_gradients else self._window_micro_steps + 1
        return loss

    def _run_slices(self, model, inputs, num_items_in_batch, rescuing: bool):
        chunks = split_rows(inputs, self._sub_batch_parts)
        tokens = [float(self._extract_output_token_count(chunk)) for chunk in chunks]
        loss = None
        try:
            for i, (chunk, count) in enumerate(zip(chunks, tokens, strict=True)):
                self._sub_batch_share = count / sum(tokens)
                window_end = self.accelerator.sync_gradients and i == len(chunks) - 1
                part = self._train_rows(model, dict(chunk), num_items_in_batch, window_end)
                loss = part if loss is None else loss + part
        except torch.OutOfMemoryError as error:
            if not rescuing:
                raise
            return None, error
        return loss, None

    def _agree_to_grow(self, model, inputs, num_items_in_batch, failure) -> bool:
        """COLLECTIVE. Whether every rank retries with doubled ``k``: the world's MAX of each rank's proposal, one
        all-reduce whether or not this rank failed, so a rank whose peer ran out of memory retries in step with it."""
        parts, failed = self._sub_batch_parts, failure is not None
        refused = failed and (
            num_items_in_batch is None
            or len(split_rows(inputs, 2 * parts)) == len(split_rows(inputs, parts))
            or any(isinstance(m, nn.Dropout) and m.p > 0 for m in model.modules())  # a sliced draw is not a slice
        )
        agreed, refuse = rank_max([parts * (1 + failed), int(refused)])
        if refuse:
            if failed:
                raise failure
            raise RuntimeError("A peer rank ran out of memory in a micro-batch it cannot split; every rank stops.")
        if agreed == parts:
            return False
        model.zero_grad(set_to_none=True)
        reshard_fsdp2_modules(model)
        self._sub_batch_parts = agreed
        logger.warning(f"RANK {get_global_rank()}: out of memory at step {self.state.global_step}; k={agreed}.")
        return True
