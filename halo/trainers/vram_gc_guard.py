"""Adaptive activation checkpointing under ``gradient_checkpointing: true``: a micro-batch shape is measured once fully
checkpointed, then runs with only the decoder layers checkpointed that its predicted peak needs to stay inside the
device budget, one policy for every rank. A larger shape runs fully checkpointed again until it is measured, so a
run fits wherever full checkpointing fits. Policies replay the same forward, so losses and gradients match."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

import torch

from halo.callbacks.gradient_checkpointing_plan import (
    CUDA_MEMORY,
    GradientCheckpointingPlanCallback,
    MemoryReader,
    StepMemoryProbe,
    build_plan_context,
    step_memory_across_ranks,
)
from halo.models.gradient_checkpointing_plan import (
    DENSE_BUDGET_FRACTION,
    StepMemory,
    apply_checkpointing_policy,
    candidate_policies,
    plan_budget_bytes,
    plan_layers,
    predict_peak,
    refusal_reasons,
)
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Share of the device a predicted peak may fill: 18% stays free, 1.4 GiB on an 8 GiB card and 25 GiB on a 141 GiB one.
SAFE_DEVICE_SHARE = 0.82
# An allocated peak past this share means a prediction ran short: every layer is checkpointed from then on.
LATCH_DEVICE_SHARE = 0.88
# Fixed-point scale of the padded-to-forwarded token ratio.
RATIO_SCALE = 1 << 16
_UNBUILT = object()


def batch_shape(inputs: Mapping) -> tuple[int, int]:
    """Rows and padded width of a text micro-batch, read from tensor shapes with no device sync; ``(0, 0)`` for a
    payload the token count does not price (pixels, audio features) or one with no ``*input_ids``."""
    rows = width = 0
    for key, value in inputs.items():
        if not isinstance(value, torch.Tensor):
            continue
        if value.is_floating_point() and value.ndim > 2:
            return 0, 0
        if key.endswith("input_ids") and value.ndim == 2:
            rows, width = max(rows, value.shape[0]), width + value.shape[1]
    return rows, width


def _forwarded_tokens(args: tuple, kwargs: dict) -> int:
    hidden = next((v for v in (*args, *kwargs.values()) if isinstance(v, torch.Tensor) and v.ndim >= 2), None)
    return 0 if hidden is None else hidden.shape[:-1].numel()


def _at_padded_shape(step: StepMemory, static: int, ratio: int) -> StepMemory:
    """``step`` priced for a batch that fills the padded shape: a forward that packs its rows, or a rank whose batch
    was narrower than the world's, held fewer tokens than a later batch of this shape may, so the bytes above the
    ``static`` ones before the forward grow by ``ratio`` and the reserved share of the peak is kept."""

    def grown(value: int) -> int:
        return value + max(value - static, 0) * (ratio - RATIO_SCALE) // RATIO_SCALE

    peak = grown(step.peak)
    return StepMemory(
        peak=peak,
        head_phase_peak=grown(step.head_phase_peak),
        backward_peak=grown(step.backward_peak),
        layer_recompute_bytes=step.layer_recompute_bytes * ratio // RATIO_SCALE,
        layer_input_bytes=step.layer_input_bytes * ratio // RATIO_SCALE,
        reserved_peak=step.reserved_peak * peak // max(step.peak, 1),
        non_torch_bytes=step.non_torch_bytes,
    )


class VRAMGCGuard:
    """``plans`` holds one ``(rows, width, policy index)`` per measured shape. A micro-batch takes the lightest policy
    measured at a shape at least as large in both, and with none it is measured itself, fully checkpointed, once the
    first optimizer step has allocated the optimizer state. ``locked`` is one-way."""

    def __init__(
        self,
        model: torch.nn.Module,
        ep_group_size: int,
        *,
        total_device_bytes: int | None = None,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.model = model
        self.ep_group_size = ep_group_size
        self.reader = reader
        self.layers = plan_layers(model)
        self.policies = candidate_policies(len(self.layers))
        self.plans: list[tuple[int, int, int]] = []
        self.locked = False
        self._total = total_device_bytes
        self._peak_crossed = False
        self._applied: int | None = None

    @property
    def total_device_bytes(self) -> int:
        if self._total is None:
            self._total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        return self._total

    @contextmanager
    def micro_step(self, inputs: Mapping, global_step: int) -> Iterator[None]:
        """COLLECTIVE until locked: one all-reduce a micro-batch, so every rank checkpoints the same layers, as FSDP
        ranks gather a checkpointed layer and a plain one at different times."""
        full = len(self.policies) - 1
        rows, width = batch_shape(inputs)
        if not self.locked:
            rows, width, lock = rank_max([rows, width, int(self._peak_crossed or rows == 0)])
            if lock:
                self._lock("an allocated peak crossed the latch share" if rows else "the batch is not text rows")
        index = full
        if not self.locked:
            index = min((i for r, w, i in self.plans if r >= rows and w >= width), default=None)
        measure = index is None and global_step >= 1
        self._apply(full if index is None else index)
        if not measure:
            yield
            self._peak_crossed = self.reader.peak() > LATCH_DEVICE_SHARE * self.total_device_bytes
            return
        static, forwarded = self.reader.allocated(), []
        hook = self.layers[0].register_forward_pre_hook(
            lambda module, args, kwargs: forwarded.append(_forwarded_tokens(args, kwargs)), with_kwargs=True
        )
        probe = StepMemoryProbe(self.model, self.reader)
        reading = None
        try:
            yield
            probe.mark_backward_end()
        finally:
            hook.remove()
            reading = probe.close()
        self.plans.append((rows, width, self._resolve(reading, static, rows * width, forwarded)))

    def _resolve(self, reading: StepMemory | None, static: int, padded_tokens: int, forwarded: list[int]) -> int:
        """COLLECTIVE: the lightest policy whose world-wide predicted peak fits. Each rank first prices its own
        reading at the world's padded shape (:func:`_at_padded_shape`); several forwards in one micro-batch each keep
        their unchecked layers."""
        full = len(self.policies) - 1
        ratio = max(RATIO_SCALE, -(-padded_tokens * RATIO_SCALE // max(sum(forwarded), 1)))
        invalid, forwards, neg_total = rank_max(
            [int(reading is None), max(len(forwarded), 1), -self.total_device_bytes]
        )
        if invalid:
            self._lock("no checkpointed layer recomputed in a measured micro-batch")
            return full
        world = step_memory_across_ranks(_at_padded_shape(reading, static, ratio))
        share = int(-neg_total * SAFE_DEVICE_SHARE / DENSE_BUDGET_FRACTION)
        budget = plan_budget_bytes(world, share, self.ep_group_size)
        for index, every_n in enumerate(self.policies):
            predicted = predict_peak(world, len(self.layers) * forwards, every_n)
            if predicted <= budget or index == full:
                break
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Adaptive checkpointing for {padded_tokens} padded tokens: every_n_layers={every_n} (0 = off), "
                f"predicted peak {predicted / gib:.2f} GiB against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: {world.peak / gib:.2f} GiB)."
            )
        return index

    def _apply(self, index: int) -> None:
        if index != self._applied:
            apply_checkpointing_policy(self.model, self.policies[index])
            self._applied = index

    def _lock(self, reason: str) -> None:
        self.locked = True
        if is_global_main_process():
            logger.warning(
                f"Adaptive checkpointing is off for the rest of the run, every layer checkpointed: {reason}."
            )


def build_vram_gc_guard(trainer, model: torch.nn.Module) -> VRAMGCGuard | None:
    """None where another owner sets the policy (the plan callback, an explicit ``every_n_layers``) or the plan's own
    refusal rules apply, bar unpacked rows, which the shape table covers."""
    if not torch.cuda.is_available() or not next(model.parameters()).is_cuda:
        return None
    if any(isinstance(callback, GradientCheckpointingPlanCallback) for callback in trainer.callback_handler.callbacks):
        return None
    context = build_plan_context(
        trainer.args, model, trainer.parallelism_config, type(trainer), packed_rows=True, multimodal_rows=False
    )
    if reasons := refusal_reasons(context):
        if is_global_main_process():
            logger.info(f"Adaptive checkpointing is off, every layer checkpointed: {'; '.join(reasons)}.")
        return None
    return VRAMGCGuard(model, context.ep_group_size)


@contextmanager
def adaptive_checkpointing(trainer, model: torch.nn.Module, inputs: Mapping) -> Iterator[None]:
    """Around one training micro-batch's forward and backward. The guard is built on the first, after the trainer
    enabled checkpointing."""
    guard = trainer.__dict__.get("_vram_gc_guard", _UNBUILT)
    if guard is _UNBUILT:
        guard = trainer._vram_gc_guard = build_vram_gc_guard(trainer, model)
    if guard is None or not model.training:
        yield
        return
    with guard.micro_step(inputs, trainer.state.global_step):
        yield
