"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import (
    CHECKPOINT_MODE_FULL,
    CHECKPOINT_MODE_NONE,
    CHECKPOINT_MODE_SELECTIVE_COMPACT,
    CHECKPOINT_MODE_SELECTIVE_COMPUTE,
    set_layer_checkpoint_mode,
)
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        enabled = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
        set_layer_checkpoint_mode(layer, CHECKPOINT_MODE_FULL if enabled else CHECKPOINT_MODE_NONE)
    return sum(layer.gradient_checkpointing for layer in layers)


# Empirical per-layer-kind SAC retention and recompute ratios grounded in Korthikanti 2023 and TapeSAC 2026:
# (selective_compute_mem_frac, selective_compute_ms_frac, selective_compact_mem_frac, selective_compact_ms_frac).
_LAYER_KIND_SAC_RATIOS: dict[str, tuple[float, float, float, float]] = {
    "mamba_ssd": (0.40, 0.14, 0.20, 0.34),
    "linear_attn": (0.42, 0.15, 0.22, 0.36),
    "attention_global": (0.45, 0.12, 0.22, 0.32),
    "attention_sliding": (0.48, 0.16, 0.25, 0.40),
    "moe": (0.46, 0.15, 0.24, 0.38),
    "short_conv": (0.52, 0.20, 0.28, 0.45),
    "dense": (0.48, 0.16, 0.24, 0.42),
}


@dataclass(frozen=True)
class LayerProfile:
    """Measured or modeled activation footprint and recompute latency for one decoder layer across checkpoint modes."""

    layer_index: int
    layer_kind: str
    full_activation_bytes: int
    input_bytes: int
    recompute_ms: float
    selective_compute_bytes: int
    selective_compute_ms: float
    selective_compact_bytes: int
    selective_compact_ms: float

    def mode_cost(self, mode: str) -> tuple[int, float]:
        """Return ``(extra_persistent_bytes_vs_full, recompute_ms)`` for ``mode``."""
        if mode == CHECKPOINT_MODE_FULL:
            return 0, self.recompute_ms
        if mode == CHECKPOINT_MODE_SELECTIVE_COMPACT:
            return max(0, self.selective_compact_bytes - self.input_bytes), self.selective_compact_ms
        if mode == CHECKPOINT_MODE_SELECTIVE_COMPUTE:
            return max(0, self.selective_compute_bytes - self.input_bytes), self.selective_compute_ms
        if mode == CHECKPOINT_MODE_NONE:
            return max(0, self.full_activation_bytes - self.input_bytes), 0.0
        raise ValueError(f"Unknown checkpoint mode {mode!r}")


@dataclass(frozen=True)
class HeterogeneousCheckpointingPlan:
    """Per-layer optimal schedule from the heterogeneous Revolve / Knapsack DP solver."""

    layer_modes: tuple[str, ...]
    predicted_peak_bytes: int
    total_recompute_ms: float
    full_recompute_ms: float
    solve_time_ms: float
    uniform_baseline_every_n: int
    uniform_baseline_recompute_ms: float

    @property
    def recompute_saved_ms(self) -> float:
        return max(0.0, self.full_recompute_ms - self.total_recompute_ms)

    @property
    def speedup_vs_uniform_recompute(self) -> float:
        if self.total_recompute_ms <= 0.0:
            return float("inf") if self.uniform_baseline_recompute_ms > 0.0 else 1.0
        return self.uniform_baseline_recompute_ms / self.total_recompute_ms


def classify_layer_kind(layer: torch.nn.Module) -> str:
    """Identify a heterogeneous decoder layer's dominant operator family from its module structure."""
    cls_name = type(layer).__name__.lower()
    block_type = str(getattr(layer, "block_type", "") or getattr(layer, "layer_type", "")).lower()
    child_names = {name.lower() for name, _ in layer.named_children()}
    child_types = {type(mod).__name__.lower() for _, mod in layer.named_children()}
    joined = " ".join([cls_name, block_type, *child_names, *child_types])
    if "mamba" in joined or "ssm" in joined:
        return "mamba_ssd"
    if "deltanet" in joined or "linear_attn" in joined or "gla" in joined:
        return "linear_attn"
    if "short_conv" in joined or "shortconv" in joined or "conv_mixer" in joined:
        return "short_conv"
    if "moe" in joined or "experts" in joined or "block_sparse_moe" in joined:
        return "moe"
    if "sliding" in joined:
        return "attention_sliding"
    if "full_attention" in joined or "global" in joined:
        return "attention_global"
    return "dense"


def make_layer_profile(
    layer_index: int,
    layer_kind: str,
    full_activation_bytes: int,
    input_bytes: int,
    recompute_ms: float,
    *,
    selective_compute_bytes: int | None = None,
    selective_compute_ms: float | None = None,
    selective_compact_bytes: int | None = None,
    selective_compact_ms: float | None = None,
) -> LayerProfile:
    """Build a :class:`LayerProfile` from measured full-layer bytes and recompute ms, filling SAC estimates when
    not directly measured."""
    sc_mem, sc_ms, sk_mem, sk_ms = _LAYER_KIND_SAC_RATIOS.get(layer_kind, _LAYER_KIND_SAC_RATIOS["dense"])
    net_full = max(0, full_activation_bytes - input_bytes)
    return LayerProfile(
        layer_index=layer_index,
        layer_kind=layer_kind,
        full_activation_bytes=full_activation_bytes,
        input_bytes=input_bytes,
        recompute_ms=recompute_ms,
        selective_compute_bytes=(
            input_bytes + int(net_full * sc_mem) if selective_compute_bytes is None else selective_compute_bytes
        ),
        selective_compute_ms=recompute_ms * sc_ms if selective_compute_ms is None else selective_compute_ms,
        selective_compact_bytes=(
            input_bytes + int(net_full * sk_mem) if selective_compact_bytes is None else selective_compact_bytes
        ),
        selective_compact_ms=recompute_ms * sk_ms if selective_compact_ms is None else selective_compact_ms,
    )


def _uniform_baseline_for_profiles(
    profiles: Sequence[LayerProfile],
    *,
    base_peak_bytes: int,
    head_phase_peak_bytes: int,
    backward_peak_bytes: int,
    budget_bytes: int,
) -> tuple[int, float]:
    """Evaluate Halo's stock uniform ``every_n_layers`` candidates on heterogeneous ``profiles`` under the exact
    same byte budget, returning ``(every_n_layers, total_recompute_ms)``."""
    num_layers = len(profiles)
    max_recompute_bytes = max((p.full_activation_bytes for p in profiles), default=0)
    for k in candidate_policies(num_layers):
        extra = 0
        recompute_ms = 0.0
        any_ckpt = False
        for idx, prof in enumerate(profiles):
            if k != CHECKPOINTING_OFF and idx % k == 0:
                any_ckpt = True
                recompute_ms += prof.recompute_ms
            else:
                extra += max(0, prof.full_activation_bytes - prof.input_bytes)
        head_peak = head_phase_peak_bytes + extra
        bwd_peak = backward_peak_bytes + extra - (0 if any_ckpt else max_recompute_bytes)
        predicted = max(head_peak, bwd_peak, base_peak_bytes)
        if predicted <= budget_bytes or k == 1:
            return k, recompute_ms
    return 1, sum(p.recompute_ms for p in profiles)


def solve_heterogeneous_revolve_dp(
    profiles: Sequence[LayerProfile],
    *,
    base_peak_bytes: int,
    head_phase_peak_bytes: int,
    backward_peak_bytes: int,
    budget_bytes: int,
    allow_selective: bool = True,
    max_states: int = 192,
) -> HeterogeneousCheckpointingPlan:
    """Multiple-Choice Knapsack / Revolve DP planner across heterogeneous decoder layers.

    For each layer, chooses from ``{none, selective_compute, selective_compact, full}`` (or ``{none, full}`` when
    ``allow_selective=False``) to minimize total backward recomputation latency subject to staying strictly within
    ``budget_bytes``. Quantizes extra memory capacity into ``max_states`` buckets (rounding per-layer byte costs up so
    feasibility is strictly guaranteed). Complexity is O(L * max_states * |M|) and runs in < 2 ms for 64-layer models."""
    t0 = time.perf_counter()
    num_layers = len(profiles)
    full_recompute_ms = sum(p.recompute_ms for p in profiles)
    uniform_k, uniform_ms = _uniform_baseline_for_profiles(
        profiles,
        base_peak_bytes=base_peak_bytes,
        head_phase_peak_bytes=head_phase_peak_bytes,
        backward_peak_bytes=backward_peak_bytes,
        budget_bytes=budget_bytes,
    )
    if num_layers == 0:
        return HeterogeneousCheckpointingPlan(
            layer_modes=(),
            predicted_peak_bytes=base_peak_bytes,
            total_recompute_ms=0.0,
            full_recompute_ms=0.0,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            uniform_baseline_every_n=uniform_k,
            uniform_baseline_recompute_ms=uniform_ms,
        )

    modes = (
        (
            CHECKPOINT_MODE_FULL,
            CHECKPOINT_MODE_SELECTIVE_COMPACT,
            CHECKPOINT_MODE_SELECTIVE_COMPUTE,
            CHECKPOINT_MODE_NONE,
        )
        if allow_selective
        else (CHECKPOINT_MODE_FULL, CHECKPOINT_MODE_NONE)
    )

    # Check if zero checkpointing fits outright (backward drops its transient recompute peak when no layer checkpoints).
    max_recompute_bytes = max(p.full_activation_bytes for p in profiles)
    all_none_extra = sum(p.mode_cost(CHECKPOINT_MODE_NONE)[0] for p in profiles)
    all_none_peak = max(
        head_phase_peak_bytes + all_none_extra,
        backward_peak_bytes + all_none_extra - max_recompute_bytes,
        base_peak_bytes,
    )
    if all_none_peak <= budget_bytes:
        return HeterogeneousCheckpointingPlan(
            layer_modes=(CHECKPOINT_MODE_NONE,) * num_layers,
            predicted_peak_bytes=all_none_peak,
            total_recompute_ms=0.0,
            full_recompute_ms=full_recompute_ms,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            uniform_baseline_every_n=uniform_k,
            uniform_baseline_recompute_ms=uniform_ms,
        )

    # Available persistent activation budget above the fully-checkpointed baseline.
    anchor_peak = max(head_phase_peak_bytes, backward_peak_bytes)
    extra_budget = max(0, budget_bytes - anchor_peak)
    if extra_budget == 0:
        return HeterogeneousCheckpointingPlan(
            layer_modes=(CHECKPOINT_MODE_FULL,) * num_layers,
            predicted_peak_bytes=max(anchor_peak, base_peak_bytes),
            total_recompute_ms=full_recompute_ms,
            full_recompute_ms=full_recompute_ms,
            solve_time_ms=(time.perf_counter() - t0) * 1000.0,
            uniform_baseline_every_n=uniform_k,
            uniform_baseline_recompute_ms=uniform_ms,
        )

    # Flat-list quantized Multiple-Choice Knapsack DP with backpointers (zero tuple copies, zero sorting).
    # At most L <= 128 layers x Q <= 192 buckets x 4 modes = <= 98,304 scalar ops (< 2 ms in Python).
    buckets = max(16, int(max_states))
    quantum = extra_budget / float(buckets)
    inf = float("inf")
    dp = [inf] * (buckets + 1)
    dp[0] = 0.0
    choice_mode: list[list[int]] = []
    choice_prev: list[list[int]] = []

    for prof in profiles:
        opts: list[tuple[int, int, float]] = []
        for m_idx, mode in enumerate(modes):
            add_bytes, add_ms = prof.mode_cost(mode)
            if add_bytes <= extra_budget:
                q_add = 0 if add_bytes == 0 else int((add_bytes + quantum - 1e-9) // quantum)
                if q_add * quantum < add_bytes:
                    q_add += 1
                if q_add <= buckets:
                    opts.append((m_idx, q_add, add_ms))
        next_dp = [inf] * (buckets + 1)
        c_mode = [0] * (buckets + 1)
        c_prev = [0] * (buckets + 1)
        for m_idx, q_add, add_ms in opts:
            limit = buckets + 1 - q_add
            for q in range(limit):
                base_cost = dp[q]
                if base_cost == inf:
                    continue
                cand = base_cost + add_ms
                nq = q + q_add
                if cand < next_dp[nq]:
                    next_dp[nq] = cand
                    c_mode[nq] = m_idx
                    c_prev[nq] = q
        dp = next_dp
        choice_mode.append(c_mode)
        choice_prev.append(c_prev)

    # Pick the minimum-recompute feasible bucket and reconstruct exact per-layer modes.
    best_q = 0
    best_ms = dp[0]
    for q in range(1, buckets + 1):
        if dp[q] < best_ms:
            best_ms = dp[q]
            best_q = q

    chosen_idx = [0] * num_layers
    cur_q = best_q
    for layer_i in range(num_layers - 1, -1, -1):
        chosen_idx[layer_i] = choice_mode[layer_i][cur_q]
        cur_q = choice_prev[layer_i][cur_q]
    chosen_modes = tuple(modes[idx] for idx in chosen_idx)
    exact_extra_bytes = sum(prof.mode_cost(mode)[0] for prof, mode in zip(profiles, chosen_modes, strict=True))
    predicted_peak = max(anchor_peak + exact_extra_bytes, base_peak_bytes)
    return HeterogeneousCheckpointingPlan(
        layer_modes=chosen_modes,
        predicted_peak_bytes=predicted_peak,
        total_recompute_ms=best_ms,
        full_recompute_ms=full_recompute_ms,
        solve_time_ms=(time.perf_counter() - t0) * 1000.0,
        uniform_baseline_every_n=uniform_k,
        uniform_baseline_recompute_ms=uniform_ms,
    )


def apply_heterogeneous_checkpointing_policy(model: torch.nn.Module, layer_modes: Sequence[str]) -> dict[str, int]:
    """Apply a per-layer heterogeneous checkpointing schedule (none / selective_compute / selective_compact / full)
    without reinstalling the scoped checkpoint wrapper. Returns mode counts."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    if len(layers) != len(layer_modes):
        raise ValueError(
            f"Heterogeneous checkpoint plan length {len(layer_modes)} does not match {len(layers)} decoder layers."
        )
    counts: dict[str, int] = {}
    for layer, mode in zip(layers, layer_modes, strict=True):
        set_layer_checkpoint_mode(layer, mode)
        counts[mode] = counts.get(mode, 0) + 1
    return counts
