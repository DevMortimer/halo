"""The TRL DPO/KTO integration both preference trainers share. TRL's reference cache keys off rank-sharded parameter
hashes and a rank-0 Arrow file, both wrong under EP/TP or per-node storage, so the sweep runs on the DP axis and every
rank attaches the columns in memory."""

from __future__ import annotations

import logging
import math
import sys
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from datasets import Dataset, concatenate_datasets
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from trl.models.utils import _ForwardRedirection
from trl.trainer.utils import (
    entropy_from_logits,
    hash_module,
    selective_log_softmax,
    selective_log_softmax_and_entropy,
)

from halo.checkpoint.format import REFERENCE_LOGPS_FILE
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.kernels.head_logprobs import LowRankDelta
from halo.kernels.logprobs import selective_logprobs
from halo.kernels.prefix_tree import (
    SHARED_PREFIX_PLAN_KEY,
    SharedPrefixBatch,
    chunked_head_logprobs_and_stats,
    gather_hidden_fp32,
    pack_shared_prefix_rows,
    shared_prefix_backbone_mask,
    shared_prefix_enabled,
)
from halo.models.attention.tree import install_shared_prefix_attention
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.training_args_overrides import disable_trl_liger
from halo.trainers.head_projection import HeadProjector, OutputEmbedding, resolve_output_embedding
from halo.trainers.preference.preference_rules import reject_policy_from_checkpoint_without_resume
from halo.trainers.reference_logps import (
    LOGPROB_PRECISION_KEY,
    ReferenceLogpsMixin,
    is_reference_entry,
    is_token_type,
    reference_regeneration_steps,
    token_digest,
)

logger = logging.getLogger(__name__)

_PREFERENCE_VISION_KEYS = frozenset(
    {"pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "pixel_attention_mask", "image_sizes"}
)


def _router_aux_loss(base_model, outputs) -> torch.Tensor | None:
    aux = getattr(outputs, "aux_loss", None)
    if aux is not None:
        return aux
    router_logits = getattr(outputs, "router_logits", None)
    if not router_logits:
        return None
    mod = sys.modules.get(type(base_model).__module__)
    fn = getattr(mod, "load_balancing_loss_func", None)
    cfg = getattr(base_model, "config", None)
    num_experts = getattr(cfg, "num_experts", None) or getattr(cfg, "num_local_experts", None)
    top_k = getattr(cfg, "num_experts_per_tok", None)
    if fn is None or num_experts is None or top_k is None:
        return None
    return fn(router_logits, num_experts, top_k, None)


def _dpo_sequence_logps(
    per_token_logps: torch.Tensor, shift_completion_mask: torch.Tensor, ld_alpha: float | None
) -> torch.Tensor:
    if ld_alpha is None:
        return per_token_logps.sum(dim=1)
    comp_pos = shift_completion_mask.cumsum(dim=1)
    comp_lens = shift_completion_mask.sum(dim=1).long()
    chosen_lens, rejected_lens = comp_lens.chunk(2, dim=0)
    shared_lens = torch.minimum(chosen_lens, rejected_lens).repeat(2).unsqueeze(1)
    shared_mask = (comp_pos > 0) & (comp_pos <= shared_lens)
    tail_mask = comp_pos > shared_lens
    return (per_token_logps * shared_mask).sum(dim=1) + ld_alpha * (per_token_logps * tail_mask).sum(dim=1)


def _dpo_f_divergence_scores(
    chosen_logratios: torch.Tensor,
    rejected_logratios: torch.Tensor,
    f_divergence_type: str,
    f_alpha_divergence_coef: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if f_divergence_type == "reverse_kl":
        return chosen_logratios, rejected_logratios
    if f_divergence_type == "forward_kl":
        return 1.0 - torch.exp(-chosen_logratios), 1.0 - torch.exp(-rejected_logratios)
    if f_divergence_type == "js_divergence":
        return math.log(2) + F.logsigmoid(chosen_logratios), math.log(2) + F.logsigmoid(rejected_logratios)
    if f_divergence_type == "alpha_divergence":
        if abs(f_alpha_divergence_coef - 1.0) < 1e-6:
            return chosen_logratios, rejected_logratios
        coef = 1.0 / (f_alpha_divergence_coef - 1.0)
        t_c = torch.clamp((f_alpha_divergence_coef - 1.0) * chosen_logratios.float(), max=80.0)
        t_r = torch.clamp((f_alpha_divergence_coef - 1.0) * rejected_logratios.float(), max=80.0)
        return (torch.exp(t_c) - 1.0) * coef, (torch.exp(t_r) - 1.0) * coef
    raise ValueError(f"Unknown f_divergence_type: {f_divergence_type}")


@contextmanager
def _reference_adapter_context(model):
    if isinstance(model, PeftModel):
        peft_cfg = getattr(model, "peft_config", {}) or {}
        if "ref" in peft_cfg:
            prev = model.active_adapter
            model.set_adapter("ref")
            try:
                yield
            finally:
                model.set_adapter(prev)
            return
        with model.disable_adapter():
            yield
        return
    with nullcontext():
        yield


@dataclass(frozen=True)
class PreferenceChunkedOutput:
    """Chunked preference forward outputs aligned to [B, T - 1] without materializing [B, T, V] logits."""

    per_token_logps: torch.Tensor
    entropy: torch.Tensor | None = None
    mean_logits: torch.Tensor | None = None
    is_top1: torch.Tensor | None = None
    log_sum_sq_probs: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    used_shared_prefix: bool = False


def _trailing_completion_widths(
    attention_mask: torch.Tensor | None, completion_mask: torch.Tensor
) -> list[int] | None:
    """Return per-row completion widths when every row's shifted completion mask is a single contiguous trailing span."""
    shift_mask = completion_mask[:, 1:].bool()
    comp_counts = shift_mask.sum(dim=1)
    if attention_mask is None:
        end_cols = torch.full_like(comp_counts, shift_mask.size(1))
    else:
        attn_shift = attention_mask[:, 1:].bool()
        cols = torch.arange(attn_shift.size(1), device=shift_mask.device)
        end_cols = torch.where(attn_shift, cols + 1, 0).amax(dim=1)
    first_cols = torch.argmax(shift_mask.int(), dim=1)
    expected = torch.where(comp_counts > 0, end_cols - first_cols, 0)
    cols = torch.arange(shift_mask.size(1), device=shift_mask.device)
    in_span = (cols.unsqueeze(0) >= first_cols.unsqueeze(1)) & (cols.unsqueeze(0) < end_cols.unsqueeze(1))
    valid = (comp_counts == 0) | ((expected == comp_counts) & (shift_mask == in_span).all(dim=1))
    summary = torch.cat([valid.all().long().unsqueeze(0), comp_counts.long()]).cpu().tolist()
    if not summary[0]:
        return None
    return summary[1:]


def _scatter_packed_rows(
    flat_values: torch.Tensor,
    row_widths: list[int],
    shift_completion_mask: torch.Tensor,
) -> torch.Tensor:
    """Place flat per-row completion values back into [B, T - 1] at each row's active completion positions."""
    batch_size, seq_len = shift_completion_mask.shape
    out = torch.zeros((batch_size, seq_len), dtype=flat_values.dtype, device=flat_values.device)
    if flat_values.numel() == 0:
        return out
    mask_bool = shift_completion_mask.bool()
    row_starts = torch.argmax(mask_bool.int(), dim=1)
    parts = flat_values.split(row_widths)
    row_indices: list[torch.Tensor] = []
    col_indices: list[torch.Tensor] = []
    kept_parts: list[torch.Tensor] = []
    for row_idx, (part, w) in enumerate(zip(parts, row_widths, strict=True)):
        if w == 0:
            continue
        start = row_starts[row_idx]
        cols = torch.arange(w, device=flat_values.device, dtype=torch.long) + start
        row_indices.append(torch.full((w,), row_idx, device=flat_values.device, dtype=torch.long))
        col_indices.append(cols)
        kept_parts.append(part)
    if not kept_parts:
        return out
    flat_idx = torch.cat(row_indices) * seq_len + torch.cat(col_indices)
    return out.view(-1).scatter(0, flat_idx, torch.cat(kept_parts)).view(batch_size, seq_len)


def _head_logprobs_stats(
    head: HeadProjector,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    compute_entropy: bool = False,
    compute_mean_logits: bool = False,
    compute_is_top1: bool = False,
    compute_log_sum_sq_probs: bool = False,
):
    scaled, *dropped = head.head_inputs(hidden)
    bias = head.bias
    for adapter in head.adapters:
        if adapter.lora_b_bias is not None:
            scaled_bias = adapter.lora_b_bias * adapter.scaling
            bias = scaled_bias if bias is None else bias + scaled_bias
    low_rank = [
        LowRankDelta(x, adapter.lora_a, adapter.lora_b, adapter.scaling)
        for adapter, x in zip(head.adapters, dropped, strict=True)
    ]
    return chunked_head_logprobs_and_stats(
        scaled,
        head.weight,
        targets,
        bias,
        1.0,
        logit_scale=head.transform.logit_scale,
        softcap=head.transform.softcap,
        compute_entropy=compute_entropy,
        compute_mean_logits=compute_mean_logits,
        compute_is_top1=compute_is_top1,
        compute_log_sum_sq_probs=compute_log_sum_sq_probs,
        low_rank=low_rank,
    )


def _fp32_logprobs_and_entropy(logits, index, entropy_requires_grad=True, temperature=1.0, row_mask=None):
    """TRL's ``selective_log_softmax_and_entropy`` with its log-probs from :func:`selective_logprobs`."""
    if temperature != 1.0:
        logits = logits / temperature
    logps = selective_logprobs(logits, index, row_mask=row_mask)
    with torch.set_grad_enabled(entropy_requires_grad and torch.is_grad_enabled()):
        entropy = entropy_from_logits(logits)
    if row_mask is not None:
        entropy = entropy.masked_fill(row_mask == 0, 0.0)
    return logps, entropy


# (the name TRL's trainer modules import a log-prob function under, TRL's function, its fp32 stand-in).
_FP32_REBINDS = (
    (selective_log_softmax.__name__, selective_log_softmax, selective_logprobs),
    (selective_log_softmax_and_entropy.__name__, selective_log_softmax_and_entropy, _fp32_logprobs_and_entropy),
)


@contextmanager
def _fp32_logprobs(trl_method: Callable) -> Iterator[None]:
    """Rebind TRL's log-prob functions to their fp32 stand-ins in the globals ``trl_method`` resolves
    them from, while the block runs."""
    namespace = trl_method.__func__.__globals__
    if all(namespace.get(name) is fp32 for name, _, fp32 in _FP32_REBINDS):
        # An enclosing call already rebound them and restores them on exit.
        yield
        return
    stale = [name for name, trl_fn, _ in _FP32_REBINDS if namespace.get(name) is not trl_fn]
    if stale:
        raise RuntimeError(
            f"{trl_method.__qualname__} no longer reads TRL's {', '.join(stale)} from "
            f"{namespace.get('__name__')}, so its log-probs cannot be routed through the fp32 path. "
            f"Re-audit TRLPreferenceMixin against the installed TRL."
        )
    for name, _, fp32 in _FP32_REBINDS:
        namespace[name] = fp32
    try:
        yield
    finally:
        for name, trl_fn, _ in _FP32_REBINDS:
            namespace[name] = trl_fn


def _trl_trainer_class(cls: type) -> type | None:
    return next(
        (base for base in cls.__mro__ if base.__module__.startswith("trl.") and "__init__" in vars(base)), None
    )


def _attach_reference_columns(dataset: Dataset, columns: Mapping[str, torch.Tensor]) -> Dataset:
    appended = Dataset.from_dict({name: values.float().numpy() for name, values in columns.items()})
    return concatenate_datasets([dataset, appended], axis=1)


class TRLPreferenceMixin(ReferenceLogpsMixin):
    """Listed first in the bases: ahead of ``DistributedTrainerMixin`` so its checkpoint hook wins, ahead of the TRL
    base so the fp32 rebinds wrap TRL's loss and reference pass. A subclass declares ``REFERENCE_COLUMNS``,
    ``LIGER_DISABLE_REASON`` and ``_reference_settings``."""

    # Recorded in every saved reference split, so one summed at another precision is not reused on resume.
    LOGPROB_PRECISION: ClassVar[str] = "float32"
    # The columns TRL's reference sweep writes, in its output order; present in a dataset, the sweep is skipped.
    REFERENCE_COLUMNS: ClassVar[tuple[str, ...]]
    LIGER_DISABLE_REASON: ClassVar[str]
    CTOR_POSITIONS: ClassVar[dict[str, int]]
    # TRL's loss adds the router aux term itself and neither trainer overrides it.
    ROUTER_AUX_LOSS_ADDED_BY = "trl_loss"
    # The (split name, batch size) TRL's constructor asked to sweep, until the model is wrapped; None once swept.
    _deferred_reference_splits: list[tuple[str, int]] | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        trl_trainer = _trl_trainer_class(cls)
        if trl_trainer is not None:
            cls.CTOR_POSITIONS = resolve_ctor_positions(trl_trainer, "model", "args", "ref_model")

    def __init__(self, *args, **kwargs):
        # Must precede _init_distributed_config.
        disable_trl_liger(get_ctor_config(args, kwargs, self.CTOR_POSITIONS), self.LIGER_DISABLE_REASON)
        self._init_reference_resume(kwargs)
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=self.CTOR_POSITIONS)
        self._validate_reference_model(get_ctor_arg(args, kwargs, "ref_model", self.CTOR_POSITIONS))
        self._deferred_reference_splits = []
        with self._trl_reference_hash_skipped():
            super().__init__(*args, **kwargs)
        # TRL builds its own reference inside __init__ when none is passed, the model is not PEFT-wrapped and
        # precompute_ref_log_probs is off.
        self._validate_held_reference_model()
        self._configure_distributed_modes()
        self._sweep_deferred_reference_splits()

    def _preference_forward_redirection(self) -> _ForwardRedirection:
        fr = getattr(self, "_forward_redirection", None)
        if fr is None:
            fr = _ForwardRedirection()
            self._forward_redirection = fr
        return fr

    def _resolve_preference_output_embedding(self, unwrapped_model) -> OutputEmbedding | None:
        base = base_transformers_model(unwrapped_model)
        if getattr(base, "is_prompt_learning", False):
            return None
        cache = getattr(self, "_preference_output_embeddings", None)
        if cache is None:
            cache = self._preference_output_embeddings = weakref.WeakKeyDictionary()
        if base in cache:
            return cache[base]
        try:
            backbone = hidden_state_backbone(unwrapped_model)
            if backbone is None:
                cache[base] = None
                return None
            transform = resolve_head_transform(base)
            resolved = resolve_output_embedding(base, transform)
        except (ValueError, TypeError, AttributeError):
            resolved = None
        cache[base] = resolved
        return resolved

    def _unwrap_preference_model(self, model):
        unwrap = getattr(getattr(self, "accelerator", None), "unwrap_model", None)
        return unwrap(model) if callable(unwrap) else model

    def _can_use_chunked_preference_head(self, model, inputs: Mapping[str, torch.Tensor]) -> bool:
        if any(inputs.get(key) is not None for key in _PREFERENCE_VISION_KEYS):
            return False
        if "input_ids" not in inputs or "completion_mask" not in inputs:
            return False
        unwrapped = self._unwrap_preference_model(model)
        return self._resolve_preference_output_embedding(unwrapped) is not None

    def _chunked_preference_forward(
        self,
        model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        completion_mask: torch.Tensor,
        *,
        shared_prefix: bool = True,
        compute_entropy: bool = False,
        compute_mean_logits: bool = False,
        compute_is_top1: bool = False,
        compute_log_sum_sq_probs: bool = False,
        output_router_logits: bool = False,
        prepacked: SharedPrefixBatch | None = None,
    ) -> PreferenceChunkedOutput:
        """Compute exact fp32 per-token preference log-probs from hidden states without [B, T, V] logits."""
        unwrapped = self._unwrap_preference_model(model)
        return self._preference_forward_redirection()(
            model,
            unwrapped,
            self._chunked_preference_forward_impl,
            unwrapped,
            input_ids,
            attention_mask,
            completion_mask,
            shared_prefix,
            compute_entropy,
            compute_mean_logits,
            compute_is_top1,
            compute_log_sum_sq_probs,
            output_router_logits,
            prepacked,
        )

    def _chunked_preference_forward_impl(
        self,
        unwrapped_model,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        completion_mask: torch.Tensor,
        shared_prefix: bool,
        compute_entropy: bool,
        compute_mean_logits: bool,
        compute_is_top1: bool,
        compute_log_sum_sq_probs: bool,
        output_router_logits: bool,
        prepacked: SharedPrefixBatch | None,
    ) -> PreferenceChunkedOutput:
        embedding = self._resolve_preference_output_embedding(unwrapped_model)
        if embedding is None:
            raise RuntimeError("Chunked preference forward called on a model without a resolvable output embedding.")
        head = embedding.projector()
        backbone = hidden_state_backbone(unwrapped_model)
        base = base_transformers_model(unwrapped_model)
        shift_mask = completion_mask[:, 1:]

        packed = prepacked
        if (
            packed is None
            and shared_prefix
            and shared_prefix_enabled()
            and install_shared_prefix_attention(unwrapped_model)
        ):
            comp_widths = _trailing_completion_widths(attention_mask, completion_mask)
            if comp_widths is not None:
                packed = pack_shared_prefix_rows(input_ids, attention_mask, comp_widths)

        extra_kwargs: dict = {}
        if output_router_logits:
            extra_kwargs["output_router_logits"] = True

        if packed is not None and install_shared_prefix_attention(unwrapped_model):
            bump_forward_generation()
            outputs = backbone(
                input_ids=packed.input_ids,
                attention_mask=shared_prefix_backbone_mask(getattr(base, "config", None)),
                position_ids=packed.position_ids,
                use_cache=False,
                **extra_kwargs,
                **{SHARED_PREFIX_PLAN_KEY: packed.plan},
            )
            scored_hidden = gather_hidden_fp32(outputs.last_hidden_state, packed.hidden_index)
            stats = _head_logprobs_stats(
                head,
                scored_hidden,
                packed.target_ids,
                compute_entropy=compute_entropy,
                compute_mean_logits=compute_mean_logits,
                compute_is_top1=compute_is_top1,
                compute_log_sum_sq_probs=compute_log_sum_sq_probs,
            )
            per_token_logps = _scatter_packed_rows(stats.logprobs, packed.row_widths, shift_mask)
            entropy = (
                _scatter_packed_rows(stats.entropy, packed.row_widths, shift_mask)
                if stats.entropy is not None
                else None
            )
            mean_logits = (
                _scatter_packed_rows(stats.mean_logits, packed.row_widths, shift_mask)
                if stats.mean_logits is not None
                else None
            )
            is_top1 = (
                _scatter_packed_rows(stats.is_top1, packed.row_widths, shift_mask)
                if stats.is_top1 is not None
                else None
            )
            log_sum_sq_probs = (
                _scatter_packed_rows(stats.log_sum_sq_probs, packed.row_widths, shift_mask)
                if stats.log_sum_sq_probs is not None
                else None
            )
            return PreferenceChunkedOutput(
                per_token_logps=per_token_logps,
                entropy=entropy,
                mean_logits=mean_logits,
                is_top1=is_top1,
                log_sum_sq_probs=log_sum_sq_probs,
                aux_loss=_router_aux_loss(base, outputs) if output_router_logits else None,
                used_shared_prefix=True,
            )

        bump_forward_generation()
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            **extra_kwargs,
        )
        shift_hidden = outputs.last_hidden_state[:, :-1, :]
        shift_targets = input_ids[:, 1:]
        stats = _head_logprobs_stats(
            head,
            shift_hidden,
            shift_targets,
            compute_entropy=compute_entropy,
            compute_mean_logits=compute_mean_logits,
            compute_is_top1=compute_is_top1,
            compute_log_sum_sq_probs=compute_log_sum_sq_probs,
        )
        mask_bool = shift_mask.bool()
        per_token_logps = stats.logprobs.masked_fill(~mask_bool, 0.0)
        entropy = stats.entropy.masked_fill(~mask_bool, 0.0) if stats.entropy is not None else None
        mean_logits = stats.mean_logits.masked_fill(~mask_bool, 0.0) if stats.mean_logits is not None else None
        is_top1 = stats.is_top1 & mask_bool if stats.is_top1 is not None else None
        log_sum_sq_probs = (
            stats.log_sum_sq_probs.masked_fill(~mask_bool, 0.0) if stats.log_sum_sq_probs is not None else None
        )
        return PreferenceChunkedOutput(
            per_token_logps=per_token_logps,
            entropy=entropy,
            mean_logits=mean_logits,
            is_top1=is_top1,
            log_sum_sq_probs=log_sum_sq_probs,
            aux_loss=_router_aux_loss(base, outputs) if output_router_logits else None,
            used_shared_prefix=False,
        )

    def compute_ref_log_probs(self, model, inputs):
        if self._can_use_chunked_preference_head(model, inputs):
            unwrapped = self._unwrap_preference_model(model)
            adapter_ctx = (
                _reference_adapter_context(unwrapped) if getattr(self, "ref_model", None) is None else nullcontext()
            )
            with torch.no_grad(), adapter_ctx:
                out = self._chunked_preference_forward(
                    model,
                    inputs["input_ids"],
                    inputs.get("attention_mask"),
                    inputs["completion_mask"],
                    shared_prefix=True,
                )
            shift_mask = inputs["completion_mask"][:, 1:]
            per_token_logps = out.per_token_logps
            if hasattr(self, "calculate_KL"):
                completion_logps = per_token_logps.sum(dim=-1)
                kl_logps = None
                if self.calculate_KL:
                    with torch.no_grad(), adapter_ctx:
                        kl_out = self._chunked_preference_forward(
                            model,
                            inputs["KL_input_ids"],
                            inputs.get("KL_attention_mask"),
                            inputs["KL_completion_mask"],
                            shared_prefix=True,
                        )
                    kl_logps = kl_out.per_token_logps.sum(dim=-1)
                return completion_logps, kl_logps
            ref_logps = _dpo_sequence_logps(per_token_logps, shift_mask, getattr(self, "ld_alpha", None))
            return ref_logps.chunk(2, dim=0)
        trl_compute_ref_log_probs = super().compute_ref_log_probs
        with _fp32_logprobs(trl_compute_ref_log_probs):
            return trl_compute_ref_log_probs(model, inputs)

    def _init_reference_resume(self, kwargs: dict) -> None:
        reject_policy_from_checkpoint_without_resume(kwargs)
        self._init_reference_state(
            given="resume_checkpoint" in kwargs,
            checkpoint=kwargs.pop("resume_checkpoint", None),
            policy_from_checkpoint=kwargs.pop("policy_from_checkpoint", False),
        )

    @contextmanager
    def _trl_reference_hash_skipped(self) -> Iterator[None]:
        """With ``precompute_ref_log_probs`` on, TRL hashes the whole reference in ``__init__``, a CPU copy of every
        tensor on every rank and a raise on a DTensor (TP), only to key the sweep this mixin replaces."""
        trl_module = _trl_trainer_class(type(self)).__module__
        namespace = vars(sys.modules[trl_module])
        hash_fn = hash_module.__name__
        if namespace.get(hash_fn) is not hash_module:
            raise RuntimeError(
                f"{trl_module} no longer binds TRL's {hash_fn}, so its construction-time "
                f"reference hash cannot be skipped. Re-audit TRLPreferenceMixin "
                f"against the installed TRL."
            )
        namespace[hash_fn] = lambda module: None
        try:
            yield
        finally:
            namespace[hash_fn] = hash_module

    def _reference_columns(self) -> tuple[str, ...]:
        return self.REFERENCE_COLUMNS

    def _sweep_deferred_reference_splits(self) -> None:
        """COLLECTIVE. Runs the sweeps TRL's constructor asked for, in TRL's order, once the model is wrapped: the
        sweep then computes at the training forward's dtype, where fp32 masters reach an unwrapped forward as fp32
        and DeepEP's combine rejects them."""
        recorded = self._deferred_reference_splits
        self._deferred_reference_splits = None
        if not recorded:
            return
        if isinstance(self.eval_dataset, dict):
            held = ["train", *self.eval_dataset]
        else:
            held = ["train"] if self.eval_dataset is None else ["train", "eval"]
        if [name for name, _ in recorded] != held:
            raise RuntimeError(
                f"TRL's constructor asked to sweep {[name for name, _ in recorded]}, not the splits {held} the "
                f"trainer holds, so the deferred sweep cannot pair them. Re-audit TRLPreferenceMixin against the "
                f"installed TRL."
            )
        splits = iter(recorded)

        def sweep(dataset):
            name, batch_size = next(splits)
            return self._precompute_ref_logps(dataset, name, batch_size)

        self.train_dataset = sweep(self.train_dataset)
        if isinstance(self.eval_dataset, dict):
            self.eval_dataset = {name: sweep(dataset) for name, dataset in self.eval_dataset.items()}
        elif self.eval_dataset is not None:
            self.eval_dataset = sweep(self.eval_dataset)

    def _precompute_ref_logps(self, dataset, name, batch_size):
        needed = self._reference_columns()
        carries_columns = all(column in (dataset.column_names or []) for column in needed)
        if self._deferred_reference_splits is not None:
            # Refused before the model is wrapped.
            if not carries_columns:
                self._reject_presharded_sweep()
            self._deferred_reference_splits.append((name, batch_size))
            return dataset
        if carries_columns:
            if is_global_main_process():
                logger.info(f"Dataset '{name}' already carries {needed}; skipping the reference sweep.")
            return dataset
        self._reject_presharded_sweep()
        if name in self._reference_logps_by_split:
            raise ValueError(
                f"Two precomputed datasets share the name '{name}' (an eval_dataset key 'train'?), so "
                f"their reference log-probs would share one {REFERENCE_LOGPS_FILE} entry. Rename it."
            )
        self._verify_reference_resume_context()
        identity = self._reference_split_identity(
            dataset, name, {**self._reference_settings(), LOGPROB_PRECISION_KEY: self.LOGPROB_PRECISION}
        )
        restored = self._restore_reference_split(dataset, name, needed, identity)
        if restored is not None:
            return restored
        columns = self._sweep_reference_logps(dataset, name, batch_size, needed)
        attached = _attach_reference_columns(dataset, columns)
        self._remember_reference_split(name, identity, {"columns": columns}, attached)
        return attached

    def _reject_presharded_sweep(self) -> None:
        if self._dataset_presharded:
            raise ValueError(
                "precompute_ref_log_probs=True is not supported with a pre-sharded dataset: each "
                "rank holds a DIFFERENT shard, but the sweep gathers one set of reference log-probs "
                "in dataset order and every rank attaches it to its own rows - so every non-zero "
                "data-parallel rank would train on rank 0's log-probs. Load the dataset unsharded, or "
                "precompute the ref_chosen_logps/ref_rejected_logps (ref_logps for KTO) columns into "
                "the dataset before sharding it."
            )

    def _sweep_reference_logps(self, dataset, name: str, batch_size: int, needed) -> dict[str, torch.Tensor]:
        """TRL's sweep, gathering reference outputs into ordered rows on the DP axis."""
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            shuffle=False,
        )
        model = self.ref_model if self.ref_model is not None else self.model
        parts: dict[str, list[torch.Tensor]] = {column: [] for column in needed}
        with self.data_parallel_sweep():
            for batch in tqdm(self.accelerator.prepare(loader), desc=f"Computing reference log probs for {name}"):
                outputs = tuple(value for value in self.compute_ref_log_probs(model, batch) if value is not None)
                for column, value in zip(needed, self.accelerator.gather_for_metrics(outputs), strict=True):
                    parts[column].append(value.float().cpu())
        return {column: torch.cat(chunks) for column, chunks in parts.items()}

    def _reference_input_digests(self, dataset, name: str) -> dict[str, str]:
        self._set_signature_columns_if_needed()
        schema = dataset.features.arrow_schema
        columns = [
            column
            for column in self._signature_columns
            if column in dataset.column_names and is_token_type(schema.field(column).type)
        ]
        if not columns:
            raise RuntimeError(
                f"None of TRL's signature columns {self._signature_columns} is a token-id column of "
                f"the '{name}' dataset ({dataset.column_names}), so its reference log-probs could not "
                "be matched to its rows on resume."
            )
        return {column: token_digest(dataset, column) for column in columns}

    def _reference_payload_mismatch(self, entry: Mapping, dataset: Dataset, needed: Sequence[str]) -> str | None:
        columns = entry.get("columns")
        if not isinstance(columns, Mapping):
            return "its reference columns are malformed"
        missing = [column for column in needed if column not in columns]
        if missing:
            return f"it lacks {missing}, carrying only {sorted(columns)} (a changed loss_type?)"
        malformed = [
            column
            for column in needed
            if not isinstance(columns[column], torch.Tensor) or tuple(columns[column].shape) != (len(dataset),)
        ]
        return f"its {malformed} do not hold one value per row" if malformed else None

    def _reference_mismatch_refusal(self, name: str, entry: object, identity: Mapping, mismatch: str) -> str:
        """A split summed at another precision names only the regeneration: no setting selects it."""
        ours = identity["settings"][LOGPROB_PRECISION_KEY]
        if not is_reference_entry(entry) or entry["settings"].get(LOGPROB_PRECISION_KEY) == ours:
            return super()._reference_mismatch_refusal(name, entry, identity, mismatch)
        return (
            f"Regenerate the '{name}' reference log-probs for this run: "
            f"{reference_regeneration_steps(self._reference_resume_checkpoint)}. The saved ones in "
            f"{self._reference_saved_path} were summed at "
            f"{entry['settings'].get(LOGPROB_PRECISION_KEY, 'unrecorded')} precision, and this run sums them in "
            f"{ours}, which no setting changes."
        )

    def _attach_reference_payload(self, dataset: Dataset, entry: Mapping, needed: Sequence[str]) -> Dataset:
        return _attach_reference_columns(dataset, {column: entry["columns"][column] for column in needed})

    def _remember_reference_split(self, name: str, identity: Mapping, payload: Mapping, dataset: Dataset) -> None:
        columns = {column: payload["columns"][column] for column in self._reference_columns()}
        super()._remember_reference_split(name, identity, {"columns": columns}, dataset)

    def _compute_loss(self, model, inputs, return_outputs):
        trl_compute_loss = super()._compute_loss
        with _fp32_logprobs(trl_compute_loss):
            return trl_compute_loss(model, inputs, return_outputs)
