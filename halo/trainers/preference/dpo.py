# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (a copy is provided in APACHE-2.0.txt), as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Distributed DPO trainer: EP, TP and PP; CP unsupported (the Bradley-Terry loss needs full-sequence sums). Under
EP/TP the reference is not parallelized: use PEFT/LoRA or ``precompute_ref_log_probs``. PP is precompute-only and
interleaves the concat into pairs."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from datasets import IterableDataset
from trl import DPOTrainer
from trl.data_utils import is_conversational

from halo.data.completion_spans import completion_labels
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map, resolve_map_num_proc
from halo.data.pipeline.preferences import tokenize_preference_row
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.turn_markers import resolve_eos_token_ids
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, sequence_logprobs
from halo.model_loading.model_preparation import find_generation_config, resolve_build_config
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.pipeline_loss_adapter import (
    PipelineLossAdapter,
    interleave_halves,
    interleave_pairs,
    pair_count_normalizer,
    split_pairs,
    valid_pairs,
)
from halo.trainers.parallelism.pipeline_rules import (
    reject_missing_precomputed_reference,
    reject_positional_model_or_args,
    reject_pp_compute_metrics,
    reject_pp_ref_model,
)
from halo.trainers.preference.preference_rules import reject_dpo_pp_objective
from halo.trainers.preference.trl_preference import (
    TRLPreferenceMixin,
    _dpo_f_divergence_scores,
    _dpo_sequence_logps,
    _reference_adapter_context,
)
from halo.trainers.trl_dataset_prep import TRLDatasetPrepMixin

_CHUNKED_DPO_LOSS_TYPES = frozenset(
    {
        "sigmoid",
        "hinge",
        "ipo",
        "exo_pair",
        "nca_pair",
        "robust",
        "bco_pair",
        "sppo_hard",
        "aot",
        "aot_unpaired",
        "apo_zero",
        "apo_down",
        "discopop",
        "sft",
        "sigmoid_norm",
    }
)

# The preference tokenizer's columns, renamed to the ones TRL's DPO collator reads.
_TRL_TOKEN_COLUMNS = {
    "prompt_input_ids": "prompt_ids",
    "chosen_input_ids": "chosen_ids",
    "rejected_input_ids": "rejected_ids",
}


def _ipo_pair_loss(
    beta: float, chosen_scores: torch.Tensor, rejected_scores: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """IPO normalizes by the unshifted completion-token count, matching TRL's ``completion_mask.sum(dim=1)``."""
    counts = (labels != LABEL_IGNORE_INDEX).sum(dim=-1).clamp(min=1).float()
    chosen_counts, rejected_counts = split_pairs(counts)
    ipo_delta = chosen_scores / chosen_counts - rejected_scores / rejected_counts
    return (ipo_delta - 1 / (2 * beta)) ** 2


# ``(beta, chosen_scores, rejected_scores, labels) -> per-pair loss``, shared by the PP gate and the
# last-stage loss so the two cannot drift apart; score-only types drop the labels.
_PP_PAIR_LOSSES: dict[str, Callable[[float, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "sigmoid": lambda beta, chosen, rejected, labels: -F.logsigmoid(beta * (chosen - rejected)),
    "hinge": lambda beta, chosen, rejected, labels: torch.relu(1 - beta * (chosen - rejected)),
    "ipo": _ipo_pair_loss,
}


def _prompt_leaves_room(row: dict, max_length: int) -> bool:
    return len(row["prompt_ids"]) < max_length


def _resolve_turn_end_configs(model, args) -> tuple:
    """The policy's model and generation configs; for a model id, read from the checkpoint TRL's constructor loads."""
    if not isinstance(model, str):
        return getattr(model, "config", None), getattr(model, "generation_config", None)
    init_kwargs = getattr(args, "model_init_kwargs", None) or {}
    revision = init_kwargs.get("revision")
    trust_remote_code = init_kwargs.get("trust_remote_code", getattr(args, "trust_remote_code", False))
    return (
        resolve_build_config(model, revision=revision, trust_remote_code=trust_remote_code),
        find_generation_config(model, revision=revision),
    )


class DistributedDPOTrainer(TRLPreferenceMixin, DistributedTrainerMixin, TRLDatasetPrepMixin, DPOTrainer):
    _tag_names = ["trl", "dpo"]

    PP_REFUSAL = None
    # TRL concatenates chosen ⧺ rejected into one forward, so every MoE layer sees twice the rows.
    FORWARD_ROWS_PER_EXAMPLE = 2
    REFERENCE_COLUMNS = ("ref_chosen_logps", "ref_rejected_logps")
    LIGER_DISABLE_REASON = (
        "Disabling TRL's use_liger_kernel for DPO: TRL's chunked DPO log-prob path refuses the router "
        "aux loss and skips the family's head transform. Liger kernels are still applied at the model "
        "level by load_distributed_model."
    )

    def __init__(self, *args, **kwargs):
        # TRL tokenizes inside its constructor, before ``self.model`` exists, and the model config is where Gemma 4
        # lists the ``<turn|>`` that closes its turns.
        self._turn_end_configs = _resolve_turn_end_configs(
            get_ctor_arg(args, kwargs, "model", self.CTOR_POSITIONS),
            get_ctor_config(args, kwargs, self.CTOR_POSITIONS),
        )
        super().__init__(*args, **kwargs)

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        """Templated string rows tokenize as SMPO's do, each completion closed by the turn's own terminator: TRL's
        string path appends ``eos_token`` to any completion whose text does not end with it, a second terminator after
        ``<|im_end|>\\n`` or Gemma 4's ``<turn|>\\n``. Message rows keep TRL's path, and a split already holding the id
        columns, which ``evaluate(eval_dataset=...)`` hands back, is returned as it is."""
        first_row = next(iter(dataset))
        if set(_TRL_TOKEN_COLUMNS.values()).issubset(first_row):
            return dataset
        if is_conversational(first_row):
            return super()._prepare_dataset(dataset, processing_class, args, dataset_name)
        if "prompt" not in first_row:
            raise ValueError(
                f"DPO dataset '{dataset_name}' holds text rows without a 'prompt' column, so the completions cannot "
                "be split off. Pass message rows, or text rows with an explicit 'prompt'."
            )
        tokenizer = resolve_tokenizer(processing_class)
        # The collator cuts each sequence to ``max_length``, so no budget applies here.
        tokenize_kwargs = {
            "processing_class": tokenizer,
            "max_prompt_length": None,
            "max_completion_length": None,
            "truncation_mode": args.truncation_mode,
            "eos_token_ids": resolve_eos_token_ids(tokenizer, *self._turn_end_configs),
        }
        # As TRL drops them: under ``keep_start`` such a prompt leaves the collator no completion token to train.
        drops_full_prompts = args.max_length is not None and args.truncation_mode == "keep_start"
        if isinstance(dataset, IterableDataset):
            # Lazy, as TRL maps an iterable split: no rank waits on another for it.
            dataset = dataset.map(tokenize_preference_row, fn_kwargs=tokenize_kwargs).rename_columns(
                _TRL_TOKEN_COLUMNS
            )
            if not drops_full_prompts:
                return dataset
            return dataset.filter(_prompt_leaves_room, fn_kwargs={"max_length": args.max_length})
        num_proc = resolve_map_num_proc(args.dataset_num_proc)
        dataset = coordinated_map(
            dataset,
            tokenize_preference_row,
            num_proc=num_proc,
            desc=f"Tokenizing {dataset_name} dataset",
            fn_kwargs=tokenize_kwargs,
        ).rename_columns(_TRL_TOKEN_COLUMNS)
        if not drops_full_prompts:
            return dataset
        before = len(dataset)
        dataset = coordinated_filter(
            dataset,
            _prompt_leaves_room,
            desc=f"Dropping fully truncated {dataset_name} rows",
            num_proc=num_proc,
            fn_kwargs={"max_length": args.max_length},
        )
        report_rejected_rows(
            before,
            len(dataset),
            f"the {dataset_name} split's keep_start cut (a prompt filling max_length={args.max_length})",
        )
        return dataset

    def _reject_unsupported_pp_options(self, kwargs: dict) -> None:
        """Ctor parameters are read from ``kwargs`` only, since a positional argument would rebind TRL's ``model``
        slot."""
        reject_positional_model_or_args(kwargs)
        training_args = kwargs["args"]
        reject_pp_ref_model(kwargs.get("ref_model"), "ref_chosen_logps/ref_rejected_logps dataset columns")
        reject_missing_precomputed_reference(
            "DPO",
            training_args,
            kwargs.get("train_dataset"),
            kwargs.get("eval_dataset"),
            self.REFERENCE_COLUMNS,
        )
        reject_pp_compute_metrics(
            kwargs.get("compute_metrics"),
            (
                "TRL's DPO "
                "prediction_step hands metrics the RAW logits plane of the [chosen ⧺ rejected] "
                "concat (outputs.logits, paired with input_ids), and a pipeline cannot serve that "
                "convention. Its rows are interleaved [c0, r0, c1, r1, ...] so the concat's halves "
                "are not where a metric expects them; re-chunking them back would mis-slice a "
                "partial eval batch (the trailing inert rows are trimmed off the interleaved axis, "
                "which in concat order cuts into the chosen half); and the plane itself - "
                "[rows, max_length, vocab] - would be broadcast from the last stage to every rank "
                "in the chain. Any smaller tensor would be a different prediction than the non-PP "
                "path's. Evaluate on eval_loss alone, or compute the metric in a non-PP run."
            ),
        )
        reject_dpo_pp_objective(training_args, supported=_PP_PAIR_LOSSES)

    def _reference_settings(self) -> dict:
        """The collator's truncation and ``ld_alpha``'s reshaping of the summed reference log-probs."""
        return {
            "max_length": self.args.max_length,
            "truncation_mode": self.args.truncation_mode,
            "ld_alpha": self.ld_alpha,
        }

    def _pp_loss_adapter(self) -> PipelineLossAdapter:
        """``completion_mask`` rides ``pad_spec`` for full-length tensors; reference log-probs ship interleaved to stay
        row-aligned. ``pin_runner_columns=False`` because DPO's columns feed TRL's preference collator, which needs
        TRL's own signature set."""
        return PipelineLossAdapter(
            token_loss_fn=self._pp_dpo_token_loss,
            batch_transform=self._pp_dpo_batch_transform,
            normalizer=pair_count_normalizer,
            extra_target_keys=("ref_logps",),
            pad_spec={"completion_mask": 0},
            eval_normalizer=pair_count_normalizer,
            pin_runner_columns=False,
        )

    def _pp_dpo_batch_transform(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """``tensor_split`` of the concat would compare unrelated examples. Labels are the completion token ids at the
        positions TRL's ``shift_completion_mask`` scores."""
        input_ids = interleave_halves(batch["input_ids"])
        attention_mask = interleave_halves(batch["attention_mask"])
        completion_mask = interleave_halves(batch["completion_mask"])
        labels = completion_labels(input_ids, completion_mask)
        ref_logps = interleave_pairs(batch["ref_chosen_logps"].float(), batch["ref_rejected_logps"].float())
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "ref_logps": ref_logps,
        }

    def _pp_dpo_token_loss(self, logits: torch.Tensor, target: dict[str, torch.Tensor]) -> torch.Tensor:
        """Summed per-pair DPO losses over one interleaved microbatch; reproduces TRL's ``_compute_loss`` for the
        subset ``_reject_unsupported_pp_options`` gates on."""
        labels = target["labels"]
        seq_logps = sequence_logprobs(logits, labels)
        chosen_logps, rejected_logps = split_pairs(seq_logps)
        ref_chosen_logps, ref_rejected_logps = split_pairs(target["ref_logps"].float())
        chosen_scores = chosen_logps - ref_chosen_logps
        rejected_scores = rejected_logps - ref_rejected_logps
        pair_valid = valid_pairs(labels)

        loss = seq_logps.new_zeros(())
        for loss_type, loss_weight in zip(self.loss_types, self.loss_weights, strict=True):
            per_pair = _PP_PAIR_LOSSES[loss_type](self.beta, chosen_scores, rejected_scores, labels)
            loss = loss + (per_pair * pair_valid).sum() * loss_weight
        return loss

    def _compute_loss(self, model, inputs, return_outputs):
        if (
            return_outputs
            or not self._can_use_chunked_preference_head(model, inputs)
            or not set(self.loss_types).issubset(_CHUNKED_DPO_LOSS_TYPES)
        ):
            return super()._compute_loss(model, inputs, return_outputs)
        return self._chunked_dpo_loss(model, inputs)

    def _chunked_dpo_loss(self, model, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute exact DPO loss with zero-duplication shared-prefix tree packing and chunked head log-probs."""
        mode = "train" if self.model.training else "eval"
        device = self.accelerator.device
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        completion_mask = inputs["completion_mask"]
        shift_completion_mask = completion_mask[..., 1:]

        policy_out = self._chunked_preference_forward(
            model,
            input_ids,
            attention_mask,
            completion_mask,
            shared_prefix=True,
            compute_entropy=True,
            compute_mean_logits=True,
            compute_is_top1=True,
            compute_log_sum_sq_probs=bool(getattr(self, "use_weighting", False)),
            output_router_logits=bool(getattr(self, "aux_loss_enabled", False)),
        )
        per_token_logps = policy_out.per_token_logps
        logps = _dpo_sequence_logps(per_token_logps, shift_completion_mask, getattr(self, "ld_alpha", None))
        chosen_logps, rejected_logps = logps.chunk(2, dim=0)

        if self.precompute_ref_logps:
            ref_chosen_logps, ref_rejected_logps = inputs["ref_chosen_logps"], inputs["ref_rejected_logps"]
        else:
            ref_target = self.ref_model if self.ref_model is not None else self.model
            unwrapped_ref = self.accelerator.unwrap_model(ref_target)
            with torch.no_grad():
                if self.ref_model is None:
                    with _reference_adapter_context(unwrapped_ref):
                        ref_out = self._chunked_preference_forward(
                            ref_target, input_ids, attention_mask, completion_mask, shared_prefix=True
                        )
                else:
                    ref_out = self._chunked_preference_forward(
                        ref_target, input_ids, attention_mask, completion_mask, shared_prefix=True
                    )
            ref_logps = _dpo_sequence_logps(
                ref_out.per_token_logps, shift_completion_mask, getattr(self, "ld_alpha", None)
            )
            ref_chosen_logps, ref_rejected_logps = ref_logps.chunk(2, dim=0)

        chosen_logratios = chosen_logps - ref_chosen_logps
        rejected_logratios = rejected_logps - ref_rejected_logps
        chosen_scores, rejected_scores = _dpo_f_divergence_scores(
            chosen_logratios,
            rejected_logratios,
            getattr(self, "f_divergence_type", "reverse_kl"),
            getattr(self, "f_alpha_divergence_coef", 1.0),
        )
        delta_score = chosen_scores - rejected_scores

        loss = chosen_logps.new_zeros(())
        for loss_type, loss_weight in zip(self.loss_types, self.loss_weights, strict=True):
            if loss_type == "sigmoid":
                per_seq = -F.logsigmoid(self.beta * delta_score)
            elif loss_type == "hinge":
                per_seq = torch.relu(1.0 - self.beta * delta_score)
            elif loss_type == "ipo":
                c_mask, r_mask = completion_mask.chunk(2, dim=0)
                ipo_delta = chosen_scores / c_mask.sum(dim=1).clamp(min=1.0) - rejected_scores / r_mask.sum(
                    dim=1
                ).clamp(min=1.0)
                per_seq = (ipo_delta - 1.0 / (2.0 * self.beta)) ** 2
            elif loss_type == "exo_pair":
                eps = torch.tensor(self.label_smoothing, device=device)
                z = self.beta * delta_score
                per_seq = torch.sigmoid(z) * (F.logsigmoid(z) - torch.log1p(-eps)) + torch.sigmoid(-z) * (
                    F.logsigmoid(-z) - torch.log(eps)
                )
            elif loss_type == "nca_pair":
                cr, rr = self.beta * chosen_logratios, self.beta * rejected_logratios
                per_seq = -F.logsigmoid(cr) - 0.5 * F.logsigmoid(-cr) - 0.5 * F.logsigmoid(-rr)
            elif loss_type == "robust":
                z = self.beta * delta_score
                per_seq = (
                    -(1.0 - self.label_smoothing) * F.logsigmoid(z) + self.label_smoothing * F.logsigmoid(-z)
                ) / (1.0 - 2.0 * self.label_smoothing)
            elif loss_type == "bco_pair":
                per_seq = -F.logsigmoid(self.beta * chosen_logratios) - F.logsigmoid(-self.beta * rejected_logratios)
            elif loss_type == "sppo_hard":
                per_seq = (chosen_logratios - 0.5 / self.beta) ** 2 + (rejected_logratios + 0.5 / self.beta) ** 2
            elif loss_type == "aot":
                delta = (
                    torch.sort(chosen_logps - rejected_logps, dim=0).values
                    - torch.sort(ref_chosen_logps - ref_rejected_logps, dim=0).values
                )
                per_seq = (
                    -F.logsigmoid(self.beta * delta) * (1.0 - self.label_smoothing)
                    - F.logsigmoid(-self.beta * delta) * self.label_smoothing
                )
            elif loss_type == "aot_unpaired":
                delta = torch.sort(chosen_logratios, dim=0).values - torch.sort(rejected_logratios, dim=0).values
                per_seq = (
                    -F.logsigmoid(self.beta * delta) * (1.0 - self.label_smoothing)
                    - F.logsigmoid(-self.beta * delta) * self.label_smoothing
                )
            elif loss_type == "apo_zero":
                per_seq = (1.0 - torch.sigmoid(self.beta * chosen_logratios)) + torch.sigmoid(
                    self.beta * rejected_logratios
                )
            elif loss_type == "apo_down":
                per_seq = torch.sigmoid(self.beta * chosen_logratios) + (
                    1.0 - torch.sigmoid(self.beta * (chosen_logratios - rejected_logratios))
                )
            elif loss_type == "discopop":
                z = delta_score * self.beta
                mod = torch.sigmoid(z / self.args.discopop_tau)
                per_seq = -F.logsigmoid(z) * (1.0 - mod) + torch.exp(-z) * mod
            elif loss_type == "sft":
                c_mask, _ = shift_completion_mask.chunk(2, dim=0)
                c_logps, _ = per_token_logps.chunk(2, dim=0)
                per_seq = (-c_logps[c_mask.bool()].mean()).expand(c_logps.size(0))
            else:
                c_mask, r_mask = completion_mask.chunk(2, dim=0)
                delta = chosen_scores / c_mask.sum(dim=1).clamp(min=1.0) - rejected_scores / r_mask.sum(dim=1).clamp(
                    min=1.0
                )
                per_seq = -F.logsigmoid(self.beta * delta)

            if getattr(self, "use_weighting", False) and policy_out.log_sum_sq_probs is not None:
                comp_lens = shift_completion_mask.sum(dim=1).clamp_min(1)
                with torch.no_grad():
                    aligned = (per_token_logps - policy_out.log_sum_sq_probs) * shift_completion_mask
                weights = torch.exp(aligned.sum(dim=1) / comp_lens)
                cw, rw = weights.chunk(2, dim=0)
                per_seq = per_seq * (cw * rw)

            loss = loss + per_seq.mean() * loss_weight

        if getattr(self, "aux_loss_enabled", False) and policy_out.aux_loss is not None:
            aux_loss = policy_out.aux_loss
            loss = loss + self.router_aux_loss_coef * aux_loss
            self._metrics[mode]["aux_loss"].append(self.accelerator.gather_for_metrics(aux_loss).mean().item())

        if hasattr(self, "_metrics"):
            self._record_chunked_dpo_metrics(
                mode,
                inputs,
                shift_completion_mask,
                policy_out,
                chosen_logps,
                rejected_logps,
                chosen_logratios,
                rejected_logratios,
            )
        return loss

    def _record_chunked_dpo_metrics(
        self,
        mode: str,
        inputs: dict[str, torch.Tensor],
        shift_completion_mask: torch.Tensor,
        policy_out,
        chosen_logps: torch.Tensor,
        rejected_logps: torch.Tensor,
        chosen_logratios: torch.Tensor,
        rejected_logratios: torch.Tensor,
    ) -> None:
        gather = self.accelerator.gather_for_metrics
        if policy_out.entropy is not None:
            ent_sum = gather((policy_out.entropy.detach() * shift_completion_mask).sum()).sum()
            tok_sum = gather(shift_completion_mask.sum()).sum()
            self._metrics[mode]["entropy"].append((ent_sum / tok_sum).item() if tok_sum > 0 else 0.0)
        if mode == "train" and "attention_mask" in inputs:
            num_toks = gather(inputs["attention_mask"].sum()).sum().item()
            self._total_train_tokens = getattr(self, "_total_train_tokens", 0) + num_toks // getattr(
                self, "_tp_size", 1
            )
        if hasattr(self, "_total_train_tokens"):
            self._metrics[mode]["num_tokens"] = [self._total_train_tokens]
        chosen_mask, rejected_mask = shift_completion_mask.chunk(2, dim=0)
        if policy_out.mean_logits is not None:
            c_ml, r_ml = policy_out.mean_logits.detach().chunk(2, dim=0)
            c_sum = gather((c_ml * chosen_mask).sum()).sum().item()
            c_tok = gather(chosen_mask.sum()).sum().item()
            r_sum = gather((r_ml * rejected_mask).sum()).sum().item()
            r_tok = gather(rejected_mask.sum()).sum().item()
            self._metrics[mode]["logits/chosen"].append(c_sum / c_tok if c_tok > 0 else 0.0)
            self._metrics[mode]["logits/rejected"].append(r_sum / r_tok if r_tok > 0 else 0.0)
        if policy_out.is_top1 is not None:
            c_top1, _ = policy_out.is_top1.detach().chunk(2, dim=0)
            correct = gather((c_top1 & chosen_mask.bool()).sum()).sum()
            total = gather(chosen_mask.sum()).sum()
            self._metrics[mode]["mean_token_accuracy"].append((correct / total).item() if total > 0 else 0.0)
        chosen_rewards = self.beta * chosen_logratios.detach()
        rejected_rewards = self.beta * rejected_logratios.detach()
        self._metrics[mode]["rewards/chosen"].append(self.accelerator.gather(chosen_rewards).mean().item())
        self._metrics[mode]["rewards/rejected"].append(self.accelerator.gather(rejected_rewards).mean().item())
        self._metrics[mode]["rewards/accuracies"].append(
            self.accelerator.gather((chosen_rewards > rejected_rewards).float()).mean().item()
        )
        self._metrics[mode]["rewards/margins"].append(
            self.accelerator.gather(chosen_rewards - rejected_rewards).mean().item()
        )
        self._metrics[mode]["logps/chosen"].append(self.accelerator.gather(chosen_logps.detach()).mean().item())
        self._metrics[mode]["logps/rejected"].append(self.accelerator.gather(rejected_logps.detach()).mean().item())
