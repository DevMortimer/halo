"""The fused loss for a multimodal wrapper whose own forward runs the head: Gemma 4's ``Gemma4ForConditionalGeneration``
builds the ``[B, S, vocab]`` logits and the softcap over them before its loss, and the applier Liger resolves through
the text config patches a ``*ForCausalLM`` the wrapper never instantiates."""

from __future__ import annotations

import functools
import inspect
from types import MethodType

import torch
import torch.nn as nn
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.modeling_utils import slice_logits_to_keep

from halo.model_loading.liger.cross_entropy import _fused_causal_lm_loss, _resolve_fused_scoring
from halo.models.introspection.model_classes import transformers_model_class

WRAPPER_FUSED_LOSS_ATTR = "_halo_wrapper_fused_loss"
# The wrappers this forward reproduces: it follows ``Gemma4ForConditionalGeneration.forward``'s call into ``self.model``.
FUSED_LOSS_WRAPPERS = ("Gemma4ForConditionalGeneration",)


def install_fused_wrapper_loss(model: nn.Module) -> bool:
    """Replace ``model.forward`` with one that scores a training forward with labels through the fused head loss; every
    other call takes the wrapper's own forward. False for a model that is not a listed wrapper, has no plain head or a
    forward Liger already patched."""
    model_cls = transformers_model_class(model) or type(model)
    if model_cls.__name__ not in FUSED_LOSS_WRAPPERS or getattr(model, WRAPPER_FUSED_LOSS_ATTR, False):
        return False
    head = getattr(model, "lm_head", None)
    original_forward = model.forward
    if (
        not isinstance(head, nn.Linear)
        or type(head).forward is not nn.Linear.forward
        or "skip_logits" in inspect.signature(original_forward).parameters
    ):
        return False

    @functools.wraps(original_forward)
    def fused_loss_forward(
        self,
        *args,
        labels: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.pop("shift_labels", None)
        return_token_accuracy = bool(kwargs.pop("return_token_accuracy", False))
        use_token_scaling = bool(kwargs.pop("use_token_scaling", False))
        has_labels = labels is not None or shift_labels is not None
        use_fused = (self.training and has_labels) if skip_logits is None else bool(skip_logits)
        router_logits = kwargs.get("output_router_logits")
        if router_logits is None:
            router_logits = getattr(self.config.get_text_config(), "output_router_logits", False)
        if args or not (use_fused and has_labels) or use_token_scaling or router_logits:
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            return original_forward(*args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)

        _, transform = _resolve_fused_scoring(self, True, True)
        outputs = self.model(
            labels=labels,
            use_cache=kwargs.pop("use_cache", None),
            logits_to_keep=logits_to_keep,
            return_dict=True,
            **kwargs,
        )
        hidden = outputs.last_hidden_state
        inputs = kwargs.get("input_ids") if kwargs.get("input_ids") is not None else kwargs.get("inputs_embeds")
        # The backbone may have kept the last ``logits_to_keep`` positions already, as the wrapper's own forward reads.
        if hidden.shape[1] == inputs.shape[1]:
            hidden = slice_logits_to_keep(hidden, logits_to_keep)
        loss, token_accuracy = _fused_causal_lm_loss(
            self,
            transform,
            hidden,
            labels,
            shift_labels,
            {**kwargs, "return_token_accuracy": return_token_accuracy},
        )
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=None,
            cache=getattr(outputs, "cache", getattr(outputs, "past_key_values", None)),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    model.forward = MethodType(fused_loss_forward, model)
    setattr(model, WRAPPER_FUSED_LOSS_ATTR, True)
    return True
