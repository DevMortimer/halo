"""Toolkit patches for Mistral 4 (119B), Ministral 3, and ``Mistral3ForConditionalGeneration``:
chunked fused linear cross-entropy, Triton MLA/GQA RoPE, RMSNorm, SwiGLU, and fused PEFT LoRA."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn as nn
import transformers.models.ministral3.modeling_ministral3 as ministral3_modeling
import transformers.models.mistral3.modeling_mistral3 as mistral3_modeling
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling

from halo.kernels.fused_glu import GluCombine, is_silu_activation
from halo.kernels.fused_lora import install_fused_peft_lora
from halo.kernels.mistral4_fused import (
    _is_plain_linear_head,
    fused_chunked_mistral4_ce,
    fused_head_enabled,
    fused_ministral3_rope_scale,
    fused_mistral4_mla_kv_split_norm,
    fused_mistral4_mla_rope_scale,
    fused_mistral_add_rms_norm,
    fused_mistral_rms_norm,
    fused_mla_rope_enabled,
    fused_norm_enabled,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_mistral4_patched"
_SILU_MUL = GluCombine.silu()
_silu_act_cache: dict[type, bool] = {}


def _is_plain_unsharded_linear(module: nn.Module | None) -> bool:
    return _is_plain_linear_head(module)


def _is_cached_silu(act_fn: object) -> bool:
    act_type = type(act_fn)
    cached = _silu_act_cache.get(act_type)
    if cached is not None:
        return cached
    if isinstance(act_fn, nn.Module) and any(act_fn.parameters()):
        return False
    matched = is_silu_activation(act_fn)
    _silu_act_cache[act_type] = matched
    return matched


def _plain_llama_rms_norm_params(
    norm: nn.Module | None, x: torch.Tensor, *, expected_width: int | None = None
) -> tuple[torch.Tensor, float] | None:
    if not (
        fused_norm_enabled()
        and norm is not None
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None
    width = x.shape[-1] if expected_width is None else expected_width
    if width <= 0 or width > 16384:
        return None
    if norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks:
        return None
    weight = getattr(norm, "weight", None)
    if not (
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.dtype == x.dtype
        and weight.ndim == 1
        and weight.shape[0] == width
        and getattr(weight, "_local_tensor", None) is None
    ):
        return None
    if getattr(norm, "offset", 0.0) != 0.0 or getattr(norm, "casting_mode", "llama") != "llama":
        return None
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
    if not isinstance(eps, (int, float)):
        return None
    return weight, float(eps)


def _mistral4_attention_forward(upstream: Callable) -> Callable:
    """Fused Triton MLA RoPE + Llama-4 log query scale + Q/K/V assembly + latent norms for training forwards."""

    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache=None,
        **kwargs,
    ):
        rope_params = getattr(self.config, "rope_parameters", None) or {}
        beta = rope_params.get("llama_4_scaling_beta")
        orig_max = rope_params.get("original_max_position_embeddings")
        if not (
            cache is None
            and fused_mla_rope_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and position_ids is not None
            and beta is not None
            and orig_max is not None
            and orig_max > 0
            and self.qk_rope_head_dim > 0
            and self.qk_rope_head_dim % 2 == 0
        ):
            return upstream(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        batch_size, seq_length = hidden_states.shape[:-1]
        if self.q_lora_rank is None:
            q_states = self.q_proj(hidden_states)
        else:
            q_latent = self.q_a_proj(hidden_states)
            q_norm_params = _plain_llama_rms_norm_params(self.q_a_layernorm, q_latent)
            q_normed = (
                fused_mistral_rms_norm(q_latent, q_norm_params[0], q_norm_params[1])
                if q_norm_params is not None
                else self.q_a_layernorm(q_latent)
            )
            q_states = self.q_b_proj(q_normed)
        q_raw = q_states.view(batch_size, seq_length, -1, self.qk_head_dim)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_norm_params = _plain_llama_rms_norm_params(
            self.kv_a_layernorm, compressed_kv, expected_width=self.kv_lora_rank
        )
        if kv_norm_params is not None and compressed_kv.shape[-1] == self.kv_lora_rank + self.qk_rope_head_dim:
            k_pass, k_rot = fused_mistral4_mla_kv_split_norm(
                compressed_kv, kv_norm_params[0], kv_norm_params[1], self.kv_lora_rank
            )
        else:
            kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
            k_pass = self.kv_a_layernorm(kv_pass)
        kv_raw = self.kv_b_proj(k_pass).view(batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)

        cos, sin = position_embeddings
        query_states, key_states, value_states = fused_mistral4_mla_rope_scale(
            q_raw,
            kv_raw,
            k_rot,
            cos,
            sin,
            position_ids,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            llama_4_scaling_beta=beta,
            original_max_position_embeddings=orig_max,
            rope_interleave=bool(self.config.rope_interleave),
        )

        attention_interface = mistral4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, mistral4_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            position_ids=position_ids,
            **kwargs,
        )
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    forward.__name__ = upstream.__name__
    forward.__doc__ = upstream.__doc__
    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _ministral3_attention_forward(upstream: Callable) -> Callable:
    """Fused Triton GQA RoPE + Llama-4 log query scale + transpose for ``Ministral3Attention`` (``cache is None``)."""

    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache=None,
        **kwargs,
    ):
        rope_params = getattr(self.config, "rope_parameters", None) or {}
        beta = rope_params.get("llama_4_scaling_beta")
        orig_max = rope_params.get("original_max_position_embeddings")
        scale_valid = (
            beta is None or beta == 0.0 or (position_ids is not None and orig_max is not None and orig_max > 0)
        )
        if not (
            cache is None
            and fused_mla_rope_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and scale_valid
            and self.head_dim > 0
            and self.head_dim % 2 == 0
        ):
            return upstream(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q_raw = self.q_proj(hidden_states).view(hidden_shape)
        k_raw = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = fused_ministral3_rope_scale(
            q_raw,
            k_raw,
            cos,
            sin,
            position_ids,
            llama_4_scaling_beta=beta,
            original_max_position_embeddings=orig_max,
        )

        attention_interface = ministral3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, ministral3_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=getattr(self.config, "sliding_window", None),
            position_ids=position_ids,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    forward.__name__ = upstream.__name__
    forward.__doc__ = upstream.__doc__
    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _mistral_decoder_layer_forward(upstream: Callable) -> Callable:
    """Fuse ``input_layernorm`` and ``residual + attn_out`` + ``post_attention_layernorm`` in decoder layers."""

    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not (hidden_states.is_cuda and fused_norm_enabled()):
            return upstream(
                self,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        residual = hidden_states
        in_norm = _plain_llama_rms_norm_params(self.input_layernorm, hidden_states)
        if in_norm is not None:
            hidden_states = fused_mistral_rms_norm(hidden_states, in_norm[0], in_norm[1])
        else:
            hidden_states = self.input_layernorm(hidden_states)

        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )

        post_norm = _plain_llama_rms_norm_params(self.post_attention_layernorm, hidden_states)
        if post_norm is not None and residual.dtype == hidden_states.dtype and residual.shape == hidden_states.shape:
            residual, hidden_states = fused_mistral_add_rms_norm(residual, hidden_states, post_norm[0], post_norm[1])
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    forward.__name__ = upstream.__name__
    forward.__doc__ = upstream.__doc__
    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _mistral_mlp_forward(upstream: Callable) -> Callable:
    """Fused SwiGLU on CUDA while preserving canonical ``self`` attribute access."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and _is_cached_silu(self.act_fn):
            return self.down_proj(_SILU_MUL(self.gate_proj(x), self.up_proj(x)))
        return upstream(self, x)

    forward.__name__ = upstream.__name__
    forward.__doc__ = upstream.__doc__
    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _ministral3_rms_norm_forward(upstream: Callable) -> Callable:
    """Fused Llama-mode Triton RMSNorm for ``Ministral3RMSNorm`` on CUDA."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        params = _plain_llama_rms_norm_params(self, hidden_states)
        if params is not None:
            return fused_mistral_rms_norm(hidden_states, params[0], params[1])
        return upstream(self, hidden_states)

    forward.__name__ = upstream.__name__
    forward.__doc__ = upstream.__doc__
    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _mistral3_head_forward(upstream: Callable) -> Callable:
    """Chunked fused linear cross-entropy for ``Mistral3ForConditionalGeneration`` on labelled training forwards."""

    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        image_sizes: torch.Tensor | None = None,
        mm_encoder_outputs: dict | None = None,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        has_labels = labels is not None or shift_labels is not None
        return_dict = kwargs.get("return_dict")
        wants_tuple = return_dict is False or (
            return_dict is None and not getattr(self.config, "use_return_dict", True)
        )
        use_token_scaling = bool(kwargs.get("use_token_scaling", False))
        head = getattr(self, "lm_head", None)
        use_fused = (self.training and has_labels) if skip_logits is None else bool(skip_logits)

        if not (
            use_fused
            and has_labels
            and _is_plain_unsharded_linear(head)
            and not wants_tuple
            and not use_token_scaling
            and fused_head_enabled()
        ):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                image_sizes=image_sizes,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        backbone_kwargs = dict(kwargs)
        shift_labels = backbone_kwargs.pop("shift_labels", None)
        num_items_in_batch = backbone_kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = bool(backbone_kwargs.pop("return_token_accuracy", False))
        ignore_index = backbone_kwargs.pop("ignore_index", -100)
        backbone_kwargs.pop("use_token_scaling", None)
        backbone_kwargs.pop("return_dict", None)

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            **backbone_kwargs,
        )
        hidden_states = mistral3_modeling.slice_logits_to_keep(outputs[0], logits_to_keep)
        loss, token_accuracy = fused_chunked_mistral4_ce(
            head,
            hidden_states,
            labels,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            return_token_accuracy=return_token_accuracy,
        )
        result = mistral3_modeling.Mistral3CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
        )
        if token_accuracy is not None:
            result.token_accuracy = token_accuracy
        return result

    forward.__name__ = upstream.__name__
    forward.__doc__ = upstream.__doc__
    setattr(forward, _PATCHED_ATTR, True)
    return forward


def _causal_head_forward(
    upstream: Callable, *, slice_fn: Callable, output_cls: type, has_router_logits: bool
) -> Callable:
    """Chunked fused linear cross-entropy for text-only ``Mistral4ForCausalLM`` and ``Ministral3ForCausalLM``."""

    @takes_legacy_cache_names
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        has_labels = labels is not None or shift_labels is not None
        return_dict = kwargs.get("return_dict")
        wants_tuple = return_dict is False or (
            return_dict is None and not getattr(self.config, "use_return_dict", True)
        )
        use_token_scaling = bool(kwargs.get("use_token_scaling", False))
        head = getattr(self, "lm_head", None)
        use_fused = (self.training and has_labels) if skip_logits is None else bool(skip_logits)

        if not (
            use_fused
            and has_labels
            and _is_plain_unsharded_linear(head)
            and not wants_tuple
            and not use_token_scaling
            and fused_head_enabled()
        ):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        backbone_kwargs = dict(kwargs)
        shift_labels = backbone_kwargs.pop("shift_labels", None)
        num_items_in_batch = backbone_kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = bool(backbone_kwargs.pop("return_token_accuracy", False))
        ignore_index = backbone_kwargs.pop("ignore_index", -100)
        backbone_kwargs.pop("use_token_scaling", None)
        backbone_kwargs.pop("return_dict", None)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **backbone_kwargs,
        )
        hidden_states = slice_fn(outputs.last_hidden_state, logits_to_keep)
        loss, token_accuracy = fused_chunked_mistral4_ce(
            head,
            hidden_states,
            labels,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            return_token_accuracy=return_token_accuracy,
        )
        output_kwargs = {
            "loss": loss,
            "logits": None,
            "cache": outputs.cache,
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions,
        }
        if has_router_logits:
            output_kwargs["router_logits"] = outputs.router_logits
        result = output_cls(**output_kwargs)
        if token_accuracy is not None:
            result.token_accuracy = token_accuracy
        return result

    forward.__name__ = upstream.__name__
    forward.__doc__ = upstream.__doc__
    setattr(forward, _PATCHED_ATTR, True)
    return forward


_DECODER_PARAMS = (
    "self",
    "hidden_states",
    "attention_mask",
    "position_ids",
    "cache",
    "use_cache",
    "position_embeddings",
    "kwargs",
)
_ATTN_PARAMS = ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs")
_CAUSAL_PARAMS = (
    "self",
    "input_ids",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "kwargs",
)


def apply_mistral4_patches() -> None:
    """Install fused RoPE + Llama-4 scale, RMSNorm/Add-RMSNorm, SwiGLU, LoRA, and chunked FLCE on Mistral 4 /
    Ministral 3 / Mistral 3 classes. Idempotent."""
    m4_attn = mistral4_modeling.Mistral4Attention
    if not getattr(m4_attn.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(m4_attn.forward, _ATTN_PARAMS, "_mistral4_attention_forward")
        patch_layer_forward(m4_attn, _mistral4_attention_forward(m4_attn.forward))

    m4_layer = mistral4_modeling.Mistral4DecoderLayer
    if not getattr(m4_layer.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(m4_layer.forward, _DECODER_PARAMS, "_mistral4_decoder_layer_forward")
        patch_layer_forward(m4_layer, _mistral_decoder_layer_forward(m4_layer.forward))

    m4_mlp = mistral4_modeling.Mistral4MLP
    if not getattr(m4_mlp.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(m4_mlp.forward, ("self", "x"), "_mistral4_mlp_forward")
        patch_layer_forward(m4_mlp, _mistral_mlp_forward(m4_mlp.forward))

    min3_attn = ministral3_modeling.Ministral3Attention
    if not getattr(min3_attn.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(min3_attn.forward, _ATTN_PARAMS, "_ministral3_attention_forward")
        patch_layer_forward(min3_attn, _ministral3_attention_forward(min3_attn.forward))

    min3_layer = ministral3_modeling.Ministral3DecoderLayer
    if not getattr(min3_layer.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(min3_layer.forward, _DECODER_PARAMS, "_ministral3_decoder_layer_forward")
        patch_layer_forward(min3_layer, _mistral_decoder_layer_forward(min3_layer.forward))

    min3_mlp = ministral3_modeling.Ministral3MLP
    if not getattr(min3_mlp.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(min3_mlp.forward, ("self", "x"), "_ministral3_mlp_forward")
        patch_layer_forward(min3_mlp, _mistral_mlp_forward(min3_mlp.forward))

    min3_norm = ministral3_modeling.Ministral3RMSNorm
    if not getattr(min3_norm.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(min3_norm.forward, ("self", "hidden_states"), "_ministral3_rms_norm_forward")
        patch_layer_forward(min3_norm, _ministral3_rms_norm_forward(min3_norm.forward))

    m3_cls = mistral3_modeling.Mistral3ForConditionalGeneration
    if not getattr(m3_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(
            m3_cls.forward,
            (
                "self",
                "input_ids",
                "pixel_values",
                "attention_mask",
                "position_ids",
                "cache",
                "inputs_embeds",
                "labels",
                "use_cache",
                "logits_to_keep",
                "image_sizes",
                "mm_encoder_outputs",
                "kwargs",
            ),
            "_mistral3_head_forward",
        )
        patch_layer_forward(m3_cls, _mistral3_head_forward(m3_cls.forward))

    m4_cls = mistral4_modeling.Mistral4ForCausalLM
    if not getattr(m4_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(m4_cls.forward, _CAUSAL_PARAMS, "_mistral4_causal_head_forward")
        patch_layer_forward(
            m4_cls,
            _causal_head_forward(
                m4_cls.forward,
                slice_fn=mistral4_modeling.slice_logits_to_keep,
                output_cls=mistral4_modeling.MoeCausalLMOutputWithPast,
                has_router_logits=True,
            ),
        )

    min3_cls = ministral3_modeling.Ministral3ForCausalLM
    if not getattr(min3_cls.forward, _PATCHED_ATTR, False):
        verify_upstream_parameters(min3_cls.forward, _CAUSAL_PARAMS, "_ministral3_causal_head_forward")
        patch_layer_forward(
            min3_cls,
            _causal_head_forward(
                min3_cls.forward,
                slice_fn=ministral3_modeling.slice_logits_to_keep,
                output_cls=ministral3_modeling.CausalLMOutputWithPast,
                has_router_logits=False,
            ),
        )

    install_fused_peft_lora()

    if is_global_main_process():
        logger.info(
            "Patched Mistral4 and Ministral3 (fused RoPE + Llama-4 scale, RMSNorm/Add-RMSNorm, SwiGLU, LoRA, FLCE)"
        )
