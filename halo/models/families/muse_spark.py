"""Muse Spark patches: fp32 residual gates (Triton fused on CUDA, exact fp32 on CPU), pre-transpose QK-norm,
fused o_norm + sigmoid gate, centered RMSNorm, and zero-upcast input-scaled RMSNorm (post_expert_norm)."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from transformers.models.muse_spark import modeling_muse_spark

from halo.kernels.fused_lora import install_fused_peft_lora
from halo.kernels.muse_kernels import (
    fused_muse_centered_rms_norm,
    fused_muse_spark_input_scaled_rms_norm,
    fused_muse_spark_residual_gate,
    fused_rms_norm_sigmoid_mul,
    fused_weightless_rms_norm,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import (
    resolve_cache_name,
    takes_legacy_cache_names,
    verify_upstream_parameters,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The forward transformers ships, before apply_muse_spark_patches replaces it.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward

_PATCHED_ATTN_ATTR = "_halo_muse_spark_attn_patched"
_PATCHED_CENTERED_ATTR = "_halo_muse_spark_centered_norm_patched"
_PATCHED_INPUT_SCALED_ATTR = "_halo_muse_spark_input_scaled_norm_patched"
_PATCHED_EMBED_ATTR = "_halo_muse_spark_embed_patched"


def _residual_gate_forward(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The upstream forward with the gate upcast at use (fused Triton on CUDA, exact eager fp32 on CPU)."""
    if residual.is_cuda and hidden_states.is_cuda and self.gate.is_cuda:
        return fused_muse_spark_residual_gate(residual, hidden_states, self.gate, self.temperature, self.eps)
    w = self.gate.float() / self.temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
    return (alpha * residual + beta * hidden_states).to(residual.dtype)


def apply_muse_spark_patches() -> None:
    """Idempotent."""
    gate = modeling_muse_spark.MuseSparkResidualGate
    if gate.forward is not _residual_gate_forward:
        verify_upstream_parameters(gate.forward, ("self", "residual", "hidden_states"), "_residual_gate_forward")
        patch_layer_forward(gate, _residual_gate_forward)

    attn_cls = modeling_muse_spark.MuseSparkTextAttention
    if not getattr(attn_cls.forward, _PATCHED_ATTN_ATTR, False):
        orig_attn_forward = attn_cls.forward
        cache_name = resolve_cache_name(orig_attn_forward)
        verify_upstream_parameters(
            orig_attn_forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", cache_name, "kwargs"),
            "apply_muse_spark_patches",
        )

        @takes_legacy_cache_names
        def fused_attention_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
            cache=None,
            **kwargs,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if not hidden_states.is_cuda:
                return orig_attn_forward(
                    self,
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    **{cache_name: cache},
                    **kwargs,
                )
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            qk_eps = self.qk_norm.eps

            query_states = fused_weightless_rms_norm(
                self.q_proj(hidden_states).view(hidden_shape), qk_eps, self.qk_scale_factor
            ).transpose(1, 2)
            key_states = fused_weightless_rms_norm(
                self.k_proj(hidden_states).view(hidden_shape), qk_eps, 1.0
            ).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            if position_embeddings is not None:
                cos, sin = position_embeddings
                query_states, key_states = modeling_muse_spark.apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if cache is not None:
                if cache_name == "cache":
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
                else:
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

            attention_interface = modeling_muse_spark.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, modeling_muse_spark.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=self.attention_dropout if self.training else 0.0,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            attn_output = fused_rms_norm_sigmoid_mul(attn_output, self.gate_proj(hidden_states), self.o_norm.eps)
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        setattr(fused_attention_forward, _PATCHED_ATTN_ATTR, True)
        patch_layer_forward(attn_cls, fused_attention_forward)
        if is_global_main_process():
            logger.info("Patched MuseSparkTextAttention (pre-transpose QK-norm, fused o_norm + gate)")

    centered_cls = modeling_muse_spark.MuseSparkTextCenteredRMSNorm
    if not getattr(centered_cls.forward, _PATCHED_CENTERED_ATTR, False):
        orig_centered_forward = centered_cls.forward
        verify_upstream_parameters(orig_centered_forward, ("self", "x"), "apply_muse_spark_patches")

        def fused_centered_forward(self, x: torch.Tensor) -> torch.Tensor:
            if not x.is_cuda:
                return orig_centered_forward(self, x)
            return fused_muse_centered_rms_norm(x, self.weight, self.eps, weight_dtype_add=True)

        setattr(fused_centered_forward, _PATCHED_CENTERED_ATTR, True)
        patch_layer_forward(centered_cls, fused_centered_forward)

    input_scaled_cls = modeling_muse_spark.MuseSparkTextInputScaledRMSNorm
    if not getattr(input_scaled_cls.forward, _PATCHED_INPUT_SCALED_ATTR, False):
        orig_input_scaled_forward = input_scaled_cls.forward
        verify_upstream_parameters(orig_input_scaled_forward, ("self", "x"), "apply_muse_spark_patches")

        def fused_input_scaled_forward(self, x: torch.Tensor) -> torch.Tensor:
            if not x.is_cuda:
                return orig_input_scaled_forward(self, x)
            return fused_muse_spark_input_scaled_rms_norm(x, self.weight, self.eps)

        setattr(fused_input_scaled_forward, _PATCHED_INPUT_SCALED_ATTR, True)
        patch_layer_forward(input_scaled_cls, fused_input_scaled_forward)

    embed_cls = modeling_muse_spark.MuseSparkTextNormedEmbedding
    if not getattr(embed_cls.forward, _PATCHED_EMBED_ATTR, False):
        orig_embed_forward = embed_cls.forward
        verify_upstream_parameters(orig_embed_forward, ("self", "input_ids"), "apply_muse_spark_patches")

        def fused_embed_forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            if not input_ids.is_cuda:
                return orig_embed_forward(self, input_ids)
            embedded = F.embedding(
                input_ids,
                self.weight,
                self.padding_idx,
                self.max_norm,
                self.norm_type,
                self.scale_grad_by_freq,
                self.sparse,
            )
            return fused_weightless_rms_norm(embedded, self.embed_norm.eps)

        setattr(fused_embed_forward, _PATCHED_EMBED_ATTR, True)
        patch_layer_forward(embed_cls, fused_embed_forward)

    install_fused_peft_lora()
