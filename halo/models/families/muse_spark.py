"""Muse Spark's residual gates at the precision the release computes them: transformers keeps each gate in fp32 and mixes
the residual stream in fp32, while the toolkit stores the gate at the run dtype (FSDP2 takes one dtype per shard group),
which holds the release's bf16-stored values exactly."""

import torch
from transformers.models.muse_spark import modeling_muse_spark

from halo.env import muse_wave8_enabled
from halo.kernels.muse_kernels import fused_sigmoid_mul
from halo.kernels.muse_wave8 import fused_muse_linear_blend, fused_muse_rope
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import (
    resolve_cache_name,
    takes_legacy_cache_names,
    verify_upstream_parameters,
)

_MUSE_WAVE8_ENABLED = muse_wave8_enabled()

# The forward transformers ships, before apply_muse_spark_patches replaces it.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward
_PATCHED_SPARK_ATTR = "_halo_muse_spark_wave8_patched"


def _residual_gate_forward(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The upstream forward with the gate upcast at use, so alpha, beta and the mix run in fp32 as on its fp32 gate."""
    w = self.gate.float() / self.temperature
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=self.eps))
    if residual.is_cuda and hidden_states.is_cuda and _MUSE_WAVE8_ENABLED and residual.shape == hidden_states.shape:
        return fused_muse_linear_blend(residual, hidden_states, alpha, beta)
    return (alpha * residual + beta * hidden_states).to(residual.dtype)


def apply_muse_spark_patches() -> None:
    """Idempotent."""
    gate = modeling_muse_spark.MuseSparkResidualGate
    if gate.forward is not _residual_gate_forward:
        verify_upstream_parameters(gate.forward, ("self", "residual", "hidden_states"), "_residual_gate_forward")
        patch_layer_forward(gate, _residual_gate_forward)

    if not _MUSE_WAVE8_ENABLED:
        return

    attn_cls = modeling_muse_spark.MuseSparkTextAttention
    if not getattr(attn_cls.forward, _PATCHED_SPARK_ATTR, False):
        orig_attn = attn_cls.forward
        cache_name = resolve_cache_name(orig_attn)

        @takes_legacy_cache_names
        def fused_spark_attn_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
            cache=None,
            **kwargs,
        ):
            if not hidden_states.is_cuda or not _MUSE_WAVE8_ENABLED:
                return orig_attn(
                    self,
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    **{cache_name: cache},
                    **kwargs,
                )
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            query_states = self.qk_norm(query_states) * self.qk_scale_factor
            key_states = self.qk_norm(key_states)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                query_states, key_states = fused_muse_rope(query_states, key_states, cos, sin)
            if cache is not None:
                if cache_name == "cache":
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
                else:
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx)
            attn_interface = modeling_muse_spark.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, modeling_muse_spark.eager_attention_forward
            )
            attn_output, attn_weights = attn_interface(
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
            attn_output = self.o_norm(attn_output).reshape(*input_shape, -1).contiguous()
            attn_output = fused_sigmoid_mul(attn_output, self.gate_proj(hidden_states))
            return self.o_proj(attn_output), attn_weights

        setattr(fused_spark_attn_forward, _PATCHED_SPARK_ATTR, True)
        patch_layer_forward(attn_cls, fused_spark_attn_forward)
