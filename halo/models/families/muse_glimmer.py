"""CUDA Triton fast paths for Meta Muse Glimmer: pre-transpose QK-norm, fused attention gate, centered RMSNorm, and SwiGLU."""

from __future__ import annotations

import importlib
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import SiLUActivation

from halo.env import muse_wave8_enabled
from halo.kernels.fused_lora import install_fused_peft_lora
from halo.kernels.muse_kernels import (
    fused_muse_centered_rms_norm,
    fused_sigmoid_mul,
    fused_silu_mul,
    fused_weightless_rms_norm,
)
from halo.kernels.muse_wave8 import fused_muse_qk_norm_rope_transpose
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import (
    resolve_cache_name,
    takes_legacy_cache_names,
    verify_upstream_parameters,
)
from halo.runtime.ranks import is_global_main_process

_MUSE_WAVE8_ENABLED = muse_wave8_enabled()

logger = logging.getLogger(__name__)

_PATCHED_ATTN_ATTR = "_halo_muse_glimmer_attn_patched"
_PATCHED_NORM_ATTR = "_halo_muse_glimmer_norm_patched"
_PATCHED_MLP_ATTR = "_halo_muse_glimmer_mlp_patched"
_PATCHED_EMBED_ATTR = "_halo_muse_glimmer_embed_patched"
# transformers 5 builds SiLUActivation (not nn.SiLU) from ACT2FN["silu"]; both are F.silu.
_SILU_TYPES = (nn.SiLU, SiLUActivation)


def apply_muse_glimmer_patches() -> None:
    """Patch Muse Glimmer hot-path modules in place (CUDA Triton, exact eager CPU fallback). Idempotent."""
    muse_modeling = importlib.import_module("transformers.models.muse_glimmer.modeling_muse_glimmer")

    attn_cls = muse_modeling.MuseGlimmerTextAttention
    if not getattr(attn_cls.forward, _PATCHED_ATTN_ATTR, False):
        orig_attn_forward = attn_cls.forward
        cache_name = resolve_cache_name(orig_attn_forward)
        verify_upstream_parameters(
            orig_attn_forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", cache_name, "kwargs"),
            "apply_muse_glimmer_patches",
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

            q_raw = self.q_proj(hidden_states).view(hidden_shape)
            k_raw = self.k_proj(hidden_states).view(hidden_shape)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            if _MUSE_WAVE8_ENABLED and (position_embeddings is None or (not position_embeddings[0].requires_grad and not position_embeddings[1].requires_grad)):
                cos, sin = position_embeddings if position_embeddings is not None else (None, None)
                query_states = fused_muse_qk_norm_rope_transpose(q_raw, qk_eps, self.qk_scale_factor, cos, sin)
                key_states = fused_muse_qk_norm_rope_transpose(k_raw, qk_eps, 1.0, cos, sin)
            else:
                query_states = fused_weightless_rms_norm(q_raw, qk_eps, self.qk_scale_factor).transpose(1, 2)
                key_states = fused_weightless_rms_norm(k_raw, qk_eps, 1.0).transpose(1, 2)
                if position_embeddings is not None:
                    cos, sin = position_embeddings
                    query_states, key_states = muse_modeling.apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if cache is not None:
                if cache_name == "cache":
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
                else:
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

            attention_interface = muse_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, muse_modeling.eager_attention_forward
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
            attn_output = attn_output.reshape(*input_shape, -1)
            attn_output = fused_sigmoid_mul(attn_output, self.gate_proj(hidden_states))
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        setattr(fused_attention_forward, _PATCHED_ATTN_ATTR, True)
        patch_layer_forward(attn_cls, fused_attention_forward)
        if is_global_main_process():
            logger.info("Patched MuseGlimmerTextAttention (pre-transpose QK-norm, fused Triton gate)")

    norm_cls = muse_modeling.MuseGlimmerTextCenteredRMSNorm
    if not getattr(norm_cls.forward, _PATCHED_NORM_ATTR, False):
        orig_norm_forward = norm_cls.forward
        verify_upstream_parameters(orig_norm_forward, ("self", "x"), "apply_muse_glimmer_patches")

        def fused_centered_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
            if not x.is_cuda:
                return orig_norm_forward(self, x)
            return fused_muse_centered_rms_norm(x, self.weight, self.eps, weight_dtype_add=False)

        setattr(fused_centered_norm_forward, _PATCHED_NORM_ATTR, True)
        patch_layer_forward(norm_cls, fused_centered_norm_forward)

    mlp_cls = muse_modeling.MuseGlimmerTextMLP
    if not getattr(mlp_cls.forward, _PATCHED_MLP_ATTR, False):
        orig_mlp_forward = mlp_cls.forward
        verify_upstream_parameters(orig_mlp_forward, ("self", "x"), "apply_muse_glimmer_patches")

        def fused_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
            if not (x.is_cuda and isinstance(self.act_fn, _SILU_TYPES)):
                return orig_mlp_forward(self, x)
            return self.down_proj(fused_silu_mul(self.gate_proj(x), self.up_proj(x)))

        setattr(fused_mlp_forward, _PATCHED_MLP_ATTR, True)
        patch_layer_forward(mlp_cls, fused_mlp_forward)

    embed_cls = muse_modeling.MuseGlimmerTextNormedEmbedding
    if not getattr(embed_cls.forward, _PATCHED_EMBED_ATTR, False):
        orig_embed_forward = embed_cls.forward
        verify_upstream_parameters(orig_embed_forward, ("self", "input_ids"), "apply_muse_glimmer_patches")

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

    install_fused_peft_lora(patch_layer_forward)
