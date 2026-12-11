from __future__ import annotations

import functools
import logging

import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from torch import nn

from halo.env import qwen3_wave9_enabled
from halo.kernels.qwen3_wave9 import fused_qwen3_add_rmsnorm, fused_qwen3_qk_norm_rope, fused_qwen3_rmsnorm, fused_qwen3_silu_mul
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PATCHED = False


def _plain_cuda_param(param: torch.Tensor) -> bool:
    return param.is_cuda and param.dtype in _SUPPORTED_DTYPES and getattr(param, "_local_tensor", None) is None


def _patch_qwen3_attention() -> None:
    attn_cls = qwen3_modeling.Qwen3Attention
    original_forward = attn_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if (
            qwen3_wave9_enabled()
            and hidden_states.is_cuda
            and hidden_states.numel() > 0
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and hasattr(self, "q_norm")
            and hasattr(self, "k_norm")
            and isinstance(self.q_norm, qwen3_modeling.Qwen3RMSNorm)
            and isinstance(self.k_norm, qwen3_modeling.Qwen3RMSNorm)
            and not self.q_norm._forward_hooks
            and not self.q_norm._forward_pre_hooks
            and not self.k_norm._forward_hooks
            and not self.k_norm._forward_pre_hooks
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            and _plain_cuda_param(self.q_norm.weight)
            and _plain_cuda_param(self.k_norm.weight)
            and self.head_dim % 2 == 0
            and self.head_dim <= 256
        ):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q_raw = self.q_proj(hidden_states).view(hidden_shape)
            k_raw = self.k_proj(hidden_states).view(hidden_shape)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            if (
                q_raw.ndim == 4
                and cos.is_cuda
                and sin.is_cuda
                and cos.shape[-1] == self.head_dim
                and sin.shape[-1] == self.head_dim
            ):
                query_states, key_states = fused_qwen3_qk_norm_rope(
                    q_raw, k_raw, self.q_norm.weight, self.k_norm.weight, cos, sin, self.q_norm.variance_epsilon
                )
                if cache is not None:
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
                attention_interface = qwen3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                    self.config._attn_implementation, qwen3_modeling.eager_attention_forward
                )
                attn_output, attn_weights = attention_interface(
                    self,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    sliding_window=self.sliding_window,
                    **kwargs,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = self.o_proj(attn_output)
                return attn_output, attn_weights
        return original_forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

    patch_layer_forward(attn_cls, forward)


def _patch_qwen3_rmsnorm() -> None:
    norm_cls = qwen3_modeling.Qwen3RMSNorm
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states):
        if (
            qwen3_wave9_enabled()
            and hidden_states.is_cuda
            and hidden_states.numel() > 0
            and hidden_states.ndim >= 2
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and _plain_cuda_param(self.weight)
            and hidden_states.shape[-1] <= 8192
        ):
            return fused_qwen3_rmsnorm(hidden_states, self.weight, self.variance_epsilon)
        return original_forward(self, hidden_states)

    patch_layer_forward(norm_cls, forward)


def _patch_qwen3_mlp() -> None:
    mlp_cls = qwen3_modeling.Qwen3MLP
    original_forward = mlp_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x):
        # Liger's SwiGLU swaps Qwen3MLP in the modeling module for a class with no act_fn, so this wraps that class.
        act_fn = getattr(self, "act_fn", None)
        if (
            qwen3_wave9_enabled()
            and x.is_cuda
            and x.numel() > 0
            and x.dtype in _SUPPORTED_DTYPES
            and type(act_fn) is nn.SiLU
            and not act_fn._forward_hooks
            and not act_fn._forward_pre_hooks
        ):
            return self.down_proj(fused_qwen3_silu_mul(self.gate_proj(x), self.up_proj(x)))
        return original_forward(self, x)

    patch_layer_forward(mlp_cls, forward)


def _patch_qwen3_decoder_layer() -> None:
    layer_cls = qwen3_modeling.Qwen3DecoderLayer
    original_forward = layer_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False, position_embeddings=None, **kwargs):
        if (
            qwen3_wave9_enabled()
            and hidden_states.is_cuda
            and hidden_states.numel() > 0
            and hidden_states.dtype in _SUPPORTED_DTYPES
            and isinstance(self.post_attention_layernorm, qwen3_modeling.Qwen3RMSNorm)
            and not self.post_attention_layernorm._forward_hooks
            and not self.post_attention_layernorm._forward_pre_hooks
            and _plain_cuda_param(self.post_attention_layernorm.weight)
            and hidden_states.shape[-1] <= 8192
        ):
            residual = hidden_states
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
            hidden_states, residual = fused_qwen3_add_rmsnorm(
                hidden_states, residual, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon
            )
            hidden_states = self.mlp(hidden_states)
            return residual + hidden_states
        return original_forward(
            self, hidden_states, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, use_cache=use_cache, position_embeddings=position_embeddings, **kwargs
        )

    patch_layer_forward(layer_cls, forward)


def apply_qwen3_patches() -> None:
    global _PATCHED
    if _PATCHED:
        return
    patch = "apply_qwen3_patches"
    verify_upstream_parameters(
        qwen3_modeling.Qwen3Attention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(qwen3_modeling.Qwen3RMSNorm.forward, ("self", "hidden_states"), patch)
    verify_upstream_parameters(qwen3_modeling.Qwen3MLP.forward, ("self", "x"), patch)
    verify_upstream_parameters(
        qwen3_modeling.Qwen3DecoderLayer.forward,
        ("self", "hidden_states", "attention_mask", "position_ids", "cache", "use_cache", "position_embeddings", "kwargs"),
        patch,
    )
    _patch_qwen3_attention()
    _patch_qwen3_rmsnorm()
    _patch_qwen3_mlp()
    _patch_qwen3_decoder_layer()
    _PATCHED = True
    if is_global_main_process():
        logger.info("Patched Qwen3 with bit-exact fused QK-RMSNorm+RoPE, Add+RMSNorm, RMSNorm, and SiLU*mul kernels")
