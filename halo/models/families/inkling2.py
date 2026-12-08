"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import inkling2_router_replay_enabled
from halo.kernels.active_token_flce import current_active_token_plan
from halo.kernels.fused_glu import resolve_softcapped_glu
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_cached_offs, use_cached_offs_gmm
from halo.kernels.inkling2_fused import (
    _is_plain_linear_head,
    fused_attention_residual,
    fused_chunked_softcapped_ce,
    fused_dual_rmsnorm_concat,
    fused_dynamic_short_convolution,
    fused_head_enabled,
    fused_message_gate_enabled,
    fused_short_conv_enabled,
    fused_short_convolution,
    fused_tanh_message_blend,
    install_fused_peft_lora,
)
from halo.kernels.inkling2_wave7 import (
    fused_add_cast,
    fused_inkling2_rmsnorm,
    fused_l2_clip,
    fused_sigmoid_gate_mul,
    fused_tanh_blend_rmsnorm,
    fused_triple_rmsnorm,
    fused_unweighted_rmsnorm_transpose,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.head_transform import resolve_head_transform_spec
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
_UNWEIGHTED_RMS_NORMS = (
    inkling2_modeling.Inkling2UnweightedRMSNorm,
    inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,
)
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
_LOG_SCALE_ATTR = "_inkling2_log_scale"


def _cached_log_scale(position_ids: torch.Tensor, log_scale_mod: nn.Module) -> torch.Tensor:
    cache = getattr(position_ids, _LOG_SCALE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _LOG_SCALE_ATTR, cache)
    key = (float(log_scale_mod.log_scaling_alpha), float(log_scale_mod.log_scaling_n_floor))
    tau = cache.get(key)
    if tau is None:
        alpha, n_floor = key
        with torch.no_grad():
            tau = 1.0 + alpha * torch.log(((position_ids + 1).float() / n_floor).clamp(min=1.0))
        cache[key] = tau
    return tau


def _apply_fast_l2_clip(
    norm: nn.Module, states: torch.Tensor, position_ids: torch.Tensor | None, *, transpose_12: bool
) -> torch.Tensor | None:
    if not (
        states.is_cuda and states.ndim == 4 and states.numel() > 0
        and states.dtype in (torch.bfloat16, torch.float16, torch.float32) and states.shape[-1] <= 512
        and not norm._forward_hooks and not norm._forward_pre_hooks
    ):
        return None
    scale = getattr(norm, "scale", None)
    if scale is not None and (not scale.is_cuda or getattr(scale, "_local_tensor", None) is not None):
        return None
    l2 = getattr(norm, "l2_clip", norm)
    threshold = getattr(l2, "threshold", None)
    if threshold is None:
        return None
    log_scale_mod = getattr(norm, "log_scale", None)
    log_scale = None
    if log_scale_mod is not None:
        if position_ids is None or not position_ids.is_cuda or position_ids.ndim != 2:
            return None
        log_scale = _cached_log_scale(position_ids, log_scale_mod)
    return fused_l2_clip(states, float(threshold), scale, log_scale, transpose_12=transpose_12)


def _rms_norm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda and hidden_states.numel() > 0 and hidden_states.shape[-1] <= 4096
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32) and self.weight.is_cuda
            and getattr(self.weight, "_local_tensor", None) is None
        ):
            return fused_inkling2_rmsnorm(hidden_states, self.weight, self.variance_epsilon)
        return upstream(self, hidden_states)
    return functools.wraps(upstream)(forward)


def _unweighted_rms_norm_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda and hidden_states.numel() > 0 and hidden_states.shape[-1] <= 4096
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return fused_inkling2_rmsnorm(hidden_states, None, self.eps)
        return upstream(self, hidden_states)
    return functools.wraps(upstream)(forward)


def _query_proj_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        states = self.linear(hidden_states).view(*hidden_states.shape[:-1], -1, self.head_dim)
        out = _apply_fast_l2_clip(self.norm, states, position_ids, transpose_12=True)
        if out is not None:
            return out
        return self.norm(states, position_ids).transpose(1, 2)
    return functools.wraps(upstream)(forward)


def _kv_proj_forward(upstream):
    @takes_legacy_cache_names
    def forward(self, hidden_states: torch.Tensor, cache=None, conv_mask=None, cache_offset: int = 0, **kwargs):
        states = self.linear(hidden_states)
        states = self.sconv(states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        norm = self.norm
        if isinstance(norm, _UNWEIGHTED_RMS_NORMS):
            if (
                states.is_cuda and states.ndim == 4 and states.numel() > 0
                and states.dtype in (torch.bfloat16, torch.float16, torch.float32) and states.shape[-1] <= 512
                and not norm._forward_hooks and not norm._forward_pre_hooks
            ):
                return fused_unweighted_rmsnorm_transpose(states, float(norm.eps))
            return norm(states).transpose(1, 2)
        out = _apply_fast_l2_clip(norm, states, None, transpose_12=True)
        if out is not None:
            return out
        return norm(states).transpose(1, 2)
    return functools.wraps(upstream)(forward)


def _gated_output_proj_forward(upstream):
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            attn_output.is_cuda and hidden_states.is_cuda and attn_output.numel() > 0
            and attn_output.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            gate_logits = self.gate_proj(hidden_states)
            return self.linear(fused_sigmoid_gate_mul(attn_output, gate_logits))
        return upstream(self, attn_output, hidden_states)
    return functools.wraps(upstream)(forward)


def _experts_forward(upstream):
    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if (
            hidden_states.is_cuda and hidden_states.ndim == 2 and hidden_states.shape[0] > 0
            and hidden_states.dtype in (torch.bfloat16, torch.float16) and self.gate_up_proj.is_cuda
            and self.down_proj.is_cuda and getattr(self.gate_up_proj, "_local_tensor", None) is None
            and getattr(self.down_proj, "_local_tensor", None) is None and self.hidden_dim % 8 == 0
            and self.intermediate_dim % 8 == 0
        ):
            out_dtype = hidden_states.dtype
            tk_idx = top_k_index if top_k_index.dtype == torch.long else top_k_index.long()
            tk_w = top_k_weights if top_k_weights.dtype == torch.float32 else top_k_weights.float()
            sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
                tk_idx, tk_w, self.num_experts, None
            )
            sorted_tokens = MoEGatherPermute.apply(
                hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous(),
                sorted_token_idx, inv_map,
            )
            gup = self.gate_up_proj
            dp = self.down_proj
            w13 = (gup if gup.dtype == out_dtype else gup.to(out_dtype)).transpose(-2, -1)
            w2 = (dp if dp.dtype == out_dtype else dp.to(out_dtype)).transpose(-2, -1)
            with torch.amp.autocast("cuda", dtype=out_dtype):
                if use_cached_offs_gmm(hidden_states.device):
                    ol = offs.tolist()
                    slices = tuple((e, s, end) for e, (s, end) in enumerate(zip((0, *ol[:-1]), ol, strict=True)) if end > s)
                    gate_up = grouped_mm_cached_offs(sorted_tokens, w13, slices)
                    gated = self._apply_gate(gate_up)
                    expert_out = grouped_mm_cached_offs(gated, w2, slices)
                else:
                    gate_up = grouped_mm(sorted_tokens, w13, offs=offs)
                    gated = self._apply_gate(gate_up)
                    expert_out = grouped_mm(gated, w2, offs=offs)
            if expert_out.dtype != out_dtype:
                expert_out = expert_out.to(out_dtype)
            return MoEWeightedUnpermute.apply(
                expert_out if expert_out.is_contiguous() else expert_out.contiguous(),
                sorted_weights, sorted_token_idx, inv_map,
            )
        return upstream(self, hidden_states, top_k_index, top_k_weights)
    return functools.wraps(upstream)(forward)


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use. A checkpoint recompute
    replays the first pass's expert indices instead of re-ranking scores that rounding may reorder."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    scope = active_recompute_scope()
    if scope is not None and not inkling2_router_replay_enabled():
        scope = None
    slot = scope.slot(self, "topk_indices") if scope is not None else None
    if slot is not None and scope.is_recompute:
        indices = slot["indices"]
    else:
        indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        if slot is not None:
            slot["indices"] = indices.detach()
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, via a fused Triton kernel on CUDA (avoiding the
    ``[N, M, H]`` fp32 stack and norm intermediates) and plain matmuls on CPU."""
    norm = self.norm
    if isinstance(norm, _UNWEIGHTED_RMS_NORMS):
        hidden_size = partial_block_states.shape[-1]
        queries = self.query.float().view(-1, hidden_size)
        out = fused_attention_residual(block_states, partial_block_states, queries, norm.eps)
        return (out.squeeze(-2),) if queries.shape[0] == 1 else out.unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Uses fused Triton dual-RMSNorm+concat and
    dual-tanh residual blend on CUDA while calling each linear projection through its own module."""
    norm = self.norm
    if (
        fused_message_gate_enabled() and isinstance(norm, _UNWEIGHTED_RMS_NORMS) and hidden_states.is_cuda
        and message.is_cuda and hidden_states.numel() > 0 and hidden_states.shape == message.shape
        and hidden_states.dtype != torch.float64 and message.dtype != torch.float64
    ):
        down_dtype = self.down_proj.weight.dtype
        gate_in = fused_dual_rmsnorm_concat(hidden_states, message, norm.eps, down_dtype)
        gate_hidden = self.down_proj(gate_in)
        forget_dtype = self.forget_gate_proj.weight.dtype
        message_dtype = self.message_gate_proj.weight.dtype
        forget_logits = self.forget_gate_proj(
            gate_hidden if gate_hidden.dtype == forget_dtype else gate_hidden.to(forget_dtype)
        )
        message_logits = self.message_gate_proj(
            gate_hidden if gate_hidden.dtype == message_dtype else gate_hidden.to(message_dtype)
        )
        return fused_tanh_message_blend(hidden_states, message, forget_logits, message_logits)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([norm(hidden_states), norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, via the same fused Triton residual kernel on CUDA and plain matmuls on CPU."""
    norm = self.norm
    if isinstance(norm, _UNWEIGHTED_RMS_NORMS):
        queries = self.query[loop_layer_idx].float()
        return fused_attention_residual(block_states, partial_block_states, queries, norm.eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _softcapped_swiglu_forward(upstream):
    """Fused Triton softcapped SwiGLU on CUDA for non-EP (EP=1) Inkling 2 and Inkling-2-Mini experts."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        combine = resolve_softcapped_glu(self)
        if combine is not None and gate.is_cuda:
            return combine(gate, up)
        return upstream(self, gate, up)
    return functools.wraps(upstream)(forward)


def _experts_apply_gate(upstream):
    """Zero-copy packed Triton softcapped SwiGLU on ``[gate | up]`` for EP=1 eager and grouped-mm experts."""

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        combine = resolve_softcapped_glu(getattr(self, "act_fn", None))
        if combine is not None and gate_up.is_cuda:
            return combine.packed(gate_up)
        return upstream(self, gate_up)
    _apply_gate.__name__ = upstream.__name__
    _apply_gate.__doc__ = upstream.__doc__
    return _apply_gate


def _inkling2_head_forward(upstream, modeling, output_cls, *, is_multimodal: bool):
    """Chunked softcapped linear cross-entropy for Inkling 2 and Inkling-2-Mini heads when training with labels."""

    @takes_legacy_cache_names
    def forward(
        self,
        *args,
        labels: torch.LongTensor | None = None,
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
        plain_head = _is_plain_linear_head(head)
        use_fused = (self.training and has_labels) if skip_logits is None else bool(skip_logits)
        if not (
            use_fused and has_labels and plain_head and not wants_tuple and not use_token_scaling
            and fused_head_enabled() and len(args) <= 5
        ):
            return upstream(self, *args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
        backbone_kwargs = dict(kwargs)
        shift_labels = backbone_kwargs.pop("shift_labels", None)
        num_items_in_batch = backbone_kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = bool(backbone_kwargs.pop("return_token_accuracy", False))
        ignore_index = backbone_kwargs.pop("ignore_index", LABEL_IGNORE_INDEX)
        backbone_kwargs.pop("use_token_scaling", None)
        backbone_kwargs.pop("return_dict", None)
        outputs = self.model(*args, **backbone_kwargs)
        hidden_states = modeling.slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        transform = resolve_head_transform_spec(type(self)).transform(self.config)
        softcap = getattr(getattr(self, "logit_softcap", None), "softcap", None)
        if softcap is None:
            softcap = transform.softcap
        loss, token_accuracy = fused_chunked_softcapped_ce(
            head,
            hidden_states,
            labels,
            shift_labels=shift_labels,
            softcap=softcap,
            vocab_size=transform.vocab_size,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            return_token_accuracy=return_token_accuracy,
        )
        out_kwargs = {
            "loss": loss,
            "logits": None,
            "cache": outputs.cache,
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions,
            "router_logits": outputs.router_logits,
        }
        if is_multimodal:
            out_kwargs["image_outputs"] = outputs.image_outputs
            out_kwargs["video_outputs"] = outputs.video_outputs
        result = output_cls(**out_kwargs)
        if token_accuracy is not None:
            result.token_accuracy = token_accuracy
        return result
    return functools.wraps(upstream)(forward)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)
    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        fast = _apply_fast_l2_clip(self.norm, relative_states, position_ids, transpose_12=False)
        relative_states = fast if fast is not None else self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)
    return forward


def _recurrent_mask_forward(upstream):
    @functools.wraps(upstream)
    def create_recurrent_attention_mask(config, inputs_embeds, attention_mask, cache=None, **kwargs):
        if attention_mask is not None and attention_mask.ndim == 2:
            plan = current_active_token_plan()
            if plan is not None and plan.mask_all_ones and tuple(attention_mask.shape) == plan.mask_shape:
                return None
        return upstream(config, inputs_embeds, attention_mask, cache=cache, **kwargs)
    return create_recurrent_attention_mask


def _norm_fast_ok(norm: nn.Module) -> bool:
    return (
        not norm._forward_hooks and not norm._forward_pre_hooks
        and norm.weight.is_cuda and getattr(norm.weight, "_local_tensor", None) is None
    )


def _fast_norm_cast(norm: nn.Module, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if x.is_cuda and x.numel() > 0 and x.shape[-1] <= 4096 and _norm_fast_ok(norm):
        return fused_inkling2_rmsnorm(x, norm.weight, norm.variance_epsilon, out_dtype=dtype)
    return norm(x).to(dtype)


def _fast_msg_gate_norm_cast(gate: nn.Module, norm: nn.Module, x: torch.Tensor, msg: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    gnorm = gate.norm
    if (
        fused_message_gate_enabled() and isinstance(gnorm, _UNWEIGHTED_RMS_NORMS)
        and not gate._forward_hooks and not gate._forward_pre_hooks and _norm_fast_ok(norm)
        and x.is_cuda and msg.is_cuda and x.numel() > 0 and x.shape == msg.shape and x.shape[-1] <= 4096
        and x.dtype != torch.float64 and msg.dtype != torch.float64
    ):
        down_dtype = gate.down_proj.weight.dtype
        gate_hidden = gate.down_proj(fused_dual_rmsnorm_concat(x, msg, gnorm.eps, down_dtype))
        f_dt, m_dt = gate.forget_gate_proj.weight.dtype, gate.message_gate_proj.weight.dtype
        f_log = gate.forget_gate_proj(gate_hidden if gate_hidden.dtype == f_dt else gate_hidden.to(f_dt))
        m_log = gate.message_gate_proj(gate_hidden if gate_hidden.dtype == m_dt else gate_hidden.to(m_dt))
        return fused_tanh_blend_rmsnorm(x, msg, f_log, m_log, norm.weight, norm.variance_epsilon, dtype)
    return _fast_norm_cast(norm, gate(x, msg), dtype)


def _attn_res_raw_ok(mod: nn.Module) -> bool:
    return (
        isinstance(mod.norm, _UNWEIGHTED_RMS_NORMS)
        and not mod._forward_hooks and not mod._forward_pre_hooks
        and not mod.norm._forward_hooks and not mod.norm._forward_pre_hooks
    )


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call and runs the zero-copy CUDA fused layer path."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        cache = kwargs.get("cache")
        positions = kwargs.get("position_ids") if cache is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            is_loop = hasattr(self, "q_message_gate")
            max_pos = 3 if is_loop else 2
            if cache is None and len(args) >= 2 and len(args) <= max_pos:
                hidden_states, block_states = args[0], args[1]
                dtype = hidden_states.dtype
                if (
                    hidden_states.is_cuda and hidden_states.numel() > 0 and hidden_states.shape[-1] <= 4096
                    and dtype in (torch.bfloat16, torch.float16)
                ):
                    messages = args[2] if len(args) == 3 else kwargs.get("messages")
                    attention_mask = kwargs.get("attention_mask")
                    relative_distance = kwargs.get("relative_distance")
                    conv_mask = kwargs.get("conv_mask")
                    extra = {k: v for k, v in kwargs.items() if k not in ("messages", "attention_mask", "relative_distance", "conv_mask", "cache")}
                    block_residual = hidden_states
                    is_full = hasattr(self, "q_input_layernorm")
                    if not is_full:
                        h_in = self.attention_input(block_states, hidden_states)[0] if self.attention_input is not None else hidden_states
                        if messages is None:
                            if is_loop:
                                h_f = self.input_layernorm(h_in)
                                hidden_states, _ = attention(hidden_states=h_f.to(dtype), key_hidden_states=h_f.to(dtype), value_hidden_states=h_f.to(dtype), attention_mask=attention_mask, relative_distance=relative_distance, conv_mask=conv_mask, cache=None, **extra)
                            else:
                                h_norm = _fast_norm_cast(self.input_layernorm, h_in, dtype)
                                hidden_states, _ = attention(hidden_states=h_norm, attention_mask=attention_mask, relative_distance=relative_distance, conv_mask=conv_mask, cache=None, **extra)
                        else:
                            qm, km, vm, mm = messages.unbind(-2)
                            qh = _fast_msg_gate_norm_cast(self.q_message_gate, self.input_layernorm, h_in, qm, dtype)
                            kh = _fast_msg_gate_norm_cast(self.k_message_gate, self.input_layernorm, h_in, km, dtype)
                            vh = _fast_msg_gate_norm_cast(self.v_message_gate, self.input_layernorm, h_in, vm, dtype)
                            hidden_states, _ = attention(hidden_states=qh, key_hidden_states=kh, value_hidden_states=vh, attention_mask=attention_mask, relative_distance=relative_distance, conv_mask=conv_mask, cache=None, **extra)
                    else:
                        if self.attention_input is None:
                            qh = _fast_norm_cast(self.q_input_layernorm, hidden_states, dtype)
                            kh = _fast_norm_cast(self.k_input_layernorm, hidden_states, dtype)
                            vh = _fast_norm_cast(self.v_input_layernorm, hidden_states, dtype)
                        elif messages is None and _attn_res_raw_ok(self.attention_input) and _norm_fast_ok(self.q_input_layernorm) and _norm_fast_ok(self.k_input_layernorm) and _norm_fast_ok(self.v_input_layernorm) and self.q_input_layernorm.variance_epsilon == self.k_input_layernorm.variance_epsilon == self.v_input_layernorm.variance_epsilon:
                            qkv = fused_attention_residual(block_states, hidden_states, self.attention_input.query.float().view(-1, hidden_states.shape[-1]), self.attention_input.norm.eps)
                            qh, kh, vh = fused_triple_rmsnorm(qkv, self.q_input_layernorm.weight, self.k_input_layernorm.weight, self.v_input_layernorm.weight, self.q_input_layernorm.variance_epsilon, dtype)
                        else:
                            qh_in, kh_in, vh_in = self.attention_input(block_states, hidden_states)
                            if messages is None:
                                qh = _fast_norm_cast(self.q_input_layernorm, qh_in, dtype)
                                kh = _fast_norm_cast(self.k_input_layernorm, kh_in, dtype)
                                vh = _fast_norm_cast(self.v_input_layernorm, vh_in, dtype)
                            else:
                                qm, km, vm, mm = messages.unbind(-2)
                                qh = _fast_msg_gate_norm_cast(self.q_message_gate, self.q_input_layernorm, qh_in, qm, dtype)
                                kh = _fast_msg_gate_norm_cast(self.k_message_gate, self.k_input_layernorm, kh_in, km, dtype)
                                vh = _fast_msg_gate_norm_cast(self.v_message_gate, self.v_input_layernorm, vh_in, vm, dtype)
                        hidden_states, _ = attention(hidden_states=qh, key_hidden_states=kh, value_hidden_states=vh, attention_mask=attention_mask, relative_distance=relative_distance, conv_mask=conv_mask, cache=None, **extra)
                    hidden_states = self.post_attention_convolution(hidden_states, cache=None, conv_mask=conv_mask, **extra)
                    if self.is_block_boundary:
                        residual = hidden_states = hidden_states.float()
                        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
                    else:
                        residual = hidden_states = fused_add_cast(block_residual, hidden_states, torch.float32)
                    hidden_states = self.mlp_input(block_states, hidden_states)[0]
                    if messages is not None:
                        hidden_states = _fast_msg_gate_norm_cast(self.mlp_message_gate, self.post_attention_layernorm, hidden_states, mm, dtype)
                    else:
                        hidden_states = _fast_norm_cast(self.post_attention_layernorm, hidden_states, dtype)
                    hidden_states = self.mlp(hidden_states)
                    hidden_states = self.post_mlp_convolution(hidden_states, cache=None, conv_mask=conv_mask, **extra)
                    return fused_add_cast(residual, hidden_states, dtype)
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None
    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _validated_convolution_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Document positions for CUDA short convolutions without any device-to-host sync: both the fused Triton kernels
    and the masked CUDA fallback handle broadcast ``[1, S]`` and per-row ``[B, S]`` ``position_ids`` directly."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return None
    if positions.shape[0] not in (1, hidden_states.shape[0]):
        return None
    return positions


def _can_use_fused_short_conv(
    convolution,
    hidden_states: torch.Tensor,
    cache,
    conv_mask: torch.Tensor | None,
    positions: torch.Tensor | None,
    kwargs: dict,
) -> bool:
    if not (
        fused_short_conv_enabled() and cache is None and kwargs.get("seq_idx") is None and hidden_states.is_cuda
        and hidden_states.dim() == 3 and hidden_states.numel() > 0
        and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= convolution.conv_kernel_size <= 8
    ):
        return False
    if positions is not None and (
        not positions.is_cuda
        or positions.shape[-1] != hidden_states.shape[1]
        or positions.shape[0] not in (1, hidden_states.shape[0])
    ):
        return False
    return not (
        conv_mask is not None
        and (not conv_mask.is_cuda or conv_mask.dim() != 2 or conv_mask.shape != hidden_states.shape[:2])
    )


def _short_convolution_masked_fallback(
    convolution, hidden_states: torch.Tensor, conv_mask: torch.Tensor | None, positions: torch.Tensor
) -> torch.Tensor:
    """Zero-sync masked short-convolution path: removes cross-document taps via boolean masks instead of ``nonzero``."""
    input_dtype = hidden_states.dtype
    residual = hidden_states.float()
    context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
    weight = convolution.conv1d.weight.squeeze(1)
    out = inkling2_modeling.causal_conv1d_fn(context, weight, convolution.conv1d.bias)
    seq_len = context.shape[-1]
    # Output t sums weight[:, K - 1 - lag] * x[t - lag]; mask out terms where position < lag <= t without host sync.
    for lag in range(1, min(convolution.conv_kernel_size, seq_len)):
        cross = (positions[:, lag:] < lag).to(context.dtype).unsqueeze(1)
        leaked = weight[:, convolution.conv_kernel_size - 1 - lag].view(1, -1, 1) * context[:, :, :-lag] * cross
        out = out - F.pad(leaked.to(out.dtype), (lag, 0))
    out = (out.transpose(1, 2) + residual) / math.sqrt(convolution.conv_kernel_size + 1)
    return out.to(input_dtype)


def _dynamic_short_convolution_masked_fallback(
    convolution,
    hidden_states: torch.Tensor,
    dynamic_input: torch.Tensor,
    conv_mask: torch.Tensor | None,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync masked dynamic short-convolution path supporting both ``[1, S]`` and ``[B, S]`` ``position_ids``."""
    kernel_size = convolution.conv_kernel_size
    input_dtype = hidden_states.dtype
    batch_size, seq_len, hidden_size = hidden_states.shape
    dynamic_weights = convolution.weight_proj(dynamic_input).float()
    dynamic_weights = dynamic_weights.view(batch_size, seq_len, convolution.num_heads, 1, kernel_size)
    weights = convolution.static_weight.float().T.view(convolution.num_heads, -1, kernel_size) + dynamic_weights
    # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
    reach = positions[:, :, None] >= torch.arange(kernel_size, device=positions.device)
    weights = weights * reach[:, :, None, None, :]
    residual = hidden_states.float()
    context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
    context = F.pad(context, (kernel_size - 1, 0))
    windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
    windows = windows.reshape(batch_size, seq_len, convolution.num_heads, -1, kernel_size)
    out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
    return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)


def _short_convolution_forward(upstream):
    """Fused deterministic Triton depthwise causal short convolution on CUDA (handling both single-document and
    packed multi-document rows without host syncs or transposes), with exact upstream fallback for CPU and cache."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and hidden_states.is_cuda:
            positions = _validated_convolution_positions(self, hidden_states)
            conv1d = self.conv1d
            if (
                _can_use_fused_short_conv(self, hidden_states, cache, conv_mask, positions, kwargs)
                and not conv1d._forward_hooks and not conv1d._forward_pre_hooks
                and getattr(conv1d.weight, "_local_tensor", None) is None and conv1d.weight.is_cuda
                and conv1d.weight.dtype in (torch.bfloat16, torch.float16, torch.float32) and ( conv1d.bias is None
                or (conv1d.bias.is_cuda and getattr(conv1d.bias, "_local_tensor", None) is None) )
                and conv1d.groups == hidden_states.shape[-1] and conv1d.stride == (1,) and conv1d.dilation == (1,)
                and conv1d.weight.shape == (hidden_states.shape[-1], 1, self.conv_kernel_size)
            ):
                return fused_short_convolution(
                    hidden_states, conv1d.weight.squeeze(1), conv1d.bias, positions, conv_mask
                )
            if (
                positions is not None and positions.is_cuda and positions.shape[-1] == hidden_states.shape[1]
                and kwargs.get("seq_idx") is None
            ):
                return _short_convolution_masked_fallback(self, hidden_states, conv_mask, positions)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)
    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused deterministic Triton dynamic short convolution on CUDA (avoiding ``[B, S, H, K]`` fp32 window and
    weight materialization while keeping ``weight_proj`` on its own linear module), with exact fallback otherwise."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and hidden_states.is_cuda:
            positions = _validated_convolution_positions(self, hidden_states)
            hidden_size = hidden_states.shape[-1]
            if (
                _can_use_fused_short_conv(self, hidden_states, cache, conv_mask, positions, kwargs)
                and self.num_heads > 0 and hidden_size % self.num_heads == 0
                and getattr(self.static_weight, "_local_tensor", None) is None and self.static_weight.is_cuda
                and self.static_weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and self.static_weight.shape == (self.conv_kernel_size, hidden_size)
            ):
                batch_size, seq_len, _ = hidden_states.shape
                dynamic_weights = self.weight_proj(dynamic_input).view(
                    batch_size, seq_len, self.num_heads, self.conv_kernel_size
                )
                return fused_dynamic_short_convolution(
                    hidden_states, self.static_weight, dynamic_weights, positions, conv_mask
                )
            if (
                positions is not None and positions.is_cuda and positions.shape[-1] == hidden_states.shape[1]
                and kwargs.get("seq_idx") is None
            ):
                return _dynamic_short_convolution_masked_fallback(
                    self, hidden_states, dynamic_input, conv_mask, positions
                )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        return _dynamic_short_convolution_masked_fallback(
            self, hidden_states, dynamic_input, conv_mask, self.document_positions
        )
    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")
    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
        "softcapped_swiglu": cls("SoftcappedSwiGLU").forward,
        "experts_apply_gate": cls("Experts")._apply_gate,
        "experts_forward": cls("Experts").forward,
        "rms_norm": cls("RMSNorm").forward,
        "unweighted_rms_norm": cls("UnweightedRMSNorm").forward,
        "query_proj": cls("QueryProjection").forward,
        "kv_proj": cls("KeyValueProjection").forward,
        "gated_output_proj": cls("GatedOutputProjection").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(upstream["softcapped_swiglu"], ("self", "gate", "up"), "_softcapped_swiglu_forward")
    verify_upstream_parameters(upstream["experts_apply_gate"], ("self", "gate_up"), "_experts_apply_gate")
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    if hasattr(modeling, "create_recurrent_attention_mask"):
        modeling.create_recurrent_attention_mask = _recurrent_mask_forward(modeling.create_recurrent_attention_mask)
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward(upstream["softcapped_swiglu"]))
    cls("Experts")._apply_gate = _experts_apply_gate(upstream["experts_apply_gate"])
    patch_layer_forward(cls("Experts"), _experts_forward(upstream["experts_forward"]))
    patch_layer_forward(cls("RMSNorm"), _rms_norm_forward(upstream["rms_norm"]))
    patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward(upstream["unweighted_rms_norm"]))
    patch_layer_forward(cls("QueryProjection"), _query_proj_forward(upstream["query_proj"]))
    patch_layer_forward(cls("KeyValueProjection"), _kv_proj_forward(upstream["kv_proj"]))
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_proj_forward(upstream["gated_output_proj"]))
    output_cls = cls("CausalLMOutputWithPast")
    for head_name, is_multimodal in (("ForCausalLM", False), ("ForConditionalGeneration", True)):
        head_cls = cls(head_name)
        patch_layer_forward(
            head_cls, _inkling2_head_forward(head_cls.forward, modeling, output_cls, is_multimodal=is_multimodal)
        )
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    install_fused_peft_lora(patch_layer_forward)
