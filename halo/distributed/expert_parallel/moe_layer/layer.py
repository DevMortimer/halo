"""``EPMoELayerBase``, the base of every family's EP layer: construction, the dispatch -> expert compute -> combine
forward and the expert-parameter views; the rest are mixins."""

from __future__ import annotations

import contextlib
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import deep_ep, deep_ep_available
from halo.distributed.expert_parallel.deepep.capacity import GIN_MAX_TOKENS_PER_RANK, capacity_scope
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher, _restore_tensor_async
from halo.distributed.expert_parallel.deepep.settings import (
    EP_PIPELINE_AUTO,
    EP_PIPELINE_CHUNKS,
    EP_PIPELINE_MAX_TOKENS_PER_CHUNK,
)
from halo.distributed.expert_parallel.moe_layer.balancing_bias import EPBalancingBiasMixin
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.expert_lora import EPExpertLoraMixin
from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin
from halo.distributed.expert_parallel.moe_layer.routing import EPRoutingMixin
from halo.distributed.grad_reduce import SumAcrossGroup, SumGradAcrossGroup
from halo.env import env_flag
from halo.hardware import current_device
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Opt-in overlap of the shared-expert FFN with the latency-bound dispatch all-to-all; one stream per device.
_SHARED_OVERLAP_ENABLED = env_flag("HALO_EP_SHARED_OVERLAP")
_shared_overlap_streams: dict[int, torch.cuda.Stream] = {}
# Dedicated communication stream per device for modulo-pipelined token-sliced DeepEP dispatch/combine.
_ep_comm_streams: dict[int, torch.cuda.Stream] = {}
# Cached world-max token count per (dispatch_group_id, capacity_scope.generation) for rank-uniform auto slicing.
_pipeline_max_tokens_cache: dict[tuple[int, int], int] = {}


def _get_ep_comm_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _ep_comm_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _ep_comm_streams[idx] = stream
    return stream


class _StartOrderToken(torch.autograd.Function):
    """Derives a zero-byte ordering token anchored on a grad-requiring input without allocating a leaf grad."""

    @staticmethod
    def forward(ctx, anchor: torch.Tensor) -> torch.Tensor:
        return anchor.new_empty(0)

    @staticmethod
    def backward(ctx, grad_token: torch.Tensor) -> None:
        return None


class _AttachOrderToken(torch.autograd.Function):
    """Attaches the final pipeline ordering token to the combined output so backward runs collectives in strict
    reverse pipeline order across all EP ranks while overlapping expert backward on the compute stream."""

    @staticmethod
    def forward(ctx, output: torch.Tensor, order_token: torch.Tensor) -> torch.Tensor:
        ctx.token_dtype = order_token.dtype
        ctx.token_device = order_token.device
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return grad_output, torch.empty(0, dtype=ctx.token_dtype, device=ctx.token_device)


class _PipelinedEPFunction(torch.autograd.Function):
    """Explicit 3-stage modulo software pipeline (Rau 1981 / Lam 1988 / COMET 2025) across comm and compute streams
    for BOTH forward and backward. Avoids PyTorch autograd's sequence_nr LIFO serialization so combine_backward(c-1)
    and dispatch_backward(c+1) genuinely overlap with expert_backward(c) while guaranteeing rank-uniform collective
    ordering across all EP ranks with zero host syncs."""

    @staticmethod
    def forward(
        ctx,
        layer: EPMoELayerBase,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        num_chunks: int,
        *trainable_params: torch.Tensor,
    ) -> torch.Tensor:
        dispatcher = layer.dispatcher
        scope = active_recompute_scope()
        if scope is None and layer.training and in_backward_pass():
            raise RuntimeError(
                f"{type(layer).__name__}: training forward inside backward with no EP checkpoint "
                f"scope (install_recompute_scopes is required for EP checkpointing)."
            )

        flat_chunks = flat.tensor_split(num_chunks, dim=0)
        expert_chunks = experts.tensor_split(num_chunks, dim=0)
        weight_chunks = weights.tensor_split(num_chunks, dim=0)

        compute_stream = torch.cuda.current_stream(flat.device)
        comm_stream = _get_ep_comm_stream(flat.device)
        comm_stream.wait_stream(compute_stream)
        for c in range(num_chunks):
            flat_chunks[c].record_stream(comm_stream)
            expert_chunks[c].record_stream(comm_stream)
            weight_chunks[c].record_stream(comm_stream)

        dispatched: list[tuple | None] = [None] * num_chunks
        dispatch_ready: list[torch.cuda.Event | None] = [None] * num_chunks
        handles: list[object] = [None] * num_chunks
        rx_leaves: list[torch.Tensor | None] = [None] * num_chunks
        rw_leaves: list[torch.Tensor | None] = [None] * num_chunks
        out_chunks: list[torch.Tensor | None] = [None] * num_chunks
        combined_chunks: list[torch.Tensor] = []

        def _launch_dispatch(idx: int) -> None:
            with torch.cuda.stream(comm_stream), layer._perf("ep.dispatch"):
                if scope is not None and scope.is_recompute:
                    slot = scope.slot(layer, "dispatch")
                    recv_x = slot["recv_x"]
                    recv_topk_idx = slot["recv_topk_idx"]
                    recv_topk_weights = slot["recv_topk_weights"]
                    handle = slot["handle"]
                    recv_counts = slot["recv_counts"]
                else:
                    xc = flat_chunks[idx].contiguous()
                    ic = expert_chunks[idx].contiguous()
                    if deep_ep_available():
                        ic = ic.to(deep_ep().topk_idx_t)
                    wc = weight_chunks[idx].to(dtype=torch.float32).contiguous()
                    dispatcher._ensure_buffer(xc.shape[0], ic.shape[1])
                    recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = (
                        dispatcher.backend.dispatch_forward(xc, ic, wc)
                    )
                evt = torch.cuda.Event()
                evt.record(comm_stream)
            dispatched[idx] = (recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)
            dispatch_ready[idx] = evt

        _launch_dispatch(0)
        need_w_grad = weights.requires_grad
        for c in range(num_chunks):
            if c + 1 < num_chunks:
                _launch_dispatch(c + 1)

            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatched[c]
            dispatched[c] = None
            handles[c] = handle
            compute_stream.wait_event(dispatch_ready[c])
            recv_x.record_stream(compute_stream)
            if recv_topk_idx is not None:
                recv_topk_idx.record_stream(compute_stream)
            if recv_topk_weights is not None:
                recv_topk_weights.record_stream(compute_stream)

            rx_leaf = recv_x.detach().requires_grad_(True)
            rw_leaf = recv_topk_weights.detach().requires_grad_(need_w_grad) if recv_topk_weights is not None else None
            rx_leaves[c] = rx_leaf
            rw_leaves[c] = rw_leaf
            with torch.enable_grad(), layer._perf("ep.expert_compute"):
                out_c = layer._compute_experts(rx_leaf, recv_topk_idx, rw_leaf, input_dtype, recv_counts=recv_counts)
            out_chunks[c] = out_c
            compute_done = torch.cuda.Event()
            compute_done.record(compute_stream)

            with torch.cuda.stream(comm_stream), layer._perf("ep.combine"):
                comm_stream.wait_event(compute_done)
                out_det = out_c.detach()
                out_det.record_stream(comm_stream)
                if scope is not None and scope.is_recompute:
                    slot = scope.slot(layer, "combine")
                    if "combined" in slot:
                        comb_c = slot["combined"]
                    elif "combined_host" in slot:
                        host_buf, copy_done = slot["combined_host"]
                        comb_c = _restore_tensor_async(host_buf, copy_done, out_det.device)
                    else:
                        shape, dtype, device = slot["combined_meta"]
                        comb_c = torch.empty(shape, dtype=dtype, device=device)
                else:
                    wc_comb = recv_topk_weights.detach().to(dtype=torch.float32).contiguous()
                    comb_c = dispatcher.backend.combine_forward(out_det.contiguous(), wc_comb, handle)
            combined_chunks.append(comb_c)

        with torch.cuda.stream(comm_stream):
            out = torch.cat(combined_chunks, dim=0)
        compute_stream.wait_stream(comm_stream)
        out.record_stream(compute_stream)

        ctx.layer = layer
        ctx.handles = handles
        ctx.rx_leaves = rx_leaves
        ctx.rw_leaves = rw_leaves
        ctx.out_chunks = out_chunks
        ctx.input_dtype = input_dtype
        ctx.flat_dtype = flat.dtype
        ctx.weights_dtype = weights.dtype
        ctx.num_chunks = num_chunks
        ctx.need_flat_grad = flat.requires_grad
        ctx.need_w_grad = need_w_grad
        ctx.trainable_params = trainable_params
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        layer: EPMoELayerBase = ctx.layer
        dispatcher = layer.dispatcher
        num_chunks: int = ctx.num_chunks
        handles = ctx.handles
        rx_leaves = ctx.rx_leaves
        rw_leaves = ctx.rw_leaves
        out_chunks = ctx.out_chunks
        trainable_params = ctx.trainable_params
        need_w_grad = ctx.need_w_grad

        compute_stream = torch.cuda.current_stream(grad_out.device)
        comm_stream = _get_ep_comm_stream(grad_out.device)
        comm_stream.wait_stream(compute_stream)
        grad_out.record_stream(comm_stream)

        with torch.cuda.stream(comm_stream):
            grad_chunks = grad_out.tensor_split(num_chunks, dim=0)

        comb_bwd_out: list[torch.Tensor | None] = [None] * num_chunks
        comb_bwd_ready: list[torch.cuda.Event | None] = [None] * num_chunks
        grad_flat_chunks: list[torch.Tensor | None] = [None] * num_chunks
        grad_w_chunks: list[torch.Tensor | None] = [None] * num_chunks
        param_grads: list[torch.Tensor | None] = [None] * len(trainable_params)

        def _launch_combine_bwd(idx: int) -> None:
            with torch.cuda.stream(comm_stream):
                gx = dispatcher.backend.combine_backward(grad_chunks[idx].contiguous(), handles[idx])
                if gx.dtype != ctx.input_dtype:
                    gx = gx.to(ctx.input_dtype)
                evt = torch.cuda.Event()
                evt.record(comm_stream)
            comb_bwd_out[idx] = gx
            comb_bwd_ready[idx] = evt

        # Prologue: launch combine_backward(C-1) on comm_stream.
        _launch_combine_bwd(num_chunks - 1)

        # Exact mirror modulo pipeline: prefetch combine_backward(c-1) on comm_stream before expert_bwd(c)
        # on compute_stream, then queue dispatch_backward(c) on comm_stream to overlap with expert_bwd(c-1).
        for c in range(num_chunks - 1, -1, -1):
            if c - 1 >= 0:
                _launch_combine_bwd(c - 1)

            grad_exp_c = comb_bwd_out[c]
            comb_bwd_out[c] = None
            compute_stream.wait_event(comb_bwd_ready[c])
            grad_exp_c.record_stream(compute_stream)

            grad_inputs: list[torch.Tensor] = [rx_leaves[c]]
            if need_w_grad and rw_leaves[c] is not None:
                grad_inputs.append(rw_leaves[c])
            param_offset = len(grad_inputs)
            grad_inputs.extend(trainable_params)

            with torch.enable_grad():
                grads = torch.autograd.grad(
                    out_chunks[c],
                    grad_inputs,
                    grad_outputs=grad_exp_c,
                    allow_unused=True,
                )
            # Release chunk activations immediately once its backward finishes.
            out_chunks[c] = None
            rx_leaves[c] = None
            rw_leaves[c] = None

            grad_rx = grads[0] if grads[0] is not None else grad_exp_c.new_zeros(grad_exp_c.shape)
            grad_rw = grads[1] if (need_w_grad and param_offset == 2) else None
            for i, pgrad in enumerate(grads[param_offset:]):
                if pgrad is not None:
                    if param_grads[i] is None:
                        param_grads[i] = pgrad
                    else:
                        param_grads[i] = param_grads[i] + pgrad

            bwd_done = torch.cuda.Event()
            bwd_done.record(compute_stream)

            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(bwd_done)
                grad_rx.record_stream(comm_stream)
                if grad_rw is not None:
                    grad_rw.record_stream(comm_stream)
                gf_c, gw_c = dispatcher.backend.dispatch_backward(grad_rx.contiguous(), grad_rw, handles[c])
                if gf_c.dtype != ctx.flat_dtype:
                    gf_c = gf_c.to(ctx.flat_dtype)
                if gw_c is not None and gw_c.dtype != ctx.weights_dtype:
                    gw_c = gw_c.to(ctx.weights_dtype)
            grad_flat_chunks[c] = gf_c
            grad_w_chunks[c] = gw_c

        with torch.cuda.stream(comm_stream):
            grad_flat = torch.cat(grad_flat_chunks, dim=0) if ctx.need_flat_grad else None
            grad_weights = (
                torch.cat(grad_w_chunks, dim=0)
                if (need_w_grad and all(gw is not None for gw in grad_w_chunks))
                else None
            )
        compute_stream.wait_stream(comm_stream)
        if grad_flat is not None:
            grad_flat.record_stream(compute_stream)
        if grad_weights is not None:
            grad_weights.record_stream(compute_stream)
        return (None, grad_flat, None, grad_weights, None, None, *param_grads)


class EPMoELayerBase(
    EPExpertComputeMixin,
    EPRoutingMixin,
    EPGradSyncMixin,
    EPExpertLoraMixin,
    EPGatherMixin,
    EPBalancingBiasMixin,
    nn.Module,
    ABC,
):
    """Base class for EP MoE layers on DeepEP. A family subclasses it, fills in the declarations below, implements
    ``forward`` and overrides the ``_adopt_*`` hooks and compute kernels its expert layout needs."""

    FAMILY: ClassVar[MoEFamilySpec]

    # HF class name(s) of the MoE block this EP layer replaces; ``roster.MOE_LAYER_MAP`` claims them.
    HF_MODULE_NAMES: tuple[str, ...] = ()

    # Whether the layer adopts a container the frozen loader filled per ``FAMILY.frozen_expert_slots`` as frozen
    # quantized banks; ``roster.frozen_bank_families`` unions the families that do.
    SUPPORTS_FROZEN_BANKS: ClassVar[bool] = False

    # The family's checkpoint name, which becomes the export key in ``replicated_named_params``; resolved per instance
    # from ``FAMILY.shared_expert_attrs`` for a family that declares one.
    _shared_expert_attr: str = "shared_experts"

    # A declared shared expert is always built unless a family says otherwise, as adopting nothing after an upstream
    # rename would drop it from every output. False where the block may lack one, as a configuration and no rename.
    _SHARED_EXPERT_REQUIRED: bool = True

    # Attribute the router hangs off, on the wrapped HF block and on this EP layer, declared once per family so the
    # probe, the fp32 upcast and the grad-sync hook cannot point at different modules. ``None``: the router is external
    # (Gemma4's sibling module), so nothing is adopted, no routing knob read, and only expert grad-sync hooks register.
    _ROUTER_ATTR: str | None = "gate"
    # Class-level defaults so lightweight test subclasses that bypass _init_ep_state still inherit them cleanly.
    _ep_pipeline_chunks: int | None = None
    _replay_combine_needs_values: bool = False

    def __init__(self, original_layer: nn.Module, ep_config: EPConfig, weights_already_sharded: bool = False):
        """Wrap ``original_layer``'s MoE compute. Every family runs this order and overrides a step's hook, never the
        sequence. ``weights_already_sharded``: the lazy loader already sliced the experts to this rank's range."""
        router = self._declared_router(original_layer)
        experts = self._find_experts_container(original_layer)
        self._init_ep_state(ep_config, self._detect_hidden_dim(router, experts))
        if router is not None:
            setattr(self, self._ROUTER_ATTR, router)
        self._adopt_routing(original_layer)
        self._adopt_shared_experts(original_layer)
        self._adopt_expert_compute(original_layer, experts)
        self._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
        self._finalize_expert_init()
        self._log_init_summary(*self._init_summary_extras(original_layer))

    @classmethod
    def detect_num_experts(cls, layer: nn.Module) -> int:
        """The routed-expert count off the expert container: a per-expert ``nn.ModuleList``'s length, else its
        ``num_experts``."""
        experts = cls._find_experts_container(layer)
        return len(experts) if isinstance(experts, nn.ModuleList) else experts.num_experts

    def frozen_bank_weight_count(self) -> int:
        """Weights of this rank's experts held in frozen banks: buffers, so no parameter count includes them."""
        return 0

    def expert_named_params(self) -> list:
        """``(name, param)`` for this rank's expert weights, then its expert LoRA adapters; a family's layout is
        declared in ``FAMILY.expert_weight_roots``, not overridden here."""
        return self._base_expert_named_params() + self.expert_lora_named_params()

    def replicated_named_params(self) -> list:
        """``(name, param)`` for the fully replicated submodules the router hook DP-averages: the shared expert, empty
        when its slot is ``None``. Qwen3.5/3.6 and Nemotron-H extend it for their other replicated modules."""
        return self._submodule_named_params(
            [(self._shared_expert_attr, getattr(self, self._shared_expert_attr, None))]
        )

    @abstractmethod
    def forward(self, hidden_states: torch.Tensor, **kwargs): ...

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        for attr in cls.FAMILY.experts_container_attrs:
            if hasattr(layer, attr):
                return getattr(layer, attr)
        raise AttributeError(
            f"{cls.__name__} declares FAMILY.experts_container_attrs={cls.FAMILY.experts_container_attrs}, "
            f"but {type(layer).__name__} carries none of them - the family renamed its expert container "
            f"upstream. Update the family spec."
        )

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The router projection's input width, else the fused experts' ``gate_up_proj [E, 2M, H]``."""
        if router is not None and hasattr(router, "weight"):
            return router.weight.shape[1]
        return cls._require_fused_experts(experts).gate_up_proj.shape[2]

    def _init_ep_state(self, ep_config: EPConfig, hidden_dim: int):
        """Build the EP state every EP layer shares; callable without an HF block, as construction probes do."""
        super().__init__()
        self.ep_config = ep_config
        self.num_experts = ep_config.num_experts
        self.experts_per_rank = ep_config.experts_per_rank
        self.ep_rank = ep_config.ep_rank
        self.ep_size = ep_config.ep_size
        self.expert_start = ep_config.expert_start_idx
        self.expert_end = ep_config.expert_end_idx
        self.hidden_dim = hidden_dim

        self.expert_tp_size = ep_config.expert_tp_size
        self.expert_tp_rank = ep_config.expert_tp_rank
        self.expert_tp_group = ep_config.expert_tp_group
        if self.expert_tp_size > 1 and self.expert_tp_group is None:
            raise RuntimeError(
                f"expert_tensor_parallel_size={self.expert_tp_size} requires expert_tp_group to be created in "
                f"EPConfig process group setup. Got expert_tp_group=None."
            )

        self.fp32_router = ep_config.fp32_router
        self.fp32_experts = ep_config.fp32_experts

        self.dispatcher = DeepEPDispatcher(ep_config, self.num_experts, hidden_dim)
        self._grad_sync_hooks = []

        self._use_grouped_mm = ep_config.grouped_gemm_enabled

        # Latched on the first forward: at init the eager loader may still hold this layer on CPU.
        self._expert_kernels_warmed = False

        # Not cacheable once experts are FSDP2-managed: the unsharded param's version counter is pinned,
        # so the per-step quant cache would serve step-0 weights forever.
        self._lowp = None
        self._lowp_weight_cacheable = True

        # Empty = no expert LoRA, so the hot path is one set-membership check.
        self._expert_lora_attrs: frozenset[str] = frozenset()
        self.expert_lora_scaling: float = 1.0
        self.expert_lora_dropout: nn.Module = nn.Identity()
        # Cleared by disable_expert_adapters: the adapters are not peft-managed.
        self._expert_adapters_enabled: bool = True

        # Routing replay (plain attrs, FSDP2-ignored, not exported): ``[T, top_k]`` global ids, -1 = natural.
        self._forced_topk_indices: torch.Tensor | None = None
        # The cursor wraps over a mask spanning chunked forwards; the total tells "never consumed" from
        # k full passes.
        self._forced_cursor: int = 0
        self._forced_consumed_total: int = 0
        self._capture_routing: bool = False
        self._captured_routing_chunks: list[torch.Tensor] = []
        # [flipped, forced] token counts, device-side; the reader syncs once per logging step.
        self._replay_flip_counts: torch.Tensor | None = None

        # Labels the dispatch / expert-compute / combine spans at no device cost; benchmark_sft_ep.py
        # --comm_profile swaps in EPSpanTimer.time_operation, which syncs per span to time it.
        self._perf: Callable[[str], contextlib.AbstractContextManager] = torch.profiler.record_function
        # Optional per-layer override for token-sliced modulo pipelining (None reads env/auto policy).
        self._ep_pipeline_chunks: int | None = None
        # Set True automatically when an enclosing decoder block reads combined values (e.g. post-MoE norm).
        self._replay_combine_needs_values: bool = False

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """Read the routing knobs the forward consumes. An override calls ``super()`` first and may read the router."""
        self.top_k = self._find_top_k(original_layer)

    def _adopt_shared_experts(self, original_layer: nn.Module) -> None:
        """Adopt the shared expert under the first ``FAMILY.shared_expert_attrs`` spelling carried (its export key)."""
        if not self.FAMILY.shared_expert_attrs:
            return
        for attr in self.FAMILY.shared_expert_attrs:
            if not hasattr(original_layer, attr):
                continue
            shared = getattr(original_layer, attr)
            if shared is None and self._SHARED_EXPERT_REQUIRED:
                continue  # a later declared spelling may still carry the module; else the raise below
            self._shared_expert_attr = attr
            setattr(self, attr, shared)
            return
        if self._SHARED_EXPERT_REQUIRED:
            raise AttributeError(
                f"{type(self).__name__} declares FAMILY.shared_expert_attrs={self.FAMILY.shared_expert_attrs} as "
                f"always built, but {type(original_layer).__name__} carries no such module - the "
                f"family renamed it upstream. A tolerant fallback would silently drop the shared "
                f"expert from every output."
            )
        # Declared but absent (LFM-2 ships none): register the slot so the shared leg reads None.
        self._shared_expert_attr = self.FAMILY.shared_expert_attrs[0]
        setattr(self, self._shared_expert_attr, None)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """A family reads its extra constants here directly, so an upstream rename raises instead of defaulting."""
        self._resolve_activation(experts, original_layer=original_layer)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        self._init_fused_glu_params(experts, weights_already_sharded=weights_already_sharded)

    def _finalize_expert_init(self) -> None:
        """Device, expert LoRA, fp32 upcasts, grad-sync hooks. The upcast keeps the LoRA freeze's ``requires_grad`` and
        rebinds each tensor, so the hooks register after it."""
        self.to(self._resident_device())
        self._init_expert_lora()
        self._upcast_router_to_fp32()
        self._upcast_experts_to_fp32()
        self._install_gradient_sync_hooks()

    def _resident_device(self) -> torch.device:
        """A layer materialized on CPU stays for the trainer to move; one with no real device goes to this rank's."""
        device = next((p.device for p in self.parameters()), None)
        return current_device() if device is None or device.type == "meta" else device

    def _init_summary_extras(self, original_layer: nn.Module) -> tuple[str, ...]:
        """This family's extra fields for the construction line; an override extends ``super()``."""
        return ()

    def _log_init_summary(self, *extras: str) -> None:
        """Rank-uniform fields at INFO on the main process only (thousands of identical lines at scale otherwise), this
        rank's expert range at DEBUG."""
        logger.debug(
            f"{type(self).__name__}: EP rank {self.ep_rank} owns experts "
            f"{self.expert_start}-{self.expert_end - 1} of {self.num_experts}"
        )
        if not is_global_main_process():
            return
        fields = [f"{self.expert_end - self.expert_start}/{self.num_experts} experts per EP rank"]
        fields.append(f"wire_width={self.hidden_dim}")
        if hasattr(self, "top_k"):
            fields.append(f"top_k={self.top_k}")
        if self.FAMILY.shared_expert_attrs:
            shared = getattr(self, self._shared_expert_attr, None) is not None
            fields.append(f"{self._shared_expert_attr}={'yes' if shared else 'no'}")
        fields += [
            *extras,
            f"grouped_mm={self._use_grouped_mm}",
            f"glu_combine={self._glu_combine_name()}",
            f"fp32_router={self.fp32_router}",
            f"fp32_experts={self.fp32_experts}",
        ]
        logger.info(f"{type(self).__name__}: {', '.join(fields)}")

    def _base_expert_named_params(self) -> list:
        return [(n, getattr(self, n)) for n in self.FAMILY.expert_weight_roots if hasattr(self, n)]

    @staticmethod
    def _submodule_named_params(named_modules) -> list:
        out = []
        for prefix, mod in named_modules:
            if mod is not None:
                out += [(f"{prefix}.{n}", p) for n, p in mod.named_parameters()]
        return out

    def _dispatch_compute_combine_shared(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        orig_shape: torch.Size,
        shared_fn: Callable[[], torch.Tensor] | None,
    ) -> torch.Tensor:
        """The routed output reshaped to ``orig_shape`` plus ``shared_fn()``, which reads only the layer
        input and so runs beside the dispatch on a side stream under ``HALO_EP_SHARED_OVERLAP``."""
        if shared_fn is None:
            return self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)

        if _SHARED_OVERLAP_ENABLED and flat.is_cuda:
            idx = flat.device.index if flat.device.index is not None else torch.cuda.current_device()
            if idx not in _shared_overlap_streams:
                _shared_overlap_streams[idx] = torch.cuda.Stream(device=idx)
            side = _shared_overlap_streams[idx]
            current = torch.cuda.current_stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                shared = shared_fn()
            routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
            current.wait_stream(side)
            shared.record_stream(current)  # keep the side-stream tensor alive for the add
            return routed + shared

        routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
        return routed + shared_fn()

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """Dispatch -> expert compute -> combine, with the expert-TP sum in token space outside that span:
        inside it, the strided ETP all-reduce couples DeepEP dispatch groups and times out their barrier."""
        # Before the dispatch, not inside the span: a first-call trace between dispatch and combine
        # stalls every peer in DeepEP's barrier.
        self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])

        self._record_expert_load(experts)

        if self._capture_routing:
            # Capture the global expert ids before dispatch localizes them; int16 (num_experts < 32768).
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))

        if self.expert_tp_size > 1:
            # Both operands need the ETP backward sum; without either, the router and everything
            # upstream of it trains on a 1/expert_tp_size gradient.
            flat = SumGradAcrossGroup.apply(flat, self.expert_tp_group)
            weights = SumGradAcrossGroup.apply(weights, self.expert_tp_group)

        flat = self._rank_uniform_dispatch_input(flat, weights)

        num_chunks = self._resolve_pipeline_chunks(flat.shape[0])
        if num_chunks > 1:
            combined = self._dispatch_compute_combine_pipelined(flat, experts, weights, input_dtype, num_chunks)
        else:
            with self._perf("ep.dispatch"):
                recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = self.dispatcher.dispatch(
                    flat, experts, weights, owner=self
                )

            with self._perf("ep.expert_compute"):
                output = self._compute_experts(
                    recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
                )

            with self._perf("ep.combine"):
                combined = self.dispatcher.combine(output, recv_topk_weights, handle, owner=self)

        if self.expert_tp_size > 1:
            # The partners' partial outputs summed in token space: exact because the combine is linear, and the
            # identity backward is right because SumGradAcrossGroup reduces the input grad before the dispatch.
            combined = SumAcrossGroup.apply(combined.clone(), self.expert_tp_group)

        return combined

    def _resolve_pipeline_chunks(self, num_tokens: int) -> int:
        """Choose a rank-uniform token slice count C for modulo-pipelined dispatch/compute/combine overlap.
        Explicit HALO_EP_PIPELINE_CHUNKS >= 2 fixes C; auto mode slices whenever tokens/rank exceeds the safe
        per-chunk ceiling (default 16,384, or the cross-node GIN limit), shrinking ElasticBuffer by Cx and
        preventing the 64k ElasticBuffer deadlock."""
        configured = self._ep_pipeline_chunks if self._ep_pipeline_chunks is not None else EP_PIPELINE_CHUNKS
        if configured == 1:
            return 1
        is_noop = getattr(self.dispatcher, "_noop", True)
        if configured >= 2:
            if is_noop:
                return min(configured, max(1, num_tokens))
            return configured
        if not EP_PIPELINE_AUTO or is_noop:
            return 1
        max_chunk = EP_PIPELINE_MAX_TOKENS_PER_CHUNK
        if getattr(self.dispatcher, "spans_domains", False) and GIN_MAX_TOKENS_PER_RANK:
            max_chunk = min(max_chunk, GIN_MAX_TOKENS_PER_RANK)
        max_tokens = self._rank_uniform_max_tokens(num_tokens)
        if max_tokens <= max_chunk:
            return 1
        return max(2, math.ceil(max_tokens / max_chunk))

    def _rank_uniform_max_tokens(self, num_tokens: int) -> int:
        """World-max token count across the dispatch group, cached once per forward generation."""
        group = getattr(self.dispatcher, "dispatch_group", None)
        if group is None or not (dist.is_available() and dist.is_initialized()):
            return num_tokens
        key = (id(group), capacity_scope.generation)
        cached = _pipeline_max_tokens_cache.get(key)
        if cached is not None:
            return cached
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cap = torch.tensor([num_tokens], device=device, dtype=torch.int64)
        dist.all_reduce(cap, op=dist.ReduceOp.MAX, group=group)
        max_tokens = int(cap.item())
        if len(_pipeline_max_tokens_cache) > 64:
            _pipeline_max_tokens_cache.clear()
        _pipeline_max_tokens_cache[key] = max_tokens
        return max_tokens

    def _dispatch_compute_combine_pipelined(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        num_chunks: int,
    ) -> torch.Tensor:
        """3-stage modulo software pipeline (Rau 1981 / Lam 1988 / COMET 2025) over C token slices.
        Uses _PipelinedEPFunction on CUDA grad-enabled passes (uncheckpointed or reentrant recompute) so BOTH
        forward and backward overlap comm_stream with compute_stream in strict mirror collective order."""
        scope = active_recompute_scope()
        use_explicit_bwd_pipe = (
            flat.is_cuda
            and not self.dispatcher._noop
            and torch.is_grad_enabled()
            and (scope is None or (scope.is_recompute and not scope.first_pass_grad_enabled))
            and (flat.requires_grad or weights.requires_grad)
        )
        if use_explicit_bwd_pipe:
            trainable_params = tuple(p for p in self.parameters() if p.requires_grad)
            return _PipelinedEPFunction.apply(self, flat, experts, weights, input_dtype, num_chunks, *trainable_params)

        flat_chunks = flat.tensor_split(num_chunks, dim=0)
        expert_chunks = experts.tensor_split(num_chunks, dim=0)
        weight_chunks = weights.tensor_split(num_chunks, dim=0)

        need_order = (
            not self.dispatcher._noop and torch.is_grad_enabled() and (flat.requires_grad or weights.requires_grad)
        )
        anchor = flat if flat.requires_grad else weights
        order_token = _StartOrderToken.apply(anchor) if need_order else None

        if not flat.is_cuda:
            combined_chunks: list[torch.Tensor] = []
            for c in range(num_chunks):
                with self._perf("ep.dispatch"):
                    disp = self.dispatcher.dispatch(
                        flat_chunks[c], expert_chunks[c], weight_chunks[c], owner=self, order_token=order_token
                    )
                if order_token is not None:
                    recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, order_token = disp
                else:
                    recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = disp
                with self._perf("ep.expert_compute"):
                    out_c = self._compute_experts(
                        recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
                    )
                with self._perf("ep.combine"):
                    comb = self.dispatcher.combine(
                        out_c, recv_topk_weights, handle, owner=self, order_token=order_token
                    )
                if order_token is not None:
                    comb_c, order_token = comb
                else:
                    comb_c = comb
                combined_chunks.append(comb_c)
            out = torch.cat(combined_chunks, dim=0)
            return _AttachOrderToken.apply(out, order_token) if order_token is not None else out

        compute_stream = torch.cuda.current_stream(flat.device)
        comm_stream = _get_ep_comm_stream(flat.device)
        comm_stream.wait_stream(compute_stream)
        for c in range(num_chunks):
            flat_chunks[c].record_stream(comm_stream)
            expert_chunks[c].record_stream(comm_stream)
            weight_chunks[c].record_stream(comm_stream)

        dispatched: list[tuple | None] = [None] * num_chunks
        dispatch_ready: list[torch.cuda.Event | None] = [None] * num_chunks
        combined_chunks = []

        def _launch_dispatch(idx: int, tok: torch.Tensor | None) -> torch.Tensor | None:
            with torch.cuda.stream(comm_stream), self._perf("ep.dispatch"):
                res = self.dispatcher.dispatch(
                    flat_chunks[idx], expert_chunks[idx], weight_chunks[idx], owner=self, order_token=tok
                )
                if tok is not None:
                    recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, next_tok = res
                else:
                    recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = res
                    next_tok = None
                evt = torch.cuda.Event()
                evt.record(comm_stream)
            dispatched[idx] = (recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)
            dispatch_ready[idx] = evt
            return next_tok

        # Prologue: dispatch slice 0 on comm_stream.
        order_token = _launch_dispatch(0, order_token)

        # Steady state: prefetch dispatch(c+1) on comm_stream before running _compute_experts(c) on compute_stream,
        # then queue combine(c) on comm_stream so combine(c) + dispatch(c+2) overlap with _compute_experts(c+1).
        for c in range(num_chunks):
            if c + 1 < num_chunks:
                order_token = _launch_dispatch(c + 1, order_token)

            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatched[c]
            dispatched[c] = None
            compute_stream.wait_event(dispatch_ready[c])
            recv_x.record_stream(compute_stream)
            if recv_topk_idx is not None:
                recv_topk_idx.record_stream(compute_stream)
            if recv_topk_weights is not None:
                recv_topk_weights.record_stream(compute_stream)

            with self._perf("ep.expert_compute"):
                out_c = self._compute_experts(
                    recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
                )
            compute_done = torch.cuda.Event()
            compute_done.record(compute_stream)

            with torch.cuda.stream(comm_stream), self._perf("ep.combine"):
                comm_stream.wait_event(compute_done)
                out_c.record_stream(comm_stream)
                comb = self.dispatcher.combine(out_c, recv_topk_weights, handle, owner=self, order_token=order_token)
                if order_token is not None:
                    comb_c, order_token = comb
                else:
                    comb_c = comb
            combined_chunks.append(comb_c)

        # Epilogue: join comm_stream before concatenating all combined slices on compute_stream.
        compute_stream.wait_stream(comm_stream)
        for comb_c in combined_chunks:
            comb_c.record_stream(compute_stream)
        out = torch.cat(combined_chunks, dim=0)
        return _AttachOrderToken.apply(out, order_token) if order_token is not None else out

    def _rank_uniform_dispatch_input(self, flat: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """``flat`` as a grad-requiring leaf when the experts train but no dispatch operand needs grad, so every rank
        builds the same dispatch/combine backward nodes."""
        # Without the leaf a rank whose experts got no token joins the graph only through a constant,
        # skips DeepEP collectives its peers enter, and hangs or mispairs them; its grad is discarded.
        if flat.requires_grad or weights.requires_grad:
            return flat
        if not (self.training and torch.is_grad_enabled()) or self.ep_size <= 1:
            return flat
        if not any(param.requires_grad for _, param in self.expert_named_params()):
            return flat
        return flat.detach().requires_grad_()


def named_ep_layers(model: nn.Module) -> list[tuple[str, EPMoELayerBase]]:
    """This model's EP layers as ``(module path, layer)``. By ``isinstance``, since a PEFT ``modules_to_save`` wrapper
    forwards ``__getattr__`` to the layer it holds and a probe would match it too."""
    return [(name, module) for name, module in model.named_modules() if isinstance(module, EPMoELayerBase)]
