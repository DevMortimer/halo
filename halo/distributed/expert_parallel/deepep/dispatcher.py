"""The DeepEP token dispatcher, its dispatch/combine autograd functions and their checkpoint-recompute replay."""

from __future__ import annotations

import contextlib
import logging
import sys
import weakref

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import (
    DeepEPBackend,
    build_ep_backend,
    deep_ep,
    deep_ep_available,
    free_all_ep_buffers,
)
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.deepep.settings import (
    EP_REPLAY_EVICT_COMBINED,
    EP_REPLAY_OFFLOAD_COMBINED,
)
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Dispatchers holding a claim, which teardown drops. Weak, so it follows each rank's garbage collector and never
# decides which buffers are freed or in what order.
_live_dispatchers: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
# Dedicated per-device copy stream for async pinned-host offload of post-norm combine outputs.
_replay_offload_streams: dict[int, torch.cuda.Stream] = {}


def _get_replay_offload_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _replay_offload_streams.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=idx)
        _replay_offload_streams[idx] = stream
    return stream


def _offload_tensor_async(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.cuda.Event]:
    """Copy a GPU tensor to pinned host memory asynchronously without a host sync."""
    detached = tensor.detach()
    current = torch.cuda.current_stream(detached.device)
    copy_stream = _get_replay_offload_stream(detached.device)
    copy_stream.wait_stream(current)
    host_buf = torch.empty(detached.shape, dtype=detached.dtype, pin_memory=True)
    with torch.cuda.stream(copy_stream):
        host_buf.copy_(detached, non_blocking=True)
        detached.record_stream(copy_stream)
        done = torch.cuda.Event()
        done.record(copy_stream)
    return host_buf, done


def _restore_tensor_async(host_buf: torch.Tensor, done: torch.cuda.Event, device: torch.device) -> torch.Tensor:
    """Restore an offloaded pinned host tensor onto the active CUDA stream without a host sync."""
    current = torch.cuda.current_stream(device)
    current.wait_event(done)
    return host_buf.to(device=device, non_blocking=True)


def _passthrough_order_token(order_token: torch.Tensor | None) -> torch.Tensor | None:
    if order_token is None:
        return None
    return order_token.new_empty(0)


def _deterministic_dispatch() -> bool:
    """HF's ``Trainer.__init__`` turns torch's deterministic mode on for ``full_determinism``."""
    return torch.are_deterministic_algorithms_enabled()


def _release_uninitialized_memory_fill() -> None:
    """Switch off ``fill_uninitialized_memory`` under deterministic mode, for the process: DeepEP asserts the two are
    not on together (the fill races its communication-stream allocations)."""
    if torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory:
        torch.utils.deterministic.fill_uninitialized_memory = False
        if is_global_main_process():
            logger.warning(
                "Deterministic algorithms are on with an EP model: setting "
                "torch.utils.deterministic.fill_uninitialized_memory=False for the rest of the process, "
                "which DeepEP's dispatch and combine require under deterministic mode."
            )


def _dispatch_backward(ctx, grad_recv_x: torch.Tensor, grad_recv_topk_weights) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of a dispatch: a combine over the layout cached on ``ctx.handle``."""
    grad_x, grad_topk_weights = ctx.dispatcher.backend.dispatch_backward(
        grad_recv_x.contiguous(), grad_recv_topk_weights, ctx.handle
    )
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x, grad_topk_weights


def _combine_backward(ctx, grad_combined_x: torch.Tensor) -> torch.Tensor:
    """The gradient of a combine: a dispatch over the layout cached on ``ctx.handle``."""
    grad_x = ctx.dispatcher.backend.combine_backward(grad_combined_x.contiguous(), ctx.handle)
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x


class DeepEPDispatchFunction(torch.autograd.Function):
    """DeepEP dispatch; its backward is a combine. The handle and receive counts pass through as non-tensor outputs."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        dispatcher,
        order_token: torch.Tensor | None = None,
    ):
        x = x.contiguous()
        topk_idx = topk_idx.contiguous()
        if deep_ep_available():
            topk_idx = topk_idx.to(deep_ep().topk_idx_t)
        # DeepEP asserts contiguous float32 top-k weights.
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.backend.dispatch_forward(
            x, topk_idx, topk_weights
        )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.has_order_token = order_token is not None
        out_token = _passthrough_order_token(order_token)
        if out_token is None:
            return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, out_token

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle, grad_recv_counts, *extra):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        grad_token = extra[0] if (ctx.has_order_token and extra) else None
        return grad_x, None, grad_topk_weights, None, grad_token


class DeepEPCombineFunction(torch.autograd.Function):
    """DeepEP combine; its backward is a dispatch reusing the layout ``handle`` carries."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: object,
        dispatcher,
        order_token: torch.Tensor | None = None,
    ):
        x = x.contiguous()
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        combined_x = dispatcher.backend.combine_forward(x, topk_weights, handle)
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.has_order_token = order_token is not None
        out_token = _passthrough_order_token(order_token)
        if out_token is None:
            return combined_x
        return combined_x, out_token

    @staticmethod
    def backward(ctx, grad_combined_x, *extra):
        grad_token = extra[0] if (ctx.has_order_token and extra) else None
        return _combine_backward(ctx, grad_combined_x), None, None, None, grad_token


class ReplayDispatchFunction(torch.autograd.Function):
    """A dispatch replayed from its cached results during the GC recompute; its backward is the combine."""

    @staticmethod
    def forward(
        ctx,
        x,
        topk_idx,
        topk_weights,
        dispatcher,
        cached_recv_x,
        cached_recv_topk_idx,
        cached_recv_topk_weights,
        cached_handle,
        order_token: torch.Tensor | None = None,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = cached_handle
        ctx.input_dtype = x.dtype
        ctx.has_order_token = order_token is not None
        out_token = _passthrough_order_token(order_token)
        if out_token is None:
            return cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle
        return cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle, out_token

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle, *extra):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        grad_token = extra[0] if (ctx.has_order_token and extra) else None
        return grad_x, None, grad_topk_weights, None, None, None, None, None, grad_token


class ReplayCombineFunction(torch.autograd.Function):
    """A combine replayed from its cached result or metadata during the GC recompute; its backward is the dispatch."""

    @staticmethod
    def forward(
        ctx,
        x,
        topk_weights,
        handle,
        dispatcher,
        cached_combined_x,
        order_token: torch.Tensor | None = None,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        ctx.has_order_token = order_token is not None
        out_token = _passthrough_order_token(order_token)
        if out_token is None:
            return cached_combined_x
        return cached_combined_x, out_token

    @staticmethod
    def backward(ctx, grad_combined_x, *extra):
        grad_token = extra[0] if (ctx.has_order_token and extra) else None
        return _combine_backward(ctx, grad_combined_x), None, None, None, None, grad_token


class DeepEPDispatcher:
    """One MoE layer's token dispatcher. At ``ep_size <= 1`` every expert is local (and DeepEP cannot run), so dispatch
    and combine are the identity and no backend is built."""

    def __init__(self, ep_config: EPConfig, num_experts: int, hidden_dim: int):
        self.ep_config = ep_config
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        # Under expert TP each ETP group dispatches within its own sub-EP group; without it this is the EP group.
        self.dispatch_group = ep_config.dispatch_ep_group
        self.ep_size = ep_config.ep_size
        self.spans_domains = ep_config.spans_domains
        self._noop = self.ep_size <= 1
        self._live = False
        self.backend: DeepEPBackend | None = None

        if self._noop:
            if is_global_main_process():
                logger.info(f"DeepEPDispatcher (noop): all experts local, ep_size={self.ep_size}")
            return
        if not deep_ep_available():
            raise ImportError(
                "DeepEP is required for Expert Parallelism but is not installed. "
                "See agent-docs/infrastructure/deepep.md for installation instructions."
            )
        self.backend = build_ep_backend(self, ep_config.ep_buffer_backend)

    def dispatch(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        owner: nn.Module,
        order_token: torch.Tensor | None = None,
    ):
        """Dispatch tokens to their experts' ranks ->
        ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)`` (plus ``out_token`` when
        ``order_token`` is provided); the identity in no-op mode. In a recompute scope the original pass caches its
        results under ``owner`` and the recompute replays them, since a second DeepEP dispatch invalidates the
        original backward's handle and corrupts every gradient."""
        if self._noop:
            if order_token is not None:
                return x, topk_idx, topk_weights, None, None, order_token
            return x, topk_idx, topk_weights, None, None
        scope = active_recompute_scope()
        if scope is None and owner.training and in_backward_pass():
            raise RuntimeError(
                f"{type(owner).__name__}: training forward inside backward with no EP checkpoint "
                f"scope - gradient checkpointing was re-enabled without install_recompute_scopes "
                f"(TRL's disable_gradient_checkpointing context manager re-installs a bare "
                f"checkpoint on exit). A second DeepEP dispatch here corrupts every gradient."
            )
        slot = scope.slot(owner, "dispatch") if scope is not None else None
        if scope is not None and scope.is_recompute:
            replayed = ReplayDispatchFunction.apply(
                x,
                topk_idx,
                topk_weights,
                self,
                slot["recv_x"],
                slot["recv_topk_idx"],
                slot["recv_topk_weights"],
                slot["handle"],
                order_token,
            )
            if order_token is not None:
                recv_x, recv_topk_idx, recv_topk_weights, handle, out_token = replayed
                return recv_x, recv_topk_idx, recv_topk_weights, handle, slot["recv_counts"], out_token
            return (*replayed, slot["recv_counts"])
        self._ensure_buffer(x.shape[0], topk_idx.shape[1])
        dispatched = DeepEPDispatchFunction.apply(x, topk_idx, topk_weights, self, order_token)
        if order_token is not None:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, out_token = dispatched
        else:
            recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatched
            out_token = None
        if slot is not None:
            # Detached aliases, not clones: DeepEP's copy epilogue lands every result in an allocator-owned
            # tensor (never a view of the shared arena) and nothing downstream writes into them in place.
            slot.update(
                recv_x=recv_x.detach(),
                recv_topk_idx=recv_topk_idx.detach() if recv_topk_idx is not None else None,
                recv_topk_weights=recv_topk_weights.detach() if recv_topk_weights is not None else None,
                handle=handle,
                recv_counts=recv_counts,
            )
        if order_token is not None:
            return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, out_token
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    def _ensure_buffer(self, num_tokens: int, num_topk: int) -> None:
        """COLLECTIVE over the EP group."""
        _release_uninitialized_memory_fill()
        self.backend.ensure(num_tokens, num_topk, deterministic=_deterministic_dispatch())
        if not self._live:
            _live_dispatchers[id(self)] = self
            self._live = True

    def combine(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        handle: object,
        *,
        owner: nn.Module,
        order_token: torch.Tensor | None = None,
        evict_combined: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Combine expert outputs back to their tokens' positions; the identity in no-op mode. Replayed under
        ``owner`` in a recompute like :meth:`dispatch`, since the combine writes the same shared buffer.

        When ``evict_combined`` is active (default via ``HALO_EP_REPLAY_EVICT_COMBINED=1``), linear-tail MoE layers
        store only ``(shape, dtype, device)`` metadata instead of holding ``[T, H]`` in GPU HBM across every
        checkpointed layer. Layers marked with ``_replay_combine_needs_values=True`` (e.g. a post-combine norm
        inside the checkpoint boundary) offload ``combined`` asynchronously to pinned CPU memory instead."""
        if self._noop:
            if order_token is not None:
                return x, order_token
            return x
        scope = active_recompute_scope()
        if scope is None:
            return DeepEPCombineFunction.apply(x, topk_weights, handle, self, order_token)
        slot = scope.slot(owner, "combine")
        if scope.is_recompute:
            if "combined" in slot:
                replayed_tensor = slot["combined"]
            elif "combined_host" in slot:
                host_buf, copy_done = slot["combined_host"]
                replayed_tensor = _restore_tensor_async(host_buf, copy_done, x.device)
            else:
                shape, dtype, device = slot["combined_meta"]
                replayed_tensor = torch.empty(shape, dtype=dtype, device=device)
            return ReplayCombineFunction.apply(x, topk_weights, handle, self, replayed_tensor, order_token)
        result = DeepEPCombineFunction.apply(x, topk_weights, handle, self, order_token)
        if order_token is not None:
            combined, out_token = result
        else:
            combined = result
            out_token = None
        should_evict = EP_REPLAY_EVICT_COMBINED if evict_combined is None else evict_combined
        needs_values = bool(getattr(owner, "_replay_combine_needs_values", False))
        if should_evict and not needs_values:
            # Downstream inside the checkpoint only performs linear/additive ops (residual add / view / cat) whose
            # backward never reads combined values, so storing 32 bytes of metadata reclaims full [T, H] HBM.
            slot["combined_meta"] = (combined.shape, combined.dtype, combined.device)
        elif should_evict and needs_values and EP_REPLAY_OFFLOAD_COMBINED and combined.is_cuda:
            slot["combined_host"] = _offload_tensor_async(combined)
        else:
            slot["combined"] = combined.detach()
        if order_token is not None:
            return combined, out_token
        return combined

    def destroy(self, *, free_buffer: bool = True) -> None:
        """Drop this layer's claim (idempotent). With ``free_buffer``, COLLECTIVE over the EP group: freed once no
        layer on any rank claims it, so call only from a rank-synchronized point."""
        if not self._live:
            return
        self._live = False  # first, against re-entry
        _live_dispatchers.pop(id(self), None)
        self.backend.destroy(free_buffer=free_buffer)

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # Interpreter teardown can clear this module's globals before the finalizer runs, so the
        # shutdown probe is bound as a default; past it the CUDA context may already be gone.
        if _is_finalizing():
            return
        # Drop the claim only: freeing is a collective, and the garbage collector fires at a moment no
        # other rank agrees on. destroy_all_dispatchers() frees what this leaves, at a barriered teardown.
        with contextlib.suppress(Exception):
            self.destroy(free_buffer=False)


def destroy_all_dispatchers() -> None:
    """COLLECTIVE over the world. Free every DeepEP buffer; call before ``dist.destroy_process_group()``, as Gin frees
    through the group communicator (after it, ``cudaErrorIllegalAddress``). The leading barrier aligns ranks after
    rank-asymmetric work under the process-group timeout, instead of the device-side
    ``HALO_DEEPEP_GPU_TIMEOUT_SECONDS`` spin of ``buffer.destroy()``; a MoE-less pipeline stage enters it too.
    Dispatchers only drop claims and arenas free in build order, since live dispatchers depend on each rank's GC and a
    free on the last claim would spin ranks in different barriers."""
    barrier()
    for dispatcher in list(_live_dispatchers.values()):
        dispatcher.destroy(free_buffer=False)
    free_all_ep_buffers()
    # The capacity entries hold their EP groups, which would pin every communicator past teardown.
    capacity_scope.clear()
