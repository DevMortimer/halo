"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward
replacement that keeps a transformers layer checkpointing."""

from __future__ import annotations

import functools
import inspect
import logging
import threading
import weakref
from collections import defaultdict
from collections.abc import Callable

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import async_offload_enabled, selective_checkpointing_mode
from halo.kernels.patch_registry import register_active_patch

logger = logging.getLogger(__name__)

_local = threading.local()

CHECKPOINT_MODE_NONE = "none"
CHECKPOINT_MODE_FULL = "full"
CHECKPOINT_MODE_SELECTIVE_COMPUTE = "selective_compute"
CHECKPOINT_MODE_SELECTIVE_COMPACT = "selective_compact"
VALID_CHECKPOINT_MODES = frozenset(
    {
        CHECKPOINT_MODE_NONE,
        CHECKPOINT_MODE_FULL,
        CHECKPOINT_MODE_SELECTIVE_COMPUTE,
        CHECKPOINT_MODE_SELECTIVE_COMPACT,
    }
)
# Expansion ratio cutoff separating compact projections (Q/K/V/O, router) from wide MLP gate/up expansions.
_COMPACT_GEMM_MAX_EXPANSION = 1.75
# Submodule names inside a decoder block that read the MoE combine output values directly (need exact values on replay).
_POST_MOE_VALUE_CONSUMER_ATTRS = (
    "post_feedforward_layernorm",
    "post_mlp_layernorm",
    "post_mlp_convolution",
    "post_moe_layernorm",
)


def _aten_ops(*names: str) -> frozenset:
    ops = []
    for name in names:
        overload_packet = getattr(torch.ops.aten, name, None)
        if overload_packet is not None and hasattr(overload_packet, "default"):
            ops.append(overload_packet.default)
    return frozenset(ops)


_SAC_ATTENTION_AND_STATEFUL_OPS = _aten_ops(
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_attention_math",
    "_flash_attention_forward",
    "_efficient_attention_forward",
    "_grouped_mm",
    "topk",
)
_SAC_GEMM_OPS = _aten_ops("mm", "addmm", "bmm", "baddbmm", "_scaled_mm")
_SAC_CUSTOM_SAVE_SUBSTRINGS = (
    "flash_attn",
    "mamba",
    "ssd",
    "selective_scan",
    "grouped_mm",
    "fused_moe",
    "causal_conv1d",
    "shared_prefix_",
)


def _is_compact_gemm(op, args: tuple) -> bool:
    """True when a GEMM output width is at most 1.75x its input width (Q/K/V/O, router, down_proj),
    excluding wide MLP gate/up expansions."""
    if op == getattr(getattr(torch.ops.aten, "addmm", None), "default", None) or op == getattr(
        getattr(torch.ops.aten, "baddbmm", None), "default", None
    ):
        if len(args) < 3 or not (isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor)):
            return True
        mat1, mat2 = args[1], args[2]
    else:
        if len(args) < 2 or not (isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor)):
            return True
        mat1, mat2 = args[0], args[1]
    if mat1.ndim < 2 or mat2.ndim < 2:
        return True
    in_dim = mat1.shape[-1]
    out_dim = mat2.shape[-1]
    return out_dim <= int(in_dim * _COMPACT_GEMM_MAX_EXPANSION)


def build_selective_checkpoint_policy(mode: str = CHECKPOINT_MODE_SELECTIVE_COMPUTE) -> Callable:
    """Operator-level selective activation checkpointing policy (Korthikanti 2023 / TapeSAC 2026).

    - ``selective_compute``: saves high-FLOP GEMMs, attention/SDPA/FA, Mamba-2 SSD, grouped_mm, and router topk;
      recomputes memory-heavy pointwise ops (RMSNorm, RoPE, SwiGLU/ReLU2/GeGLU, softmax, permute, residual adds).
    - ``selective_compact``: saves attention/SDPA/FA, Mamba-2 SSD, grouped_mm, router topk, and compact projections
      (Q/K/V/O, down); recomputes wide MLP gate/up expansion GEMMs and all pointwise ops for higher VRAM savings."""
    if mode not in (CHECKPOINT_MODE_SELECTIVE_COMPUTE, CHECKPOINT_MODE_SELECTIVE_COMPACT):
        raise ValueError(f"Unsupported selective checkpoint mode {mode!r}")
    save_all_gemms = mode == CHECKPOINT_MODE_SELECTIVE_COMPUTE

    def _policy(ctx, op, *args, **kwargs):
        if op in _SAC_ATTENTION_AND_STATEFUL_OPS:
            return CheckpointPolicy.MUST_SAVE
        if op in _SAC_GEMM_OPS:
            if save_all_gemms or _is_compact_gemm(op, args):
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.PREFER_RECOMPUTE
        op_name = str(op)
        if "fused_lora_fwd" in op_name:
            if save_all_gemms:
                return CheckpointPolicy.MUST_SAVE
            if len(args) >= 2 and isinstance(args[1], torch.Tensor) and args[1].ndim >= 2:
                out_dim, in_dim = args[1].shape[0], args[1].shape[1]
                if out_dim <= int(in_dim * _COMPACT_GEMM_MAX_EXPANSION):
                    return CheckpointPolicy.MUST_SAVE
                return CheckpointPolicy.PREFER_RECOMPUTE
            return CheckpointPolicy.MUST_SAVE
        if any(token in op_name for token in _SAC_CUSTOM_SAVE_SUBSTRINGS):
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return _policy


@functools.lru_cache(maxsize=4)
def create_halo_selective_context_fn(mode: str = CHECKPOINT_MODE_SELECTIVE_COMPUTE) -> Callable:
    """Return a cached ``context_fn`` for ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)``."""
    policy = build_selective_checkpoint_policy(mode)
    return functools.partial(create_selective_checkpoint_contexts, policy)


def configured_selective_checkpoint_mode() -> str | None:
    """Read optional global selective checkpointing mode from ``HALO_SELECTIVE_CHECKPOINTING``."""
    raw = selective_checkpointing_mode()
    if not raw or raw in ("0", "off", "false", "full", "none"):
        return None
    if raw in ("1", "true", "on", "compute", CHECKPOINT_MODE_SELECTIVE_COMPUTE):
        return CHECKPOINT_MODE_SELECTIVE_COMPUTE
    if raw in ("compact", "memory", CHECKPOINT_MODE_SELECTIVE_COMPACT):
        return CHECKPOINT_MODE_SELECTIVE_COMPACT
    logger.warning(f"Ignoring unknown HALO_SELECTIVE_CHECKPOINTING={raw!r}; falling back to full checkpointing.")
    return None


def set_layer_checkpoint_mode(layer: nn.Module, mode: str) -> None:
    """Set a decoder layer's checkpointing mode to one of none, selective_compute, selective_compact, or full."""
    if mode not in VALID_CHECKPOINT_MODES:
        raise ValueError(f"Unknown checkpoint mode {mode!r}; expected one of {sorted(VALID_CHECKPOINT_MODES)}.")
    if mode == CHECKPOINT_MODE_NONE:
        layer.gradient_checkpointing = False
        layer._halo_checkpoint_mode = CHECKPOINT_MODE_NONE
    else:
        layer.gradient_checkpointing = True
        layer._halo_checkpoint_mode = mode


def _mark_ep_replay_value_consumers(model: nn.Module) -> None:
    """Mark any EP MoE submodule whose enclosing decoder block carries a post-MoE norm or conv so replay cache
    eviction offloads combined outputs to pinned host memory instead of discarding their values."""
    for module in model.modules():
        if not any(getattr(module, attr, None) is not None for attr in _POST_MOE_VALUE_CONSUMER_ATTRS):
            continue
        for child in module.modules():
            if hasattr(child, "_replay_combine_needs_values"):
                child._replay_combine_needs_values = True


def _stack() -> list[RecomputeScope]:
    """Per thread, as the recompute pass runs on an autograd engine thread."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


class RecomputeScope:
    """``slot(owner, name)`` hands out that owner's cache dict in call order within the pass: the first pass creates
    slots, the recompute re-reads them positionally. Keyed by checkpoint frame, as a 1F1B pipeline schedule keeps
    several microbatches in flight and the non-reentrant checkpoint runs both passes with grad enabled."""

    __slots__ = ("_slots", "_cursors", "_pass", "grad_enabled", "first_pass_grad_enabled")

    def __init__(self):
        self._slots: dict[tuple[int, str], list[dict]] = {}
        self._cursors: dict[tuple[int, str], int] = {}
        self._pass = 0
        # Read before the checkpoint's internal no_grad, so this tells a training microbatch from a no_grad reference
        # or eval forward through the same checkpointed block.
        self.grad_enabled = torch.is_grad_enabled()
        self.first_pass_grad_enabled = False

    @property
    def is_recompute(self) -> bool:
        return self._pass > 1

    def slot(self, owner: object, name: str) -> dict:
        key = (id(owner), name)
        index = self._cursors.get(key, 0)
        self._cursors[key] = index + 1
        slots = self._slots.setdefault(key, [])
        if index == len(slots):
            if self.is_recompute:
                raise RuntimeError(
                    f"{type(owner).__name__}: checkpoint recompute reached call {index + 1} of "
                    f"'{name}' but the original forward made only {len(slots)} - the recompute took "
                    f"a different path than the forward it must reproduce."
                )
            slots.append({})
        return slots[index]

    def __enter__(self) -> RecomputeScope:
        self._pass += 1
        if self._pass == 1:
            self.first_pass_grad_enabled = torch.is_grad_enabled()
        self._cursors.clear()
        _stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _stack().pop()
        # The last pass that reads the slots; the reentrant checkpoint keeps this scope until the loss is dropped, and
        # with it every layer's replay cache, DeepEP receive buffers included.
        if self.is_recompute:
            self._slots.clear()
        return False


def current_graph_task() -> int:
    """``-1`` outside backward."""
    return torch._C._current_graph_task_id()


def in_backward_pass() -> bool:
    """A training forward reaching a layer here is a checkpoint recompute (the signal torch's FSDP2 uses)."""
    return current_graph_task() != -1


def active_recompute_scope() -> RecomputeScope | None:
    stack = _stack()
    return stack[-1] if stack else None


def counts_toward_expert_load() -> bool:
    """Inside a scope, the original pass of a grad-driven invocation; outside one, a grad-enabled pass, as a frozen
    reference forward would skew the balance. The scope's outer grad mode is read, as the reentrant checkpoint runs its
    original forward under ``no_grad``."""
    scope = active_recompute_scope()
    if scope is not None:
        return scope.grad_enabled and not scope.is_recompute
    return torch.is_grad_enabled()


class _OffloadHandle:
    """Saved-tensor handle owning a pinned host buffer until autograd releases the saved tensor."""

    __slots__ = ("buf", "device", "d2h_event", "state", "prefetched", "__weakref__")

    def __init__(
        self,
        buf: torch.Tensor,
        device: torch.device,
        d2h_event: torch.cuda.Event | None,
        state: dict[str, object],
    ):
        self.buf = buf
        self.device = device
        self.d2h_event = d2h_event
        self.state = state
        self.prefetched: tuple[torch.Tensor, torch.cuda.Event] | None = None


class AsyncPinnedBoundaryOffloader:
    """Double-buffered async CUDA D2H/H2D pinned-host offloader for activation checkpoint boundaries.

    Replaces synchronous ``save_on_cpu`` when ``offload=True`` or ``HALO_ASYNC_OFFLOAD=1``. Uses a
    per-(shape, dtype) pinned buffer pool synchronized via per-buffer H2D completion events and
    ``weakref.finalize`` recycling, so multi-tensor boundaries, repeated unpacks, and aborted steps
    cannot race or corrupt host buffers.
    """

    def __init__(self, device: torch.device | None = None, min_bytes: int = 1 << 20):
        self._device: torch.device | None = device
        self.min_bytes = min_bytes
        self.offload_stream: torch.cuda.Stream | None = None
        self.prefetch_stream: torch.cuda.Stream | None = None
        self._free: dict[tuple[torch.Size, torch.dtype], list[tuple[torch.Tensor, torch.cuda.Event | None]]] = (
            defaultdict(list)
        )
        self._live: list[weakref.ref[_OffloadHandle]] = []
        self._lock = threading.Lock()
        if device is not None and device.type == "cuda":
            self._ensure_streams(device)

    def _ensure_streams(self, device: torch.device) -> None:
        if self.offload_stream is None:
            self._device = device
            self.offload_stream = torch.cuda.Stream(device=device)
            self.prefetch_stream = torch.cuda.Stream(device=device)

    def _acquire_buf(
        self, shape: torch.Size, dtype: torch.dtype, *, pin: bool
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        key = (shape, dtype)
        with self._lock:
            bucket = self._free.get(key)
            if bucket:
                return bucket.pop()
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin), None

    def _recycle_buf(self, key: tuple[torch.Size, torch.dtype], buf: torch.Tensor, state: dict[str, object]) -> None:
        with self._lock:
            self._free[key].append((buf, state.get("h2d_event")))

    def pack(self, tensor: torch.Tensor):
        if tensor.numel() * tensor.element_size() < self.min_bytes:
            return (False, tensor)
        if not tensor.is_cuda:
            return (False, tensor)
        self._ensure_streams(tensor.device)
        key = (tensor.shape, tensor.dtype)
        buf, prev_h2d = self._acquire_buf(tensor.shape, tensor.dtype, pin=True)
        cur = torch.cuda.current_stream(tensor.device)
        ready = torch.cuda.Event()
        ready.record(cur)
        with torch.cuda.stream(self.offload_stream):
            self.offload_stream.wait_event(ready)
            if prev_h2d is not None:
                self.offload_stream.wait_event(prev_h2d)
            buf.copy_(tensor.detach(), non_blocking=True)
            tensor.record_stream(self.offload_stream)
            d2h_done = torch.cuda.Event()
            d2h_done.record(self.offload_stream)
        state: dict[str, object] = {"h2d_event": None}
        handle = _OffloadHandle(buf, tensor.device, d2h_done, state)
        weakref.finalize(handle, self._recycle_buf, key, buf, state)
        with self._lock:
            self._live = [ref for ref in self._live if ref() is not None]
            self._live.append(weakref.ref(handle))
        return (True, handle)

    def _prefetch_prev(self, handle: _OffloadHandle) -> None:
        prev: _OffloadHandle | None = None
        with self._lock:
            alive = [h for ref in self._live if (h := ref()) is not None]
            self._live = [weakref.ref(h) for h in alive]
            for i, h in enumerate(alive):
                if h is handle and i > 0:
                    prev = alive[i - 1]
                    break
        if prev is None or prev.prefetched is not None or self.prefetch_stream is None:
            return
        with torch.cuda.stream(self.prefetch_stream):
            if prev.d2h_event is not None:
                self.prefetch_stream.wait_event(prev.d2h_event)
            gpu = prev.buf.to(prev.device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.prefetch_stream)
        prev.prefetched = (gpu, ev)
        prev.state["h2d_event"] = ev

    def unpack(self, packed) -> torch.Tensor:
        offloaded, payload = packed
        if not offloaded:
            return payload
        handle: _OffloadHandle = payload
        self._prefetch_prev(handle)
        cur = torch.cuda.current_stream(handle.device)
        if handle.prefetched is not None:
            gpu, ev = handle.prefetched
            handle.prefetched = None
            cur.wait_event(ev)
            gpu.record_stream(cur)
        else:
            if handle.d2h_event is not None:
                cur.wait_event(handle.d2h_event)
            gpu = handle.buf.to(handle.device, non_blocking=True)
            h2d_ev = torch.cuda.Event()
            h2d_ev.record(cur)
            handle.state["h2d_event"] = h2d_ev
        return gpu

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)


def _async_offload_enabled(offload: bool) -> bool:
    return (offload or async_offload_enabled()) and torch.cuda.is_available()


def scoped_checkpoint_func(
    inner: Callable,
    *,
    selective_mode: str | None = None,
    owner_module: nn.Module | None = None,
    offloader: AsyncPinnedBoundaryOffloader | None = None,
) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all.
    Composes Patch 04 async pinned boundary offloading with Patch 13 selective activation checkpointing (SAC) and
    DeepEP RecomputeScope replay."""
    if getattr(inner, "_ep_scoped", False):
        if owner_module is not None:
            inner._halo_owner_module = owner_module
        if selective_mode is not None:
            inner._halo_selective_mode = selective_mode
        if offloader is not None:
            inner._halo_offloader = offloader
        return inner

    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        scope = RecomputeScope()

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        owner = getattr(scoped, "_halo_owner_module", None)
        mode = getattr(owner, "_halo_checkpoint_mode", None) if owner is not None else None
        if mode is None:
            mode = getattr(scoped, "_halo_selective_mode", None) or configured_selective_checkpoint_mode()
        active_offloader = getattr(scoped, "_halo_offloader", None)

        def _dispatch():
            if mode in (CHECKPOINT_MODE_SELECTIVE_COMPUTE, CHECKPOINT_MODE_SELECTIVE_COMPACT):
                sac_kwargs = dict(kwargs)
                sac_kwargs.pop("use_reentrant", None)
                sac_kwargs.setdefault("context_fn", create_halo_selective_context_fn(mode))
                return torch_checkpoint(in_scope, *args, use_reentrant=False, **sac_kwargs)
            return inner(in_scope, *args, **kwargs)

        if active_offloader is not None and torch.is_grad_enabled():
            with active_offloader.hooks():
                return _dispatch()
        return _dispatch()

    scoped._ep_scoped = True
    scoped._halo_owner_module = owner_module
    scoped._halo_selective_mode = selective_mode
    scoped._halo_offloader = offloader
    return scoped


def install_recompute_scopes(model, *, offload: bool = False) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``. Returns the checkpoint functions now scoped,
    already-scoped ones included, so a caller re-enabling GC can tell scopes in place from no checkpoint function."""
    _mark_ep_replay_value_consumers(model)
    offloader = None
    if _async_offload_enabled(offload):
        param = next(model.parameters(), None)
        device = param.device if (param is not None and param.is_cuda) else None
        offloader = AsyncPinnedBoundaryOffloader(device)
    installed = 0
    for module in model.modules():
        inner = getattr(module, "_gradient_checkpointing_func", None)
        if inner is None:
            continue
        module._gradient_checkpointing_func = scoped_checkpoint_func(inner, owner_module=module, offloader=offloader)
        installed += 1
    if installed > 0:
        register_active_patch(
            "revolve_sac_checkpointing",
            f"{type(model).__name__}._gradient_checkpointing_func",
            detail=f"scoped={installed},async_offload={offloader is not None}",
            allow_chain=True,
        )
    return installed


def _split_enable_kwargs(
    gradient_checkpointing_kwargs: dict | None, every_n_layers: int = 1, offload: bool = False
) -> tuple[dict | None, int, bool]:
    """Left in the checkpoint kwargs they would reach ``torch.utils.checkpoint`` and fail the first recompute (TRL's
    re-enable passes the args dict unchanged)."""
    kwargs = dict(gradient_checkpointing_kwargs or {})
    every_n_layers = kwargs.pop("every_n_layers", every_n_layers)
    offload = kwargs.pop("offload", offload)
    return kwargs or None, every_n_layers, offload


def _scoped_enable(model: nn.Module, enable: Callable, kwargs_name: str) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        use_async = _async_offload_enabled(offload)
        result = enable(
            **{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=False if use_async else offload, **named
        )
        install_recompute_scopes(model, offload=offload)
        return result

    enable_with_scopes._ep_scoped = True
    return enable_with_scopes


def _rescope_on_reenable(model: nn.Module) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is not None and not getattr(enable, "_ep_scoped", False):
            setattr(model, method, _scoped_enable(model, enable, kwargs_name))


def enable_scoped_gradient_checkpointing(model: nn.Module, *, gradient_checkpointing_kwargs: dict) -> None:
    """An EP layer replays its DeepEP dispatch/combine from the scope, as a fresh all-to-all in the recompute would
    invalidate the handle the first pass's backward still holds."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__} has no "
            f"gradient_checkpointing_enable(): the EP path has already disabled HF Trainer's own GC "
            f"setup, so returning here would train with NO gradient checkpointing at the memory "
            f"profile of a run that asked for it. Disable gradient_checkpointing for this model."
        )

    kwargs, every_n_layers, offload = _split_enable_kwargs(gradient_checkpointing_kwargs)
    use_async = _async_offload_enabled(offload)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=kwargs, every_n_layers=every_n_layers, offload=False if use_async else offload
    )
    scoped = install_recompute_scopes(model, offload=offload)
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(model)
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules (kwargs={kwargs}, every_n_layers={every_n_layers})"
    )


def patch_layer_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner.forward`` with ``forward``. transformers checkpoints a ``GradientCheckpointingLayer`` inside the
    wrapper its ``__init_subclass__`` puts around the class's ``forward``, and only while that wrapper is the class's
    outermost ``forward``. A bare replacement on such a layer therefore runs it unchecked with no error, so the
    replacement is wrapped the same way, and the wrapper it replaces passes through as an inner one."""
    owner.forward = forward
    if issubclass(owner, GradientCheckpointingLayer):
        GradientCheckpointingLayer.__init_subclass__.__func__(owner)


def _declares_non_reentrant(checkpoint_func: Callable) -> bool:
    """Read through :func:`scoped_checkpoint_func` to the ``partial`` transformers installs. A function that declares
    nothing counts as reentrant, as the input it then gets changes no gradient under a non-reentrant one."""
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


def _with_gradient_carrying_input(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A reentrant checkpoint's outputs carry a gradient only if a positional input does. transformers' input-grad hook
    gives that to the text embedding and to a tower declaring ``get_input_embeddings``; any other layer behind frozen
    modules, a tower block behind its patch embedding above all, would keep its trainable parameters at no gradient, and
    a frozen one would drop a gradient arriving in another argument. A hidden state passed by keyword moves to the
    positional slot it names, and a detached alias leaves the caller's tensor out of the graph. A layer with nothing
    trainable and no gradient arriving takes no new input."""
    if any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return args, kwargs
    if _declares_non_reentrant(layer._gradient_checkpointing_func):
        return args, kwargs
    if not args:
        first_parameter = next(iter(inspect.signature(layer.forward).parameters), None)
        if isinstance(kwargs.get(first_parameter), torch.Tensor):
            args = (kwargs[first_parameter],)
            kwargs = {name: value for name, value in kwargs.items() if name != first_parameter}
            if args[0].requires_grad:
                return args, kwargs
    arriving = any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in tree_leaves((args, kwargs)))
    if not arriving and not any(param.requires_grad for param in layer.parameters()):
        return args, kwargs
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :]), kwargs
    raise ValueError(
        f"{type(layer).__name__} trains or takes a gradient under reentrant gradient checkpointing, and takes no "
        f"floating tensor as its first argument or positionally, so its checkpoint's outputs could carry no gradient. "
        f"Pass its hidden state positionally, or train it without gradient checkpointing."
    )


_stock_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_stock_layer_call)
def _call_with_gradient_carrying_input(self, *args, **kwargs):
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        args, kwargs = _with_gradient_carrying_input(self, args, kwargs)
    return _stock_layer_call(self, *args, **kwargs)


# At import, as every trainer imports this module and every transformers layer that checkpoints itself runs this call.
GradientCheckpointingLayer.__call__ = _call_with_gradient_carrying_input
