"""SAC-safe fused single- and multi-projection cuBLAS addmm PEFT LoRA forward and backward."""

from __future__ import annotations

import functools
import importlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import fused_lora_enabled, fused_multi_lora_enabled, inkling2_wave11_enabled

_len_dispatch_stack = getattr(torch.utils._python_dispatch, "_len_torch_dispatch_stack", None)
_STRUCT_CACHE_ATTR = "_halo_lora_struct_cache"

_PATCHED_ATTR = "_halo_fused_peft_lora"
_GROUP_ATTR = "_halo_multi_lora_group"
_PENDING_GROUP_ATTR = "_halo_multi_lora_pending_group"
_PROBE_ATTR = "_halo_multi_lora_probe"
_thread_state = threading.local()


def _pending_map() -> dict[int, list[Any]]:
    table = getattr(_thread_state, "pending", None)
    if table is None:
        table = _thread_state.pending = {}
    return table


def _in_backward_recompute() -> bool:
    return torch._C._current_graph_task_id() != -1


def _is_plain_linear_head(module: nn.Module) -> bool:
    """True for plain nn.Linear or FSDP2 dynamic Linear subclass with local dense weight."""
    if not isinstance(module, nn.Linear):
        return False
    cls = type(module)
    if cls is not nn.Linear:
        if cls.forward is not nn.Linear.forward:
            return False
        if not any(base.__name__ == "FSDPModule" for base in cls.__mro__):
            return False
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or getattr(weight, "_local_tensor", None) is not None:
        return False
    bias = getattr(module, "bias", None)
    return not (bias is not None and getattr(bias, "_local_tensor", None) is not None)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _exec_lora_fwd(x2d, base_weight, base_bias, lora_a, lora_b, scaling: float):
    out = F.linear(x2d, base_weight, base_bias)
    mid = F.linear(x2d, lora_a)
    out.addmm_(mid, lora_b.t(), beta=1.0, alpha=scaling)
    return out, mid


def _exec_multi_lora_fwd(x2d, base_weights, active_biases, bias_indices, lora_as, lora_bs, scalings):
    a_cat = torch.cat(list(lora_as), dim=0)
    mid_all = torch.mm(x2d, a_cat.t())
    outs: list[torch.Tensor] = []
    off = 0
    for i in range(len(base_weights)):
        ri = lora_as[i].shape[0]
        b_idx = bias_indices[i]
        out_i = F.linear(x2d, base_weights[i], active_biases[b_idx] if b_idx >= 0 else None)
        out_i.addmm_(mid_all[:, off : off + ri], lora_bs[i].t(), beta=1.0, alpha=scalings[i])
        outs.append(out_i)
        off += ri
    return outs, a_cat, mid_all


def _register_fused_lora_ops():
    if not (hasattr(torch.ops, "halo") and hasattr(torch.ops.halo, "fused_lora_fwd")):
        @torch.library.custom_op("halo::fused_lora_fwd", mutates_args=())
        def _fused_lora_fwd(x2d: torch.Tensor, base_weight: torch.Tensor, base_bias: torch.Tensor | None, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> tuple[torch.Tensor, torch.Tensor]:
            return _exec_lora_fwd(x2d, base_weight, base_bias, lora_a, lora_b, scaling)
        @_fused_lora_fwd.register_fake
        def _fused_lora_fwd_fake(x2d, base_weight, base_bias, lora_a, lora_b, scaling):
            return x2d.new_empty((x2d.shape[0], base_weight.shape[0])), x2d.new_empty((x2d.shape[0], lora_a.shape[0]))
    if not (hasattr(torch.ops, "halo") and hasattr(torch.ops.halo, "fused_multi_lora_fwd")):
        @torch.library.custom_op("halo::fused_multi_lora_fwd", mutates_args=())
        def _fused_multi_lora_fwd(x2d: torch.Tensor, base_weights: Sequence[torch.Tensor], active_biases: Sequence[torch.Tensor], bias_indices: Sequence[int], lora_as: Sequence[torch.Tensor], lora_bs: Sequence[torch.Tensor], scalings: Sequence[float]) -> list[torch.Tensor]:
            outs, a_cat, mid_all = _exec_multi_lora_fwd(x2d, base_weights, active_biases, bias_indices, lora_as, lora_bs, scalings)
            return [a_cat, mid_all, *outs]
        @_fused_multi_lora_fwd.register_fake
        def _fused_multi_lora_fwd_fake(x2d, base_weights, active_biases, bias_indices, lora_as, lora_bs, scalings):
            sum_r = sum(a.shape[0] for a in lora_as)
            return [x2d.new_empty((sum_r, x2d.shape[1])), x2d.new_empty((x2d.shape[0], sum_r)), *[x2d.new_empty((x2d.shape[0], w.shape[0])) for w in base_weights]]
    return torch.ops.halo.fused_lora_fwd.default, torch.ops.halo.fused_multi_lora_fwd.default


_FUSED_LORA_FWD_OP, _FUSED_MULTI_LORA_FWD_OP = _register_fused_lora_ops()


def _direct_dispatch_safe() -> bool:
    return inkling2_wave11_enabled() and _len_dispatch_stack is not None and _len_dispatch_stack() == 0


def fused_lora_forward_op(x2d: torch.Tensor, base_weight: torch.Tensor, base_bias: torch.Tensor | None, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused base + scaling * (x @ A.T) @ B.T as an atomic SAC-safe custom op."""
    if _direct_dispatch_safe():
        return _exec_lora_fwd(x2d, base_weight, base_bias, lora_a, lora_b, float(scaling))
    return _FUSED_LORA_FWD_OP(x2d, base_weight, base_bias, lora_a, lora_b, float(scaling))


def fused_multi_lora_forward_op(x2d: torch.Tensor, base_weights: Sequence[torch.Tensor], active_biases: Sequence[torch.Tensor], bias_indices: Sequence[int], lora_as: Sequence[torch.Tensor], lora_bs: Sequence[torch.Tensor], scalings: Sequence[float]) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Execute grouped sibling base + scaling * (x @ A_cat.T) @ B_i.T as one SAC-safe custom op."""
    if _direct_dispatch_safe():
        return _exec_multi_lora_fwd(x2d, base_weights, active_biases, bias_indices, lora_as, lora_bs, scalings)
    res = _FUSED_MULTI_LORA_FWD_OP(x2d, list(base_weights), list(active_biases), list(bias_indices), list(lora_as), list(lora_bs), list(scalings))
    return res[2:], res[0], res[1]


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base_weight, base_bias, lora_a, lora_b, scaling: float) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.stride(0) != 1 and x2d.stride(1) != 1:
            x2d = x2d.contiguous()
        out, mid = fused_lora_forward_op(x2d, base_weight, base_bias, lora_a, lora_b, float(scaling))
        ctx.save_for_backward(x2d, base_weight, lora_a, lora_b, mid)
        ctx.scaling = float(scaling)
        ctx.has_bias = base_bias is not None
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, base_weight, lora_a, lora_b, mid = ctx.saved_tensors
        scaling = ctx.scaling
        go2d = grad_out.reshape(-1, grad_out.shape[-1])
        if go2d.stride(0) != 1 and go2d.stride(1) != 1:
            go2d = go2d.contiguous()
        need_x, need_bw, need_bb, need_a, need_b, _ = ctx.needs_input_grad
        d_mid = None
        if need_x or need_a:
            d_mid = torch.empty((go2d.shape[0], lora_b.shape[1]), device=go2d.device, dtype=lora_b.dtype)
            torch.addmm(d_mid, go2d, lora_b, beta=0.0, alpha=scaling, out=d_mid)
        dx = None
        if need_x:
            dx = torch.mm(go2d, base_weight)
            dx.addmm_(d_mid, lora_a, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.orig_shape)
        dbw = torch.mm(go2d.t(), x2d) if need_bw else None
        dbb = go2d.sum(dim=0) if (ctx.has_bias and need_bb) else None
        da = torch.mm(d_mid.t(), x2d) if need_a else None
        db = None
        if need_b:
            db = torch.empty((lora_b.shape[0], lora_b.shape[1]), device=go2d.device, dtype=lora_b.dtype)
            torch.addmm(db, go2d.t(), mid, beta=0.0, alpha=scaling, out=db)
        return dx, dbw, dbb, da, db, None


class _FusedMultiLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, n_members: int, bias_indices: tuple[int, ...], scalings: tuple[float, ...], *tensors):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.stride(0) != 1 and x2d.stride(1) != 1:
            x2d = x2d.contiguous()
        base_weights = tensors[:n_members]
        lora_as = tensors[n_members : 2 * n_members]
        lora_bs = tensors[2 * n_members : 3 * n_members]
        active_biases = tensors[3 * n_members :]
        outs, a_cat, mid_all = fused_multi_lora_forward_op(
            x2d, base_weights, active_biases, bias_indices, lora_as, lora_bs, scalings
        )
        ctx.save_for_backward(x2d, a_cat, mid_all, *base_weights, *lora_bs)
        ctx.set_materialize_grads(False)
        ctx.n_members = n_members
        ctx.ranks = tuple(a.shape[0] for a in lora_as)
        ctx.bias_indices = bias_indices
        ctx.num_active_biases = len(active_biases)
        ctx.scalings = scalings
        ctx.orig_shape = orig_shape
        return tuple(o.view(*orig_shape[:-1], o.shape[-1]) for o in outs)

    @staticmethod
    def backward(ctx, *grad_outs):
        saved = ctx.saved_tensors
        x2d, a_cat, mid_all = saved[0], saved[1], saved[2]
        n = ctx.n_members
        ranks = ctx.ranks
        scalings = ctx.scalings
        bias_indices = ctx.bias_indices
        base_weights = saved[3 : 3 + n]
        lora_bs = saved[3 + n : 3 + 2 * n]
        needs = ctx.needs_input_grad
        need_x = needs[0]
        need_bws = needs[4 : 4 + n]
        need_as = needs[4 + n : 4 + 2 * n]
        need_bs = needs[4 + 2 * n : 4 + 3 * n]
        need_bbs = needs[4 + 3 * n :]
        gos: list[torch.Tensor | None] = []
        for go in grad_outs:
            if go is None:
                gos.append(None)
                continue
            go2d = go.reshape(-1, go.shape[-1])
            if go2d.stride(0) != 1 and go2d.stride(1) != 1:
                go2d = go2d.contiguous()
            gos.append(go2d)
        any_a = any(need_as[i] and gos[i] is not None for i in range(n))
        need_dmid = need_x or any_a
        d_mid_all = None
        if need_dmid:
            d_mid_all = torch.empty((x2d.shape[0], sum(ranks)), device=x2d.device, dtype=x2d.dtype)
            off = 0
            for i in range(n):
                ri = ranks[i]
                dst = d_mid_all[:, off : off + ri]
                if gos[i] is None:
                    dst.zero_()
                else:
                    torch.addmm(dst, gos[i], lora_bs[i], beta=0.0, alpha=scalings[i], out=dst)
                off += ri
        dA_all = torch.mm(d_mid_all.t(), x2d) if any_a else None
        dbws: list[torch.Tensor | None] = [None] * n
        dAs: list[torch.Tensor | None] = [None] * n
        dBs: list[torch.Tensor | None] = [None] * n
        dbbs: list[torch.Tensor | None] = [None] * ctx.num_active_biases
        dx = None
        off = 0
        for i in range(n):
            ri = ranks[i]
            go_i = gos[i]
            if go_i is not None:
                if need_x:
                    if dx is None:
                        dx = torch.mm(go_i, base_weights[i])
                    else:
                        dx.addmm_(go_i, base_weights[i], beta=1.0, alpha=1.0)
                if need_bws[i]:
                    dbws[i] = torch.mm(go_i.t(), x2d)
                b_idx = bias_indices[i]
                if b_idx >= 0 and need_bbs[b_idx]:
                    dbbs[b_idx] = go_i.sum(dim=0)
                if need_as[i] and dA_all is not None:
                    dAs[i] = dA_all[off : off + ri]
                if need_bs[i]:
                    db = torch.empty_like(lora_bs[i])
                    torch.addmm(db, go_i.t(), mid_all[:, off : off + ri], beta=0.0, alpha=scalings[i], out=db)
                    dBs[i] = db
            off += ri
        if need_x and dx is not None and d_mid_all is not None:
            dx.addmm_(d_mid_all, a_cat, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.orig_shape)
        return (dx, None, None, None, *dbws, *dAs, *dBs, *dbbs)


def _resolve_vanilla_lora_tensors(layer, x: torch.Tensor, *, allow_cpu: bool = False, check_env: bool = True):
    if (check_env and not fused_lora_enabled()) or not ((x.is_cuda or allow_cpu) and x.numel() > 0):
        return None
    if layer.disable_adapters or layer.merged:
        return None
    active = layer.active_adapters
    if len(active) != 1:
        return None
    adapter = active[0]
    cached = getattr(layer, _STRUCT_CACHE_ATTR, None)
    if (
        cached is not None and cached[0] == adapter and cached[1] is layer.base_layer and cached[2] == layer.training
        and layer.lora_A._modules.get(adapter) is cached[4] and layer.lora_B._modules.get(adapter) is cached[5]
        and layer.scaling.get(adapter) == cached[6]
    ):
        base, lora_a, lora_b, scaling_f = cached[3], cached[4], cached[5], cached[6]
        if _has_hooks(base) or _has_hooks(lora_a) or _has_hooks(lora_b):
            return None
        bw, bb, aw, bw_l = base.weight, base.bias, lora_a.weight, lora_b.weight
        if (
            getattr(bw, "_local_tensor", None) is not None or getattr(aw, "_local_tensor", None) is not None
            or getattr(bw_l, "_local_tensor", None) is not None or (bb is not None and getattr(bb, "_local_tensor", None) is not None)
        ):
            return None
    else:
        if adapter not in layer.lora_A or adapter not in layer.lora_B or adapter in getattr(layer, "lora_variant", ()):
            return None
        dropout = layer.lora_dropout[adapter]
        if not (isinstance(dropout, nn.Identity) or (isinstance(dropout, nn.Dropout) and (dropout.p == 0.0 or not layer.training))):
            return None
        scaling = layer.scaling[adapter]
        if not isinstance(scaling, (int, float)):
            return None
        base = layer.base_layer
        if not _is_plain_linear_head(base) or _has_hooks(base):
            return None
        lora_a, lora_b = layer.lora_A[adapter], layer.lora_B[adapter]
        if not (isinstance(lora_a, nn.Linear) and isinstance(lora_b, nn.Linear)) or _has_hooks(lora_a) or _has_hooks(lora_b):
            return None
        if lora_a.bias is not None or lora_b.bias is not None or lora_a.weight.shape[0] <= 0:
            return None
        bw, bb, aw, bw_l = base.weight, base.bias, lora_a.weight, lora_b.weight
        if getattr(aw, "_local_tensor", None) is not None or getattr(bw_l, "_local_tensor", None) is not None:
            return None
        scaling_f = float(scaling)
        setattr(layer, _STRUCT_CACHE_ATTR, (adapter, base, layer.training, base, lora_a, lora_b, scaling_f))
    compute_dtype = torch.get_autocast_dtype("cuda") if (x.is_cuda and torch.is_autocast_enabled("cuda")) else x.dtype
    if not (x.dtype == bw.dtype == aw.dtype == bw_l.dtype == compute_dtype):
        return None
    if bb is not None and bb.dtype != compute_dtype:
        return None
    return bw, bb, aw, bw_l, scaling_f


class _SiblingLoraGroup:
    __slots__ = ("members", "key")

    def __init__(self, members: tuple[nn.Module, ...]) -> None:
        self.members = members
        self.key = id(self)


class _DiscoveryController:
    """One-shot parent hook that partitions sibling PEFT LoRA layers by exact input tensor identity."""
    __slots__ = ("candidates", "records", "active", "handles")

    def __init__(self, candidates: list[nn.Module]) -> None:
        self.candidates = candidates
        self.records: list[tuple[nn.Module, torch.Tensor]] = []
        self.active = False
        self.handles: list[Any] = []

    def pre_hook(self, _mod, _inputs) -> None:
        self.records.clear()
        self.active = True

    def post_hook(self, _mod, _inputs, _output) -> None:
        self.active = False
        for h in self.handles:
            h.remove()
        self.handles.clear()
        for m in self.candidates:
            if getattr(m, _PROBE_ATTR, None) is self:
                delattr(m, _PROBE_ATTR)
        by_input: dict[int, list[nn.Module]] = {}
        seen_mods: set[int] = set()
        for mod, x in self.records:
            mid = id(mod)
            if mid in seen_mods:
                continue
            seen_mods.add(mid)
            by_input.setdefault(id(x), []).append(mod)
        self.records.clear()
        # Activate immediately outside grad (reentrant checkpoint pass 1 / eval / ref sweep); defer across
        # non-reentrant checkpoint recompute so pass 1 and its recompute execute identical custom ops.
        activate_now = not torch.is_grad_enabled()
        for mods in by_input.values():
            if len(mods) < 2:
                continue
            group = _SiblingLoraGroup(tuple(mods))
            attr = _GROUP_ATTR if activate_now else _PENDING_GROUP_ATTR
            for idx, mod in enumerate(mods):
                setattr(mod, attr, (group, idx))


def _promote_pending_group(layer: nn.Module) -> tuple[_SiblingLoraGroup, int] | None:
    pending = getattr(layer, _PENDING_GROUP_ATTR, None)
    if pending is None or _in_backward_recompute():
        return None
    group, idx = pending
    for i, m in enumerate(group.members):
        setattr(m, _GROUP_ATTR, (group, i))
        if hasattr(m, _PENDING_GROUP_ATTR):
            delattr(m, _PENDING_GROUP_ATTR)
    return group, idx


def register_fused_multi_lora(model: nn.Module) -> int:
    """Attach one-shot sibling discovery hooks to container modules with >= 2 PEFT LoRA projections."""
    try:
        linear_cls = importlib.import_module("peft.tuners.lora.layer").Linear
    except Exception:
        return 0
    claimed: set[int] = set()
    controllers = 0
    for parent in reversed(list(model.modules())):
        if isinstance(parent, linear_cls):
            continue
        candidates: list[nn.Module] = []
        for child in parent.children():
            if isinstance(child, linear_cls):
                if (
                    id(child) not in claimed
                    and not hasattr(child, _GROUP_ATTR)
                    and not hasattr(child, _PENDING_GROUP_ATTR)
                    and not hasattr(child, _PROBE_ATTR)
                ):
                    candidates.append(child)
            else:
                inner = getattr(child, "linear", None)
                if (
                    isinstance(inner, linear_cls)
                    and id(inner) not in claimed
                    and not hasattr(inner, _GROUP_ATTR)
                    and not hasattr(inner, _PENDING_GROUP_ATTR)
                    and not hasattr(inner, _PROBE_ATTR)
                ):
                    candidates.append(inner)
        if len(candidates) < 2:
            continue
        ctrl = _DiscoveryController(candidates)
        for m in candidates:
            claimed.add(id(m))
            setattr(m, _PROBE_ATTR, ctrl)
        ctrl.handles.append(parent.register_forward_pre_hook(ctrl.pre_hook))
        ctrl.handles.append(parent.register_forward_hook(ctrl.post_hook))
        controllers += 1
    return controllers


def install_fused_peft_lora(patch_forward: Callable[[type, Callable], None]) -> None:
    """Patch PEFT's vanilla LoRA Linear forward to use fused single- and multi-projection cuBLAS addmm."""
    try:
        linear_cls = importlib.import_module("peft.tuners.lora.layer").Linear
    except Exception:
        return
    if getattr(linear_cls.forward, _PATCHED_ATTR, False):
        return
    orig_forward = linear_cls.forward

    @functools.wraps(orig_forward)
    def fused_lora_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        probe = getattr(self, _PROBE_ATTR, None)
        if probe is not None and probe.active and not args and not kwargs:
            probe.records.append((self, x))
        if not args and not kwargs:
            group_info = getattr(self, _GROUP_ATTR, None)
            if group_info is None and hasattr(self, _PENDING_GROUP_ATTR):
                group_info = _promote_pending_group(self)
            if group_info is not None and fused_multi_lora_enabled():
                group, idx = group_info
                pending_map = _pending_map()
                if idx > 0:
                    entry = pending_map.get(group.key)
                    if entry is not None and entry[0] is x:
                        out = entry[1][idx]
                        if out is not None:
                            entry[1][idx] = None
                            entry[2] -= 1
                            if entry[2] == 0:
                                pending_map.pop(group.key, None)
                            return out
                else:
                    if fused_lora_enabled():
                        resolved = [_resolve_vanilla_lora_tensors(m, x, check_env=False) for m in group.members]
                    else:
                        resolved = [None]
                    if all(r is not None for r in resolved):
                        base_weights = [r[0] for r in resolved]
                        active_biases: list[torch.Tensor] = []
                        bias_indices: list[int] = []
                        for r in resolved:
                            if r[1] is None:
                                bias_indices.append(-1)
                            else:
                                bias_indices.append(len(active_biases))
                                active_biases.append(r[1])
                        lora_as = [r[2] for r in resolved]
                        lora_bs = [r[3] for r in resolved]
                        scalings = tuple(r[4] for r in resolved)
                        outs = _FusedMultiLoraLinear.apply(
                            x, len(resolved), tuple(bias_indices), scalings, *base_weights, *lora_as, *lora_bs,
                            *active_biases
                        )
                        pending_map[group.key] = [x, [None, *outs[1:]], len(outs) - 1]
                        return outs[0]
                    pending_map.pop(group.key, None)
            tensors = _resolve_vanilla_lora_tensors(self, x)
            if tensors is not None:
                return _FusedLoraLinear.apply(x, *tensors)
        return orig_forward(self, x, *args, **kwargs)
    setattr(fused_lora_forward, _PATCHED_ATTR, True)
    patch_forward(linear_cls, fused_lora_forward)
