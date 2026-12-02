"""SAC-safe fused cuBLAS addmm_ forward/backward for vanilla single-adapter PEFT LoRA Linear layers."""

from __future__ import annotations

import functools
import importlib
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import fused_lora_enabled
from halo.kernels.patch_registry import register_active_patch

_FUSED_LORA_ENABLED = fused_lora_enabled()
_PATCHED_ATTR = "_halo_fused_peft_lora"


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


def _register_fused_lora_custom_op():
    if hasattr(torch.ops, "halo") and hasattr(torch.ops.halo, "fused_lora_fwd"):
        return torch.ops.halo.fused_lora_fwd.default

    @torch.library.custom_op("halo::fused_lora_fwd", mutates_args=())
    def _fused_lora_fwd(
        x2d: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = F.linear(x2d, base_weight, base_bias)
        mid = F.linear(x2d, lora_a)
        out.addmm_(mid, lora_b.t(), beta=1.0, alpha=scaling)
        return out, mid

    @_fused_lora_fwd.register_fake
    def _fused_lora_fwd_fake(x2d, base_weight, base_bias, lora_a, lora_b, scaling):
        return (
            x2d.new_empty((x2d.shape[0], base_weight.shape[0])),
            x2d.new_empty((x2d.shape[0], lora_a.shape[0])),
        )

    return torch.ops.halo.fused_lora_fwd.default


_FUSED_LORA_FWD_OP = _register_fused_lora_custom_op()


def fused_lora_forward_op(
    x2d: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused base + scaling * (x @ A.T) @ B.T as an atomic SAC-safe custom op."""
    return _FUSED_LORA_FWD_OP(x2d, base_weight, base_bias, lora_a, lora_b, float(scaling))


class _FusedLoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if x2d.stride(0) != 1 and x2d.stride(1) != 1:
            x2d = x2d.contiguous()
        out, mid = fused_lora_forward_op(x2d, base_weight, base_bias, lora_a, lora_b, float(scaling))
        ctx.save_for_backward(x2d, base_weight, lora_a, lora_b, mid)
        ctx.scaling = scaling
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

        d_mid = torch.mm(go2d, lora_b) if (need_x or need_a) else None
        if d_mid is not None:
            d_mid.mul_(scaling)

        dx = None
        if need_x:
            dx = torch.mm(go2d, base_weight)
            dx.addmm_(d_mid, lora_a, beta=1.0, alpha=1.0)
            dx = dx.view(ctx.orig_shape)

        dbw = torch.mm(go2d.t(), x2d) if need_bw else None
        dbb = go2d.sum(dim=0) if (ctx.has_bias and need_bb) else None
        da = torch.mm(d_mid.t(), x2d) if need_a else None
        if need_b:
            db = torch.empty((lora_b.shape[0], lora_b.shape[1]), device=go2d.device, dtype=lora_b.dtype)
            torch.addmm(db, go2d.t(), mid, beta=0.0, alpha=scaling, out=db)
        else:
            db = None
        return dx, dbw, dbb, da, db, None


def _resolve_vanilla_lora_tensors(layer, x: torch.Tensor):
    if not (_FUSED_LORA_ENABLED and x.is_cuda and x.numel() > 0):
        return None
    if layer.disable_adapters or layer.merged:
        return None
    active = layer.active_adapters
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in layer.lora_A or adapter not in layer.lora_B:
        return None
    if adapter in getattr(layer, "lora_variant", ()):
        return None
    dropout = layer.lora_dropout[adapter]
    if not (
        isinstance(dropout, nn.Identity)
        or (isinstance(dropout, nn.Dropout) and (dropout.p == 0.0 or not layer.training))
    ):
        return None
    scaling = layer.scaling[adapter]
    if not isinstance(scaling, (int, float)):
        return None
    base = layer.base_layer
    if not _is_plain_linear_head(base) or _has_hooks(base):
        return None
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    if not (isinstance(lora_a, nn.Linear) and isinstance(lora_b, nn.Linear)):
        return None
    if _has_hooks(lora_a) or _has_hooks(lora_b):
        return None
    if lora_a.bias is not None or lora_b.bias is not None or lora_a.weight.shape[0] <= 0:
        return None
    if (
        getattr(lora_a.weight, "_local_tensor", None) is not None
        or getattr(lora_b.weight, "_local_tensor", None) is not None
    ):
        return None
    compute_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
    if not (x.dtype == base.weight.dtype == lora_a.weight.dtype == lora_b.weight.dtype == compute_dtype):
        return None
    if base.bias is not None and base.bias.dtype != compute_dtype:
        return None
    return base.weight, base.bias, lora_a.weight, lora_b.weight, float(scaling)


def install_fused_peft_lora() -> None:
    """Idempotently wrap peft.tuners.lora.layer.Linear.forward with SAC-safe fused addmm_ LoRA."""
    if not _FUSED_LORA_ENABLED:
        return
    try:
        lora_layer_mod = importlib.import_module("peft.tuners.lora.layer")
    except Exception:
        return
    linear_cls = getattr(lora_layer_mod, "Linear", None)
    if linear_cls is None:
        return
    if getattr(linear_cls.forward, _PATCHED_ATTR, False):
        register_active_patch(
            "fused_peft_lora",
            "peft.tuners.lora.layer.Linear.forward",
            linear_cls.forward,
            detail="halo::fused_lora_fwd (idempotent)",
        )
        return
    orig_forward = linear_cls.forward
    variant_keys = ("alora_offsets", "arrow_config")

    @functools.wraps(orig_forward)
    def fused_lora_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if (
            not args
            and kwargs.get("adapter_names") is None
            and not any(kwargs.get(k) is not None for k in variant_keys)
        ):
            tensors = _resolve_vanilla_lora_tensors(self, x)
            if tensors is not None:
                return _FusedLoraLinear.apply(x, *tensors)
        return orig_forward(self, x, *args, **kwargs)

    setattr(fused_lora_forward, _PATCHED_ATTR, True)
    linear_cls.forward = fused_lora_forward
    register_active_patch(
        "fused_peft_lora",
        "peft.tuners.lora.layer.Linear.forward",
        fused_lora_forward,
        detail="halo::fused_lora_fwd",
    )
