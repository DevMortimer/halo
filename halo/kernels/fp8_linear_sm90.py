"""Hopper SM90+ and Ada/Blackwell SM89+ tensorwise FP8 nn.Linear over torch._scaled_mm."""

from __future__ import annotations

import contextlib
import re
import types
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import sm90_fp8_linear_enabled

E4M3_MAX = 448.0
FP8_MIN_DIM = 256
FP8_ALIGN = 16
FP8_FROZEN_CACHE_FRAC = 0.22
FP8_FROZEN_TRANSPOSE_CACHE_FRAC = 0.12
_SKIP_FP8_NAME_RE = re.compile(
    r"(?:^|\.)(?:lm_head|embed\w*|wte|wpe|router|gate|lora_[ab]|lora_magnitude_vector"
    r"|vision_tower|vision_model|multi_modal_projector|relative_position_bias"
    r"|message_gate|attention_input|message_input|sconv|conv1d|norm\w*|layernorm|rmsnorm"
    r"|base_layer)(?:\.|$)",
    re.IGNORECASE,
)

_triton_fp8_cap: dict[int, bool] = {}
_frozen_cache: dict[tuple[int, int, tuple[int, int], int], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
_frozen_cache_bytes: dict[int, int] = {}
_frozen_refs: dict[tuple[int, int, tuple[int, int], int], weakref.ref[Any]] = {}
_dispatch_stats: dict[str, int] = {
    "fwd": 0,
    "bwd_dx": 0,
    "frozen_hits": 0,
    "frozen_misses": 0,
    "dynamic_w_quants": 0,
}


def reset_fp8_stats() -> None:
    for key in _dispatch_stats:
        _dispatch_stats[key] = 0


def get_fp8_stats() -> dict[str, int]:
    return dict(_dispatch_stats)


def clear_fp8_cache() -> None:
    _frozen_cache.clear()
    _frozen_cache_bytes.clear()
    _frozen_refs.clear()


@triton.jit
def _cast_fp8_e4m3_kernel(x_ptr, out_ptr, scale_ptr, n_elements, FMAX: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    scale = tl.load(scale_ptr)
    inv_scale = tl.where(scale > 0.0, 1.0 / scale, 1.0)
    val = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.minimum(tl.maximum(val * inv_scale, -FMAX), FMAX).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(out_ptr + offs, q, mask=mask)


def _triton_fp8_capable(device: torch.device) -> bool:
    idx = 0 if device.index is None else int(device.index)
    if (capable := _triton_fp8_cap.get(idx)) is None:
        try:
            target = triton.runtime.driver.active.get_current_target()
            arch = int(getattr(target, "arch", 0) or 0)
            capable = arch >= 89
        except Exception:
            capable = False
        _triton_fp8_cap[idx] = capable
    return capable


def _device_supports_fp8_mm(device: torch.device) -> bool:
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm"):
        return False
    return torch.cuda.get_device_capability(device) >= (8, 9)


def quantize_tensor_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t_c = t if t.is_contiguous() else t.contiguous()
    amax = t_c.abs().amax().float().clamp(min=1e-12)
    scale = (amax / E4M3_MAX).reshape(1)
    if _triton_fp8_capable(t_c.device):
        out = torch.empty_like(t_c, dtype=torch.float8_e4m3fn)
        n = t_c.numel()
        if n > 0:
            _cast_fp8_e4m3_kernel[(triton.cdiv(n, 1024),)](t_c, out, scale, n, FMAX=E4M3_MAX, BLOCK=1024)
        return out, scale
    out = (t_c.float() * (E4M3_MAX / amax)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return out, scale


def get_frozen_weight_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    dev_idx = 0 if w.device.index is None else int(w.device.index)
    key = (w.data_ptr(), w._version, (int(w.shape[0]), int(w.shape[1])), dev_idx)
    cached = _frozen_cache.get(key)
    if cached is not None:
        _dispatch_stats["frozen_hits"] += 1
        return cached
    _dispatch_stats["frozen_misses"] += 1
    w_q, w_s = quantize_tensor_fp8(w)
    wt_q: torch.Tensor | None = None
    total_mem = int(torch.cuda.get_device_properties(dev_idx).total_memory)
    used = _frozen_cache_bytes.get(dev_idx, 0)
    base_bytes = w_q.numel()
    if used + base_bytes <= int(total_mem * FP8_FROZEN_CACHE_FRAC):
        add_bytes = base_bytes
        if used + 2 * base_bytes <= int(total_mem * FP8_FROZEN_TRANSPOSE_CACHE_FRAC):
            wt_q = w_q.t().contiguous()
            add_bytes += base_bytes
        _frozen_cache[key] = (w_q, w_s, wt_q)
        _frozen_cache_bytes[dev_idx] = used + add_bytes

        def _evict(_ref, _k=key, _d=dev_idx, _b=add_bytes):
            if _frozen_cache.pop(_k, None) is not None:
                _frozen_cache_bytes[_d] = max(0, _frozen_cache_bytes.get(_d, 0) - _b)
            _frozen_refs.pop(_k, None)

        with contextlib.suppress(TypeError):
            _frozen_refs[key] = weakref.ref(w, _evict)
    return w_q, w_s, wt_q


def can_use_sm90_fp8_linear(x2d: torch.Tensor, w: torch.Tensor) -> bool:
    if not sm90_fp8_linear_enabled():
        return False
    if not (x2d.is_cuda and w.is_cuda and x2d.dtype == torch.bfloat16 and w.dtype == torch.bfloat16):
        return False
    if w.ndim != 2 or x2d.ndim != 2 or getattr(w, "_local_tensor", None) is not None:
        return False
    if torch.compiler.is_compiling():
        return False
    m, k = x2d.shape
    n = w.shape[0]
    if w.shape[1] != k or m < FP8_ALIGN or (m & 15) != 0:
        return False
    if k < FP8_MIN_DIM or n < FP8_MIN_DIM or (k & 15) != 0 or (n & 15) != 0:
        return False
    return _device_supports_fp8_mm(x2d.device)


def fp8_mm_fwd(
    x2d: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    x_q, x_s = quantize_tensor_fp8(x2d)
    if not w.requires_grad:
        w_q, w_s, wt_q = get_frozen_weight_fp8(w)
    else:
        _dispatch_stats["dynamic_w_quants"] += 1
        w_q, w_s = quantize_tensor_fp8(w)
        wt_q = None
    out = torch._scaled_mm(x_q, w_q.t(), scale_a=x_s, scale_b=w_s, out_dtype=torch.bfloat16, use_fast_accum=True)
    if bias is not None:
        out.add_(bias if bias.dtype == torch.bfloat16 else bias.to(torch.bfloat16))
    _dispatch_stats["fwd"] += 1
    return out, w_q, w_s, wt_q


def fp8_mm_bwd_dx(
    go2d: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    wt_q: torch.Tensor | None = None,
) -> torch.Tensor:
    go_q, go_s = quantize_tensor_fp8(go2d)
    # cuBLASLt torch._scaled_mm requires column-major mat2 (stride(-2) == 1).
    w_col = wt_q.t() if wt_q is not None else w_q.t().contiguous().t()
    dx = torch._scaled_mm(go_q, w_col, scale_a=go_s, scale_b=w_s, out_dtype=torch.bfloat16, use_fast_accum=True)
    _dispatch_stats["bwd_dx"] += 1
    return dx


class _Sm90Fp8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        out, w_q, w_s, wt_q = fp8_mm_fwd(x2d, weight, bias)
        save_x = x2d if weight.requires_grad else x2d.new_empty((0,))
        save_wt = wt_q if wt_q is not None else w_q.new_empty((0,))
        ctx.save_for_backward(save_x, w_q, w_s, save_wt)
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        ctx.has_wt = wt_q is not None
        return out.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        save_x, w_q, w_s, save_wt = ctx.saved_tensors
        go2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not go2d.is_contiguous():
            go2d = go2d.contiguous()
        need_x, need_w, need_b = ctx.needs_input_grad
        dx = None
        if need_x:
            dx = fp8_mm_bwd_dx(go2d, w_q, w_s, save_wt if ctx.has_wt else None).view(ctx.orig_shape)
        dw = torch.mm(go2d.t(), save_x) if need_w else None
        db = go2d.sum(dim=0) if (ctx.has_bias and need_b) else None
        return dx, dw, db


def sm90_fp8_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if not can_use_sm90_fp8_linear(x2d, weight):
        return F.linear(x, weight, bias)
    if not torch.is_grad_enabled():
        out, _, _, _ = fp8_mm_fwd(x2d, weight, bias)
        return out.view(*orig_shape[:-1], weight.shape[0])
    return _Sm90Fp8LinearFn.apply(x, weight, bias)


class Sm90Fp8Linear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training:
            return sm90_fp8_linear(input, self.weight, self.bias)
        return F.linear(input, self.weight, self.bias)


def _fsdp_fp8_forward(self: nn.Linear, input: torch.Tensor) -> torch.Tensor:
    if self.training:
        return sm90_fp8_linear(input, self.weight, self.bias)
    return F.linear(input, self.weight, self.bias)


def _is_eligible_module(name: str, mod: nn.Module) -> bool:
    if not isinstance(mod, nn.Linear) or isinstance(mod, Sm90Fp8Linear):
        return False
    if _SKIP_FP8_NAME_RE.search(name):
        return False
    if mod.in_features < FP8_MIN_DIM or mod.out_features < FP8_MIN_DIM:
        return False
    if (mod.in_features & 15) != 0 or (mod.out_features & 15) != 0:
        return False
    if "forward" in vars(mod):
        return False
    cls = type(mod)
    if cls is nn.Linear:
        return True
    return cls.forward is nn.Linear.forward and any(b.__name__ == "FSDPModule" for b in cls.__mro__)


def install_sm90_fp8_linears(model: nn.Module) -> int:
    lora_bases: set[int] = set()
    for mod in model.modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
            lora_bases.add(id(mod.base_layer))
    installed = 0
    for name, mod in model.named_modules():
        if id(mod) in lora_bases or not _is_eligible_module(name, mod):
            continue
        if type(mod) is nn.Linear:
            mod.__class__ = Sm90Fp8Linear
        else:
            mod.forward = types.MethodType(_fsdp_fp8_forward, mod)
        installed += 1
    return installed
