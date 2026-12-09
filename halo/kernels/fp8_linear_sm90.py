"""Hopper SM90+ and Ada/Blackwell SM89+ ephemeral tensorwise FP8 nn.Linear over torch._scaled_mm.

Design invariants:
- Ephemeral weight quantization only: retains zero persistent per-layer FP8 weight copies
  (eliminates 31 GiB OOM on 30B LoRA and prevents FSDP2 unshard/reshard storage aliasing).
- Shape-gated to stay faster than cuBLAS BF16: frozen base weights require M >= 2048 and
  K, N >= 512; trainable Full-FT weights require M >= 4096 and K, N >= 1024; all dims 16-aligned.
- Mamba-2 / SSM projections stay in BF16 to prevent recurrent scan precision drift.
- Safe fallback to BF16 on < SM89, when HALO_SM90_FP8_LINEAR=0, under torch.compile, on
  sharded DTensors, or on resharded zero-storage FSDP2 parameters.
"""

from __future__ import annotations

import re
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import sm90_fp8_linear_enabled

E4M3_MAX = 448.0
FP8_ALIGN = 16
FP8_MIN_DIM = 512
FP8_MIN_M = 2048
FP8_TRAINABLE_MIN_M = 4096
FP8_TRAINABLE_MIN_DIM = 1024
_SKIP_FP8_NAME_RE = re.compile(
    r"(?:^|\.)(?:lm_head|embed\w*|wte|wpe|router|gate|lora_[ab]|lora_magnitude_vector"
    r"|vision_tower|vision_model|multi_modal_projector|relative_position_bias"
    r"|message_gate|attention_input|message_input|sconv|conv1d|norm\w*|layernorm|rmsnorm"
    r"|mixer|mamba\w*|ssm\w*|in_proj|out_proj|dt_proj|x_proj|base_layer)(?:\.|$)",
    re.IGNORECASE,
)

_triton_fp8_cap: dict[int, bool] = {}
_dispatch_stats: dict[str, int] = {
    "fwd": 0,
    "bwd_dx": 0,
    "ephemeral_w_quants": 0,
    "dynamic_w_quants": 0,
    "bf16_fallbacks": 0,
}


def reset_fp8_stats() -> None:
    for key in _dispatch_stats:
        _dispatch_stats[key] = 0


def get_fp8_stats() -> dict[str, int]:
    return dict(_dispatch_stats)


def get_fp8_cache_bytes(_device: int | None = None) -> int:
    """Return persistent FP8 weight cache bytes (always 0 under ephemeral quantization)."""
    return 0


def clear_fp8_cache() -> None:
    """Clear capability probe state; ephemeral quantization retains zero cached tensors."""
    _triton_fp8_cap.clear()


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
        try:
            out = torch.empty_like(t_c, dtype=torch.float8_e4m3fn)
            n = t_c.numel()
            if n > 0:
                _cast_fp8_e4m3_kernel[(triton.cdiv(n, 1024),)](t_c, out, scale, n, FMAX=E4M3_MAX, BLOCK=1024)
            return out, scale
        except Exception:
            idx = 0 if t_c.device.index is None else int(t_c.device.index)
            _triton_fp8_cap[idx] = False
    out = (t_c.float() * (E4M3_MAX / amax)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return out, scale


def get_frozen_weight_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Ephemerally quantize a frozen weight tensor without persistent cross-layer caching."""
    _dispatch_stats["ephemeral_w_quants"] += 1
    w_q, w_s = quantize_tensor_fp8(w)
    return w_q, w_s, None


def can_use_sm90_fp8_linear(x2d: torch.Tensor, w: torch.Tensor, *, bwd_dx: bool = False) -> bool:
    if not sm90_fp8_linear_enabled():
        return False
    if not (x2d.is_cuda and w.is_cuda and x2d.dtype == torch.bfloat16 and w.dtype == torch.bfloat16):
        return False
    if w.ndim != 2 or x2d.ndim != 2:
        return False
    if getattr(w, "_local_tensor", None) is not None or getattr(x2d, "_local_tensor", None) is not None:
        return False
    if w.untyped_storage().size() == 0 or x2d.untyped_storage().size() == 0:
        return False
    if torch.compiler.is_compiling():
        return False
    if bwd_dx:
        m, n = x2d.shape
        k = w.shape[1]
        if w.shape[0] != n:
            return False
    else:
        m, k = x2d.shape
        n = w.shape[0]
        if w.shape[1] != k:
            return False
    if (m & 15) != 0 or (k & 15) != 0 or (n & 15) != 0:
        return False
    if w.requires_grad:
        if m < FP8_TRAINABLE_MIN_M or k < FP8_TRAINABLE_MIN_DIM or n < FP8_TRAINABLE_MIN_DIM:
            return False
    else:
        if m < FP8_MIN_M or k < FP8_MIN_DIM or n < FP8_MIN_DIM:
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


def fp8_mm_bwd_dx_from_weight(go2d: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if not w.requires_grad:
        w_q, w_s, wt_q = get_frozen_weight_fp8(w)
    else:
        _dispatch_stats["dynamic_w_quants"] += 1
        w_q, w_s = quantize_tensor_fp8(w)
        wt_q = None
    return fp8_mm_bwd_dx(go2d, w_q, w_s, wt_q)


class _Sm90Fp8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        out, _, _, _ = fp8_mm_fwd(x2d, weight, bias)
        # Save live weight (not an FP8 copy) so FSDP2 resharding releases unsharded storage cleanly.
        save_x = x2d if weight.requires_grad else x2d.new_empty((0,))
        ctx.save_for_backward(save_x, weight)
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        return out.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        save_x, weight = ctx.saved_tensors
        go2d = grad_out.reshape(-1, grad_out.shape[-1])
        if not go2d.is_contiguous():
            go2d = go2d.contiguous()
        need_x, need_w, need_b = ctx.needs_input_grad
        dx = None
        if need_x:
            if can_use_sm90_fp8_linear(go2d, weight, bwd_dx=True):
                dx = fp8_mm_bwd_dx_from_weight(go2d, weight).view(ctx.orig_shape)
            else:
                _dispatch_stats["bf16_fallbacks"] += 1
                dx = torch.mm(go2d, weight).view(ctx.orig_shape)
        dw = torch.mm(go2d.t(), save_x) if need_w else None
        db = go2d.sum(dim=0) if (ctx.has_bias and need_b) else None
        return dx, dw, db


def sm90_fp8_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if not can_use_sm90_fp8_linear(x2d, weight):
        _dispatch_stats["bf16_fallbacks"] += 1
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
