"""CPU unit tests for sibling-grouped fused multi-LoRA discovery, autograd parity, and fallbacks."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels.fused_lora import (
    _GROUP_ATTR,
    _FusedMultiLoraLinear,
    install_fused_peft_lora,
    register_fused_multi_lora,
)
from halo.models.gradient_checkpointing import patch_layer_forward


class _WrapperProj(nn.Module):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _ToyHybridModel(nn.Module):
    def __init__(self, h: int = 32) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"model_type": "toy"})()
        self.attn = nn.Module()
        self.attn.q_proj = nn.Linear(h, h, bias=True)
        self.attn.k_proj = nn.Linear(h, h // 2, bias=False)
        self.attn.v_proj = nn.Linear(h, h // 2, bias=False)
        self.attn.o_proj = nn.Linear(h, h, bias=False)
        self.attn.forward = self._attn_forward

        self.inkling_attn = nn.Module()
        self.inkling_attn.q_proj = _WrapperProj(h, h)
        self.inkling_attn.k_proj = _WrapperProj(h, h // 2)
        self.inkling_attn.v_proj = _WrapperProj(h, h // 2)
        self.inkling_attn.relative_position_bias = _WrapperProj(h, 8)
        self.inkling_attn.forward = self._inkling_attn_forward

    def _attn_forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.attn.q_proj(x)
        k = self.attn.k_proj(x)
        v = self.attn.v_proj(x)
        return self.attn.o_proj(q + torch.cat([k, v], dim=-1))

    def _inkling_attn_forward(self, x: torch.Tensor, x_kv: torch.Tensor | None = None) -> torch.Tensor:
        kv_in = x if x_kv is None else x_kv
        q = self.inkling_attn.q_proj(x)
        k = self.inkling_attn.k_proj(kv_in)
        v = self.inkling_attn.v_proj(kv_in)
        r = self.inkling_attn.relative_position_bias(x)
        return q + torch.cat([k, v], dim=-1) + r.sum(dim=-1, keepdim=True)

    def forward(self, x: torch.Tensor, x_kv: torch.Tensor | None = None) -> torch.Tensor:
        return self.attn(x) + self.inkling_attn(x, x_kv=x_kv)


def test_fused_multi_lora_autograd_exact_cpu_parity():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 16, requires_grad=True)
    ws = [torch.randn(16, 16), torch.randn(8, 16), torch.randn(8, 16)]
    bs_base = [torch.randn(16), None, torch.randn(8)]
    a_list = [torch.randn(4, 16, requires_grad=True) for _ in range(3)]
    b_list = [torch.randn(d, 4, requires_grad=True) for d in (16, 8, 8)]
    scalings = (2.0, 1.5, 0.5)
    gos = [torch.randn(2, 6, 16), torch.randn(2, 6, 8), None]

    ref_x = x.detach().clone().requires_grad_(True)
    ref_as = [a.detach().clone().requires_grad_(True) for a in a_list]
    ref_bs = [b.detach().clone().requires_grad_(True) for b in b_list]
    ref_outs = [
        F.linear(ref_x, w, bb) + F.linear(F.linear(ref_x, a), b) * sc
        for w, bb, a, b, sc in zip(ws, bs_base, ref_as, ref_bs, scalings, strict=True)
    ]
    torch.autograd.backward([ref_outs[0], ref_outs[1]], [gos[0], gos[1]])

    active_biases = [bs_base[0], bs_base[2]]
    bias_indices = (0, -1, 1)
    got_outs = _FusedMultiLoraLinear.apply(x, 3, bias_indices, scalings, *ws, *a_list, *b_list, *active_biases)
    torch.autograd.backward([got_outs[0], got_outs[1]], [gos[0], gos[1]])

    for ro, go in zip(ref_outs, got_outs, strict=True):
        torch.testing.assert_close(go, ro, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x.grad, ref_x.grad, atol=1e-5, rtol=1e-5)
    for i in (0, 1):
        torch.testing.assert_close(a_list[i].grad, ref_as[i].grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b_list[i].grad, ref_bs[i].grad, atol=1e-5, rtol=1e-5)
    assert a_list[2].grad is None and b_list[2].grad is None


def test_sibling_discovery_direct_and_inkling_wrappers():
    install_fused_peft_lora(patch_layer_forward)
    base = _ToyHybridModel(h=32)
    cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r"(?:.*(?:^|\.)attn\.(q_proj|k_proj|v_proj|o_proj)|.*\.linear)$",
    )
    peft_model = get_peft_model(base, cfg)
    n_ctrl = register_fused_multi_lora(peft_model)
    assert n_ctrl == 2

    x = torch.randn(2, 4, 32)
    x_kv = torch.randn(2, 4, 32)
    with torch.no_grad():
        _ = peft_model(x, x_kv=x_kv)

    attn = peft_model.base_model.model.attn
    q_grp, q_idx = getattr(attn.q_proj, _GROUP_ATTR)
    k_grp, k_idx = getattr(attn.k_proj, _GROUP_ATTR)
    v_grp, v_idx = getattr(attn.v_proj, _GROUP_ATTR)
    assert q_grp is k_grp is v_grp
    assert (q_idx, k_idx, v_idx) == (0, 1, 2)
    assert not hasattr(attn.o_proj, _GROUP_ATTR)

    # Distinct x_kv splits Inkling2 FullAttention into (q, rel_bias) and (k, v) without mis-grouping.
    ia = peft_model.base_model.model.inkling_attn
    iq_grp, _ = getattr(ia.q_proj.linear, _GROUP_ATTR)
    ir_grp, _ = getattr(ia.relative_position_bias.linear, _GROUP_ATTR)
    ik_grp, _ = getattr(ia.k_proj.linear, _GROUP_ATTR)
    iv_grp, _ = getattr(ia.v_proj.linear, _GROUP_ATTR)
    assert iq_grp is ir_grp and ik_grp is iv_grp and iq_grp is not ik_grp


def test_rank_uniform_env_lists_fused_multi_lora(monkeypatch):
    monkeypatch.setenv("HALO_FUSED_MULTI_LORA", "0")
    assert rank_uniform_settings()["HALO_FUSED_MULTI_LORA"] is False
    monkeypatch.setenv("HALO_FUSED_MULTI_LORA", "1")
    assert rank_uniform_settings()["HALO_FUSED_MULTI_LORA"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
