#!/usr/bin/env python
"""Parity, edge-case, and toggle tests for post-router MoE fusions and sync-free Triton grouped GEMM."""

from __future__ import annotations

import warnings
from unittest.mock import patch

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP
from transformers.models.mistral4.configuration_mistral4 import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4MoE

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.env import moe_post_router_fusion_enabled
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import MoEBiasWeightedUnpermute, MoEUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.moe.expert_lora_spec import ExpertLoraSpec


def test_env_toggles(monkeypatch):
    monkeypatch.delenv("HALO_MOE_POST_ROUTER_FUSION", raising=False)
    assert moe_post_router_fusion_enabled() is True
    monkeypatch.setenv("HALO_MOE_POST_ROUTER_FUSION", "0")
    assert moe_post_router_fusion_enabled() is False
    assert rank_uniform_settings()["HALO_MOE_POST_ROUTER_FUSION"] is False
    monkeypatch.delenv("HALO_MOE_POST_ROUTER_FUSION", raising=False)
    assert rank_uniform_settings()["HALO_MOE_POST_ROUTER_FUSION"] is True

@pytest.mark.parametrize("combine", [GluCombine.silu(), GluCombine.gelu_tanh(), GluCombine.gptoss(1.702, 7.0)])
def test_weighted_glu_cpu_parity(combine: GluCombine):
    torch.manual_seed(0)
    gu = torch.randn(12, 32, dtype=torch.float32, requires_grad=True)
    w = torch.rand(12, dtype=torch.float32, requires_grad=True)
    out = combine.packed_weighted(gu, w)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    g_gu, g_w = gu.grad.clone(), w.grad.clone()

    gu_ref = gu.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    out_ref = combine.packed(gu_ref) * w_ref.unsqueeze(-1)
    out_ref.backward(grad_out)

    assert torch.allclose(out, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_gu, gu_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_w, w_ref.grad, atol=1e-5, rtol=1e-5)


def test_bias_weighted_glu_and_unpermute_cpu_parity():
    torch.manual_seed(1)
    n_tok, top_k, num_exp, width, hidden = 8, 2, 4, 16, 24
    experts = torch.randint(0, num_exp, (n_tok, top_k))
    weights = torch.softmax(torch.randn(n_tok, top_k), dim=-1).requires_grad_(True)
    s_idx, s_w, s_eids, offs, inv_map = sort_routing_by_expert(experts, weights, num_exp, None)
    n_sorted = s_idx.shape[0]

    gate = torch.randn(n_sorted, width, requires_grad=True)
    up = torch.randn(n_sorted, width, requires_grad=True)
    gb = torch.randn(num_exp, width, requires_grad=True)
    ub = torch.randn(num_exp, width, requires_grad=True)
    db = torch.randn(num_exp, hidden, requires_grad=True)
    y = torch.randn(n_sorted, hidden, requires_grad=True)

    combine = GluCombine.gptoss(1.702, 7.0)
    glu_out = combine.bias_weighted(gate, up, gb, ub, s_w, s_eids, offs)
    unp_out = MoEBiasWeightedUnpermute.apply(y, db, s_w, s_idx, s_eids, inv_map, offs)
    loss = glu_out.sum() + unp_out.sum()
    loss.backward()

    # Eager reference
    gate_r = gate.detach().clone().requires_grad_(True)
    up_r = up.detach().clone().requires_grad_(True)
    gb_r = gb.detach().clone().requires_grad_(True)
    ub_r = ub.detach().clone().requires_grad_(True)
    db_r = db.detach().clone().requires_grad_(True)
    y_r = y.detach().clone().requires_grad_(True)
    w_r = weights.detach().clone().requires_grad_(True)
    _, sw_r, _, _, _ = sort_routing_by_expert(experts, w_r, num_exp, None)
    glu_ref = combine(gate_r + gb_r[s_eids], up_r + ub_r[s_eids]) * sw_r.unsqueeze(-1)
    unp_ref = MoEUnpermute.apply(y_r + sw_r.unsqueeze(-1) * db_r[s_eids], s_idx, inv_map)
    (glu_ref.sum() + unp_ref.sum()).backward()

    assert torch.allclose(glu_out, glu_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(unp_out, unp_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gb.grad, gb_r.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ub.grad, ub_r.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(db.grad, db_r.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(weights.grad, w_r.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
