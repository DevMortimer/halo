#!/usr/bin/env python
"""Parity, edge-case, and toggle tests for post-router MoE fusions and sync-free Triton grouped GEMM."""

from __future__ import annotations

import warnings
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import MoEBiasWeightedUnpermute, MoEGatherPermute, MoEUnpermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.triton_grouped_mm import (
    moe_post_router_fusion_enabled,
    triton_dual_grouped_mm,
    triton_grouped_mm,
    triton_grouped_mm_add,
    triton_grouped_mm_enabled,
)
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP
from transformers.models.mistral4.configuration_mistral4 import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import Mistral4MoE


def test_env_toggles(monkeypatch):
    monkeypatch.delenv("HALO_MOE_POST_ROUTER_FUSION", raising=False)
    assert moe_post_router_fusion_enabled() is True
    monkeypatch.setenv("HALO_MOE_POST_ROUTER_FUSION", "0")
    assert moe_post_router_fusion_enabled() is False

    assert triton_grouped_mm_enabled(torch.device("cpu")) is False
    monkeypatch.setenv("HALO_MOE_TRITON_GROUPED_MM", "0")
    assert triton_grouped_mm_enabled(torch.device("cuda", 0)) is False
    monkeypatch.setenv("HALO_MOE_TRITON_GROUPED_MM", "1")
    assert triton_grouped_mm_enabled(torch.device("cuda", 0)) is True

    from halo.distributed.rank_uniform_env import rank_uniform_settings
    from halo.env import moe_post_router_fusion_enabled as env_moe_fusion
    from halo.env import moe_triton_grouped_mm_mode

    assert env_moe_fusion() is False
    assert moe_triton_grouped_mm_mode() == "on"
    settings = rank_uniform_settings()
    assert settings["HALO_MOE_POST_ROUTER_FUSION"] is False
    assert settings["HALO_MOE_TRITON_GROUPED_MM"] == "on"
    monkeypatch.delenv("HALO_MOE_POST_ROUTER_FUSION", raising=False)
    monkeypatch.delenv("HALO_MOE_TRITON_GROUPED_MM", raising=False)
    defaults = rank_uniform_settings()
    assert defaults["HALO_MOE_POST_ROUTER_FUSION"] is True
    assert defaults["HALO_MOE_TRITON_GROUPED_MM"] == "auto"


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("counts", [(16, 0, 32, 16), (0, 0, 0, 0), (64, 64, 64, 64)])
def test_triton_grouped_mm_cuda_parity_and_empty_experts(counts: tuple[int, ...], monkeypatch):
    torch.manual_seed(2)
    num_exp, k, n = len(counts), 128, 256
    m_tot = sum(counts)
    offs = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
    a = (torch.randn(m_tot, k, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    b = (torch.randn(num_exp, k, n, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    b2 = (torch.randn(num_exp, k, n, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    res = (torch.randn(m_tot, n, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    grad_out = torch.randn(m_tot, n, device="cuda", dtype=torch.bfloat16) * 0.1

    out = triton_grouped_mm(a, b, offs=offs)
    out.backward(grad_out)
    ga_t, gb_t = a.grad.clone(), b.grad.clone()

    a_r = a.detach().clone().requires_grad_(True)
    b_r = b.detach().clone().requires_grad_(True)
    ref_slices = []
    start = 0
    for e, c in enumerate(counts):
        if c > 0:
            ref_slices.append(a_r[start : start + c] @ b_r[e])
        start += c
    ref = torch.cat(ref_slices, dim=0) if ref_slices else torch.empty((0, n), device="cuda", dtype=torch.bfloat16)
    if m_tot > 0:
        ref.backward(grad_out)
        ga_r, gb_r = a_r.grad, b_r.grad
    else:
        ga_r = torch.empty_like(a_r)
        gb_r = torch.zeros_like(b_r)

    assert torch.allclose(out.float(), ref.float(), atol=5e-2, rtol=2e-2)
    assert torch.allclose(ga_t.float(), ga_r.float(), atol=5e-2, rtol=2e-2)
    assert torch.allclose(gb_t.float(), gb_r.float(), atol=5e-2, rtol=2e-2)

    # Residual add and dual grouped mm
    a.grad = b.grad = b2.grad = res.grad = None
    out_add = triton_grouped_mm_add(res, a, b, offs=offs)
    out_add.sum().backward()
    assert torch.allclose(out_add.float(), (res + ref).float(), atol=5e-2, rtol=2e-2)

    a.grad = b.grad = b2.grad = None
    dual = triton_dual_grouped_mm(a, b, b2, offs=offs)
    dual.sum().backward()
    assert dual.shape == (m_tot, 2 * n)
    if m_tot == 0:
        assert torch.equal(b.grad, torch.zeros_like(b))
        assert torch.equal(b2.grad, torch.zeros_like(b2))

    # Small rank (LoRA r=8)
    lora_a = torch.randn(num_exp, k, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setenv("HALO_MOE_TRITON_GROUPED_MM", "1")
    h = grouped_mm(a.detach().requires_grad_(True), lora_a, offs=offs)
    h.sum().backward()
    assert h.shape == (m_tot, 8)
    assert torch.isfinite(lora_a.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("family", ["gemma4", "mistral4", "gpt_oss"])
@pytest.mark.parametrize("lora_r", [0, 16])
def test_ep_layers_cuda_parity_and_zero_syncs(family: str, lora_r: int, monkeypatch):
    torch.manual_seed(7)
    num_exp, hidden, inter, top_k, tokens = 4, 128, 128, 2, 32
    lora_spec = ExpertLoraSpec(r=lora_r, alpha=2 * lora_r, dropout=0.0, use_rslora=False) if lora_r else None
    with patch("halo.distributed.expert_parallel.config.supports_grouped_mm", return_value=True):
        cfg = EPConfig(
            ep_size=1,
            stage_world_size=1,
            nvlink_domain_size=1,
            use_grouped_gemm=True,
            expert_lora=lora_spec,
            experts_fsdp_managed=False,
        )
        cfg.finalize_expert_assignment(num_exp)
        if family == "gemma4":
            hf = Gemma4TextExperts(
                Gemma4TextConfig(
                    hidden_size=hidden,
                    moe_intermediate_size=inter,
                    num_experts=num_exp,
                    top_k_experts=top_k,
                    hidden_activation="gelu_pytorch_tanh",
                    num_hidden_layers=1,
                )
            ).to("cuda", torch.bfloat16)
            layer = EPGemma4MoELayer(hf, cfg).to("cuda")
        elif family == "mistral4":
            hf = Mistral4MoE(
                Mistral4Config(
                    hidden_size=hidden,
                    moe_intermediate_size=inter,
                    intermediate_size=inter,
                    n_routed_experts=num_exp,
                    n_shared_experts=1,
                    num_experts_per_tok=top_k,
                    n_group=1,
                    topk_group=1,
                    norm_topk_prob=True,
                    routed_scaling_factor=1.0,
                    hidden_act="silu",
                    num_hidden_layers=1,
                )
            ).to("cuda", torch.bfloat16)
            layer = EPMistral4MoELayer(hf, cfg).to("cuda")
        else:
            hf = GptOssMLP(
                GptOssConfig(
                    hidden_size=hidden,
                    intermediate_size=inter,
                    num_local_experts=num_exp,
                    num_experts_per_tok=top_k,
                    num_hidden_layers=1,
                )
            ).to("cuda", torch.bfloat16)
            layer = EPGptOssMoELayer(hf, cfg).to("cuda")

    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, 0.05)

    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    probs, idx = torch.topk(torch.softmax(torch.randn(tokens, num_exp, device="cuda"), dim=-1), top_k, dim=-1)
    w = (probs / probs.sum(-1, keepdim=True)).detach().requires_grad_(True)
    grad_out = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)

    monkeypatch.setenv("HALO_MOE_POST_ROUTER_FUSION", "0")
    monkeypatch.setenv("HALO_MOE_TRITON_GROUPED_MM", "0")
    out_base = layer._compute_experts_grouped(x, idx, w, torch.bfloat16, recv_counts=None)
    out_base.backward(grad_out)
    gx_base, gw_base = x.grad.clone(), w.grad.clone()

    x.grad = w.grad = None
    for p in layer.parameters():
        p.grad = None

    monkeypatch.setenv("HALO_MOE_POST_ROUTER_FUSION", "1")
    monkeypatch.setenv("HALO_MOE_TRITON_GROUPED_MM", "1")
    # Warmup first, then audit syncs
    out_opt = layer._compute_experts_grouped(x, idx, w, torch.bfloat16, recv_counts=None)
    out_opt.backward(grad_out)
    gx_opt, gw_opt = x.grad.clone(), w.grad.clone()

    assert torch.allclose(out_opt.float(), out_base.float(), atol=5e-2, rtol=3e-2)
    assert torch.allclose(gx_opt.float(), gx_base.float(), atol=5e-2, rtol=3e-2)
    assert torch.allclose(gw_opt.float(), gw_base.float(), atol=5e-2, rtol=3e-2)

    x.grad = w.grad = None
    for p in layer.parameters():
        p.grad = None
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            o = layer._compute_experts_grouped(x, idx, w, torch.bfloat16, recv_counts=None)
            o.backward(grad_out)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    syncs = [m for m in rec if "called a synchronizing CUDA operation" in str(m.message)]
    assert len(syncs) == 0, f"Unexpected CUDA host syncs: {syncs}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
