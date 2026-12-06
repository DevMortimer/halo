"""Unit and CUDA numerical parity tests for the Mistral 4 GPU optimization pilot."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F
from transformers import Mistral4Config
from transformers.models.mistral4 import modeling_mistral4 as m4

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.env import env_pinned
from halo.kernels.mistral4_fused import (
    can_fuse_softmax_topk,
    fused_mistral4_mla_rope_scale,
    fused_softmax_topk_routing,
)
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def _tiny_mistral4_config(*, attn_impl: str = "sdpa") -> Mistral4Config:
    cfg = Mistral4Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        rope_interleave=True,
        rope_parameters={
            "rope_type": "yarn",
            "factor": 4.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "rope_theta": 10000.0,
            "original_max_position_embeddings": 8,
            "llama_4_scaling_beta": 0.1,
        },
        max_position_embeddings=256,
    )
    cfg._attn_implementation = attn_impl
    return cfg


def _tiny_ep_config(num_experts: int) -> EPConfig:
    ep_cfg = EPConfig(
        ep_size=1,
        stage_world_size=1,
        nvlink_domain_size=1,
        fp32_router=True,
        fp32_experts=False,
        use_grouped_gemm=False,
        experts_fsdp_managed=False,
    )
    ep_cfg.finalize_expert_assignment(num_experts)
    return ep_cfg


def test_ep_mistral4_router_logits_bypasses_discarded_topk_pass():
    """EPMistral4MoELayer._router_logits runs a bare linear projection when no hooks are attached."""
    torch.manual_seed(11)
    cfg = _tiny_mistral4_config()
    orig = m4.Mistral4MoE(cfg)
    layer = EPMistral4MoELayer(orig, _tiny_ep_config(cfg.n_routed_experts))

    called = {"count": 0}
    orig_gate_fwd = layer.gate.forward

    def _spy(x):
        called["count"] += 1
        return orig_gate_fwd(x)

    layer.gate.forward = _spy  # instance spy: bypass must not call Mistral4TopkRouter.forward
    x = torch.randn(13, cfg.hidden_size)
    fast_logits = layer._router_logits(x)
    assert called["count"] == 0

    ref_logits = orig_gate_fwd(x.float())[0]
    assert torch.allclose(fast_logits, ref_logits, atol=1e-6, rtol=1e-6)

    # Attaching a forward hook must route through gate.forward so hooks still fire.
    hook_hits = {"count": 0}
    handle = layer.gate.register_forward_hook(
        lambda _m, _i, _o: hook_hits.__setitem__("count", hook_hits["count"] + 1)
    )
    try:
        hooked_logits = layer._router_logits(x)
    finally:
        handle.remove()
    assert called["count"] == 1
    assert hook_hits["count"] == 1
    assert torch.allclose(hooked_logits, ref_logits, atol=1e-6, rtol=1e-6)


def test_offline_grpo_packed_chunked_logps_matches_serial_rows_on_mistral4():
    """Packed varlen chunked scoring collapses B serial forwards into 1 with exact log-prob and grad parity."""
    torch.manual_seed(23)
    cfg = _tiny_mistral4_config(attn_impl="sdpa")
    model = m4.Mistral4ForCausalLM(cfg).train()

    # Arbitrary non-power-of-two prompt + completion spans across 4 rows, crossing orig_max_pe=8.
    prompt_lens = [5, 9, 4, 11]
    comp_lens = [8, 12, 5, 6]
    max_p = max(prompt_lens)
    max_c = max(comp_lens)
    bsz = len(prompt_lens)
    pad_id = 0

    input_ids = torch.full((bsz, max_p + max_c), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_p + max_c), dtype=torch.long)
    g = torch.Generator().manual_seed(77)
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        input_ids[i, max_p - pl : max_p] = torch.randint(4, cfg.vocab_size, (pl,), generator=g)
        attention_mask[i, max_p - pl : max_p] = 1
        input_ids[i, max_p : max_p + cl] = torch.randint(4, cfg.vocab_size, (cl,), generator=g)
        attention_mask[i, max_p : max_p + cl] = 1

    # Minimal OfflineGRPOTrainer harness exercising _get_per_token_logps directly.
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m)
    trainer.parallelism_config = types.SimpleNamespace(is_cp_mode=False)
    trainer._pp_runner = None
    trainer._use_chunked_grpo_logprobs = True
    trainer.temperature = 1.0
    trainer._armed_completion_term = None
    trainer._armed_candidate_ids = None
    trainer._armed_row_spans = None
    trainer._given_row_spans = None
    trainer._packs_microbatches = False
    trainer._output_embeddings = None
    trainer.model = model
    trainer.args = types.SimpleNamespace(per_device_train_batch_size=bsz, per_device_eval_batch_size=bsz)

    backbone_calls = {"count": 0}
    orig_backbone_fwd = model.model.forward

    def _counting_fwd(*args, **kwargs):
        backbone_calls["count"] += 1
        return orig_backbone_fwd(*args, **kwargs)

    model.model.forward = _counting_fwd

    with env_pinned("HALO_OFFLINE_GRPO_PACK_MICROBATCH", "0"):
        serial_logps = trainer._get_per_token_logps(model, input_ids, attention_mask, max_c)
    serial_calls = backbone_calls["count"]
    comp_mask = attention_mask[:, max_p:].float()
    serial_loss = -(serial_logps * comp_mask).sum() / comp_mask.sum()
    serial_loss.backward()
    serial_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    backbone_calls["count"] = 0
    with env_pinned("HALO_OFFLINE_GRPO_PACK_MICROBATCH", "1"):
        packed_logps = trainer._get_per_token_logps(model, input_ids, attention_mask, max_c)
    packed_calls = backbone_calls["count"]
    packed_loss = -(packed_logps * comp_mask).sum() / comp_mask.sum()
    packed_loss.backward()

    assert serial_calls == bsz
    assert packed_calls == 1
    assert torch.allclose(packed_logps, serial_logps, atol=1e-5, rtol=1e-5)
    assert abs(packed_loss.item() - serial_loss.item()) / max(abs(serial_loss.item()), 1e-8) < 1e-5

    flat_ref = torch.cat([serial_grads[n].reshape(-1) for n in serial_grads])
    flat_got = torch.cat([p.grad.detach().reshape(-1) for n, p in model.named_parameters() if n in serial_grads])
    cos = F.cosine_similarity(flat_ref.unsqueeze(0), flat_got.unsqueeze(0)).item()
    assert cos > 0.99999


def _eager_softmax_topk(logits, bias, top_k, norm_topk_prob, scale, eps=1e-20):
    scores = logits.float().softmax(dim=-1)
    sel = scores + bias.float() if bias is not None else scores
    idx = torch.topk(sel, k=top_k, dim=-1, sorted=True).indices
    w = scores.gather(1, idx)
    if norm_topk_prob:
        w = w / (w.sum(dim=-1, keepdim=True) + eps)
    return idx, w * scale


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
@pytest.mark.parametrize("num_tokens", [1, 13, 137, 1021])
@pytest.mark.parametrize("num_experts", [128, 100])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_cuda_fused_softmax_topk_parity(num_tokens, num_experts, use_bias, norm_topk_prob):
    torch.manual_seed(101)
    logits_ref = torch.randn(num_tokens, num_experts, device="cuda", dtype=torch.float32, requires_grad=True)
    logits_tri = logits_ref.detach().clone().requires_grad_(True)
    bias = torch.randn(num_experts, device="cuda", dtype=torch.float32) * 0.05 if use_bias else None
    grad_w = torch.randn(num_tokens, 4, device="cuda", dtype=torch.float32)

    assert can_fuse_softmax_topk(logits_tri, 4)
    ref_idx, ref_w = _eager_softmax_topk(logits_ref, bias, 4, norm_topk_prob, 2.5)
    tri_idx, tri_w = fused_softmax_topk_routing(
        logits_tri, bias, top_k=4, norm_topk_prob=norm_topk_prob, routed_scaling_factor=2.5
    )

    assert torch.equal(tri_idx, ref_idx)
    assert torch.allclose(tri_w, ref_w, atol=1e-5, rtol=1e-5)

    (ref_w * grad_w).sum().backward()
    (tri_w * grad_w).sum().backward()
    cos = F.cosine_similarity(logits_ref.grad.reshape(1, -1), logits_tri.grad.reshape(1, -1)).item()
    assert cos > 0.99999
    assert (logits_ref.grad - logits_tri.grad).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
@pytest.mark.parametrize("seq_len", [7, 33, 137])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_fused_mla_rope_scale_parity(seq_len, dtype):
    torch.manual_seed(202)
    bsz, heads, d_nope, d_rope = 2, 16, 64, 64
    beta, orig_max_pe = 0.1, 16

    q_raw = torch.randn(bsz, seq_len, heads, d_nope + d_rope, device="cuda", dtype=dtype)
    q_ref_in = q_raw.clone().requires_grad_(True)
    q_tri_in = q_raw.clone().requires_grad_(True)
    k_raw = torch.randn(bsz, 1, seq_len, d_rope, device="cuda", dtype=dtype)
    k_ref_in = k_raw.clone().requires_grad_(True)
    k_tri_in = k_raw.clone().requires_grad_(True)

    angles = torch.randn(bsz, seq_len, d_rope // 2, device="cuda", dtype=torch.float32)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(dtype)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(dtype)
    pos = torch.arange(seq_len, device="cuda", dtype=torch.long).unsqueeze(0).expand(bsz, -1).contiguous()

    q_ref_t = q_ref_in.transpose(1, 2)
    q_pass, q_rot = torch.split(q_ref_t, [d_nope, d_rope], dim=-1)
    q_rot_ref, k_rot_ref = m4.apply_rotary_pos_emb_interleave(q_rot, k_ref_in, cos, sin)
    q_out_ref = torch.cat((q_pass, q_rot_ref), dim=-1) * m4.get_llama_4_attn_scale(pos, beta, orig_max_pe).to(dtype)

    q_out_tri, k_rot_tri = fused_mistral4_mla_rope_scale(
        q_tri_in.transpose(1, 2),
        k_tri_in,
        cos,
        sin,
        pos,
        qk_nope_head_dim=d_nope,
        qk_rope_head_dim=d_rope,
        beta=beta,
        orig_max_pe=orig_max_pe,
    )

    gq = torch.randn_like(q_out_ref)
    gk = torch.randn_like(k_rot_ref)
    (q_out_ref * gq).sum().add((k_rot_ref * gk).sum()).backward()
    (q_out_tri * gq).sum().add((k_rot_tri * gk).sum()).backward()

    q_cos = F.cosine_similarity(q_out_ref.float().reshape(1, -1), q_out_tri.float().reshape(1, -1)).item()
    k_cos = F.cosine_similarity(k_rot_ref.float().reshape(1, -1), k_rot_tri.float().reshape(1, -1)).item()
    dq_cos = F.cosine_similarity(q_ref_in.grad.float().reshape(1, -1), q_tri_in.grad.float().reshape(1, -1)).item()
    dk_cos = F.cosine_similarity(k_ref_in.grad.float().reshape(1, -1), k_tri_in.grad.float().reshape(1, -1)).item()
    assert min(q_cos, k_cos, dq_cos, dk_cos) > 0.9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for end-to-end Mistral4 parity")
def test_cuda_end_to_end_mistral4_sft_loss_and_grad_parity():
    """End-to-end Mistral4ForCausalLM forward+backward loss diff < 0.2% and grad cos > 0.9995 on CUDA."""
    torch.manual_seed(303)
    cfg = _tiny_mistral4_config(attn_impl="sdpa")
    apply_liger_kernel(cfg)
    base_model = m4.Mistral4ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)
    opt_model = m4.Mistral4ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16)
    opt_model.load_state_dict(base_model.state_dict())

    ep_cfg = _tiny_ep_config(cfg.n_routed_experts)
    for layer in base_model.model.layers:
        layer.mlp = EPMistral4MoELayer(layer.mlp, ep_cfg)
    for layer in opt_model.model.layers:
        layer.mlp = EPMistral4MoELayer(layer.mlp, ep_cfg)

    ids = torch.randint(4, cfg.vocab_size, (2, 37), device="cuda")
    labels = ids.clone()

    with env_pinned("HALO_MISTRAL4_FUSED_MLA_ROPE", "0"), env_pinned("HALO_MISTRAL4_FUSED_ROUTER", "0"):
        base_loss = base_model(input_ids=ids, labels=labels, use_cache=False).loss
        base_loss.backward()

    with env_pinned("HALO_MISTRAL4_FUSED_MLA_ROPE", "1"), env_pinned("HALO_MISTRAL4_FUSED_ROUTER", "1"):
        opt_loss = opt_model(input_ids=ids, labels=labels, use_cache=False).loss
        opt_loss.backward()

    rel_loss_diff = abs(opt_loss.item() - base_loss.item()) / max(abs(base_loss.item()), 1e-8)
    assert rel_loss_diff < 0.002

    base_emb_grad = base_model.model.embed_tokens.weight.grad.float().reshape(1, -1)
    opt_emb_grad = opt_model.model.embed_tokens.weight.grad.float().reshape(1, -1)
    assert F.cosine_similarity(base_emb_grad, opt_emb_grad).item() > 0.9995


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for packed varlen SDPA parity")
def test_cuda_packed_mistral4_varlen_sdpa_parity():
    """Packed CUDA offline-GRPO scoring passes cu_seq_lens_q and runs per-doc causal SDPA with exact parity."""
    torch.manual_seed(404)
    cfg = _tiny_mistral4_config(attn_impl="sdpa")
    apply_liger_kernel(cfg)
    model = m4.Mistral4ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).train()

    prompt_lens = [5, 9, 4, 11]
    comp_lens = [8, 12, 5, 6]
    max_p, max_c, bsz = max(prompt_lens), max(comp_lens), len(prompt_lens)
    input_ids = torch.zeros((bsz, max_p + max_c), dtype=torch.long, device="cuda")
    attention_mask = torch.zeros((bsz, max_p + max_c), dtype=torch.long, device="cuda")
    g = torch.Generator().manual_seed(88)
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        input_ids[i, max_p - pl : max_p] = torch.randint(4, cfg.vocab_size, (pl,), generator=g).cuda()
        attention_mask[i, max_p - pl : max_p] = 1
        input_ids[i, max_p : max_p + cl] = torch.randint(4, cfg.vocab_size, (cl,), generator=g).cuda()
        attention_mask[i, max_p : max_p + cl] = 1

    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m)
    trainer.parallelism_config = types.SimpleNamespace(is_cp_mode=False)
    trainer._pp_runner = None
    trainer._use_chunked_grpo_logprobs = True
    trainer.temperature = 1.0
    trainer._armed_completion_term = None
    trainer._armed_candidate_ids = None
    trainer._armed_row_spans = None
    trainer._given_row_spans = None
    trainer._packs_microbatches = False
    trainer._output_embeddings = None
    trainer.model = model
    trainer.args = types.SimpleNamespace(per_device_train_batch_size=bsz, per_device_eval_batch_size=bsz)

    seen_cu = []
    orig_fwd = model.model.forward

    def spy_fwd(*args, **kwargs):
        seen_cu.append(kwargs.get("cu_seq_lens_q"))
        return orig_fwd(*args, **kwargs)

    model.model.forward = spy_fwd
    comp_mask = attention_mask[:, max_p:].float()

    with env_pinned("HALO_OFFLINE_GRPO_PACK_MICROBATCH", "0"):
        serial_logps = trainer._get_per_token_logps(model, input_ids, attention_mask, max_c)
    serial_loss = -(serial_logps * comp_mask).sum() / comp_mask.sum()
    serial_loss.backward()
    serial_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    seen_cu.clear()
    with env_pinned("HALO_OFFLINE_GRPO_PACK_MICROBATCH", "1"):
        packed_logps = trainer._get_per_token_logps(model, input_ids, attention_mask, max_c)
    packed_loss = -(packed_logps * comp_mask).sum() / comp_mask.sum()
    packed_loss.backward()

    assert len(seen_cu) == 1 and seen_cu[0] is not None and hasattr(seen_cu[0], "_halo_doc_bounds")
    assert abs(packed_loss.item() - serial_loss.item()) / max(abs(serial_loss.item()), 1e-8) < 1e-5
    flat_ref = torch.cat([serial_grads[n].float().reshape(-1) for n in serial_grads])
    flat_got = torch.cat([p.grad.detach().float().reshape(-1) for n, p in model.named_parameters() if n in serial_grads])
    assert F.cosine_similarity(flat_ref.unsqueeze(0), flat_got.unsqueeze(0)).item() > 0.9999


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
