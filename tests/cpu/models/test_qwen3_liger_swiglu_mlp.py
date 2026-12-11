"""Liger's SwiGLU replaces ``Qwen3MLP`` in the modeling module with a class that holds no ``act_fn``, so the fused
SiLU*mul patch wraps that class: it leaves such an MLP to its own forward."""

from __future__ import annotations

import pytest
import torch
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from liger_kernel.transformers import LigerSwiGLUMLP
from liger_kernel.transformers import swiglu as liger_swiglu
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models.families import qwen3 as qwen3_family
from tests.common.fake_cuda import CudaLike

HIDDEN = 32


@pytest.fixture
def liger_qwen3(monkeypatch) -> Qwen3ForCausalLM:
    """A tiny Qwen3 built after ``apply_liger_kernel_to_qwen3(swiglu=True)``'s class swap and the fused MLP patch.
    Liger's Triton SiLU*mul needs a GPU, so its plain product stands in."""
    monkeypatch.setattr(liger_swiglu, "_swiglu_dispatch", lambda gate, up: torch.nn.functional.silu(gate) * up)
    monkeypatch.setattr(LigerSwiGLUMLP, "forward", LigerSwiGLUMLP.forward)
    monkeypatch.setattr(qwen3_modeling, "Qwen3MLP", LigerSwiGLUMLP)
    qwen3_family._patch_qwen3_mlp()
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(config).train()


def test_a_liger_mlp_keeps_its_own_forward_under_the_fused_patch(liger_qwen3):
    mlp = liger_qwen3.model.layers[0].mlp
    assert type(mlp) is LigerSwiGLUMLP and not hasattr(mlp, "act_fn")
    x = torch.randn(2, 4, HIDDEN)
    expected = mlp.down_proj(torch.nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    # The fused branch is CUDA-only: a CPU tensor reporting is_cuda reaches its activation check.
    out = mlp(x.as_subclass(CudaLike))
    assert torch.equal(out.as_subclass(torch.Tensor), expected)
    out.sum().backward()
    assert mlp.gate_proj.weight.grad.abs().sum() > 0


def test_a_liger_patched_qwen3_runs_forward_and_backward(liger_qwen3):
    ids = torch.randint(0, 128, (2, 16), generator=torch.Generator().manual_seed(0))
    loss = liger_qwen3(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss
    loss.backward()
    assert torch.isfinite(loss)
    for layer in liger_qwen3.model.layers:
        grad = layer.mlp.down_proj.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
