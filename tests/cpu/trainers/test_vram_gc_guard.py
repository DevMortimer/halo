"""Tests for the dynamic ``mem_get_info`` VRAM OOM-rescue selective GC guard (b4)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import dynamic_gc_guard_enabled
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF
from halo.trainers.vram_gc_guard import (
    DynamicVRAMGCGuard,
    dynamic_gc_checkpointed_count,
    dynamic_gc_policies,
    estimate_layer_activation_bytes,
    select_dynamic_gc_policy,
)

GiB = 1024**3


class _StubDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.proj(x)


class _StubModel(nn.Module):
    def __init__(self, num_layers: int = 30):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=2816,
            num_attention_heads=16,
            head_dim=256,
            global_head_dim=512,
            intermediate_size=11264,
            moe_intermediate_size=704,
            top_k_experts=8,
            vocab_size=262144,
        )
        self.model = SimpleNamespace(layers=nn.ModuleList([_StubDecoderLayer() for _ in range(num_layers)]))
        self.gc_enabled_calls = 0

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs):
        self.gc_enabled_calls += 1
        for layer in self.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)


@pytest.mark.cpu
def test_dynamic_gc_guard_env_toggle(monkeypatch):
    monkeypatch.delenv("HALO_DYNAMIC_GC_GUARD", raising=False)
    assert dynamic_gc_guard_enabled() is True
    monkeypatch.setenv("HALO_DYNAMIC_GC_GUARD", "0")
    assert dynamic_gc_guard_enabled() is False


@pytest.mark.cpu
def test_dynamic_gc_policies_monotonic():
    policies = dynamic_gc_policies(30)
    assert policies[0] == CHECKPOINTING_OFF
    assert policies[-1] == 1
    counts = [dynamic_gc_checkpointed_count(30, k) for k in policies]
    assert counts == sorted(counts)
    assert len(set(counts)) == len(counts)
    assert counts[0] == 0
    assert counts[-1] == 30


@pytest.mark.cpu
def _select(model, rows, seq, *, total_gib, live_gib, grad_gib=0.0, unsharded_gib=0.0):
    layer_bytes, layer_input = estimate_layer_activation_bytes(model, rows, seq, ep_size=2)
    return select_dynamic_gc_policy(
        layer_bytes=layer_bytes,
        live_used_bytes=int(live_gib * GiB),
        pending_opt_bytes=0,
        pending_grad_bytes=int(grad_gib * GiB),
        unsharded_bytes=int(unsharded_gib * GiB),
        layer_input_bytes=layer_input,
        head_bytes=128 * 1024 * 1024,
        total_bytes=int(total_gib * GiB),
    )


@pytest.mark.cpu
def test_select_policy_keeps_gc_off_when_under_the_threshold_and_rescues_long_rows():
    model = _StubModel(num_layers=30)

    # 2048 tokens on a 141 GB H200 with ~80 GiB static: fits comfortably -> GC stays 100% OFF.
    policy_2k, _ = _select(model, 1, 2048, total_gib=140.4, live_gib=80)
    assert policy_2k == CHECKPOINTING_OFF

    # 16384 tokens: past the threshold -> selective GC engages and its prediction fits.
    policy_16k_h200, pred_h200 = _select(model, 1, 16384, total_gib=140.4, live_gib=80)
    assert policy_16k_h200 != CHECKPOINTING_OFF
    assert pred_h200 <= int(140.4 * GiB * 0.92)

    # 80 GB H100 with ~55 GiB static at 16384 tokens -> a tighter policy.
    policy_16k_h100, pred_h100 = _select(model, 1, 16384, total_gib=79.6, live_gib=55)
    assert dynamic_gc_checkpointed_count(30, policy_16k_h100) > dynamic_gc_checkpointed_count(30, policy_16k_h200)
    assert pred_h100 <= int(79.6 * GiB * 0.92)


@pytest.mark.cpu
def test_pending_gradients_count_against_the_budget_only_past_the_activations():
    """Full fine-tuning's gradients are as large as the weights. The backward trades activations for them, so the
    peak holds the larger of the two, never their sum."""
    model = _StubModel(num_layers=30)
    layer_bytes, _ = estimate_layer_activation_bytes(model, 1, 1024, ep_size=2)
    activations = sum(layer_bytes)
    assert activations < 20 * GiB

    _, without = _select(model, 1, 1024, total_gib=140.4, live_gib=75)
    _, small = _select(model, 1, 1024, total_gib=140.4, live_gib=75, grad_gib=5)
    policy, large = _select(model, 1, 1024, total_gib=140.4, live_gib=75, grad_gib=25, unsharded_gib=7)
    assert small == without
    assert large == 100 * GiB
    assert policy == CHECKPOINTING_OFF

    # Past the device with every layer checkpointed: the static state is the bound, and the caller is told its size.
    policy, predicted = _select(model, 1, 1024, total_gib=95.6, live_gib=75, grad_gib=25, unsharded_gib=7)
    assert policy == 1
    assert predicted > 95.6 * GiB


@pytest.mark.cpu
def test_layer_estimate_holds_the_measured_gemma4_widths():
    """Measured on CUDA at Gemma 4 26B-A4B's layer widths with the MoE block off: a sliding layer saves 97.9 kB a
    token and a global one 103 kB. The estimate must cover both and stay within a quarter of them."""

    class _PerLayer(_StubModel):
        def __init__(self):
            super().__init__(num_layers=6)
            sliding = SimpleNamespace(num_attention_heads=16, num_key_value_heads=8, head_dim=256)
            wide = SimpleNamespace(num_attention_heads=16, num_key_value_heads=2, head_dim=512)
            self.config = SimpleNamespace(
                hidden_size=2816,
                intermediate_size=2112,
                vocab_size=262144,
                layer_types=["sliding_attention"] * 5 + ["full_attention"],
                per_layer_config=[sliding] * 5 + [wide],
            )

    layer_bytes, layer_input = estimate_layer_activation_bytes(_PerLayer(), 1, 1024)
    assert layer_input == 1024 * 2816 * 2
    assert 97.9e3 <= layer_bytes[0] / 1024 <= 1.05 * 97.9e3
    assert 103e3 <= layer_bytes[5] / 1024 <= 1.25 * 103e3


@pytest.mark.cpu
def test_guard_keeps_gc_uninstalled_until_vram_exceeds_threshold(monkeypatch):
    model = _StubModel(num_layers=12)
    guard = DynamicVRAMGCGuard(model, ep_size=2)
    fake_device = SimpleNamespace(type="cuda")

    class _FakeTensor:
        def __init__(self, n):
            self._n = n
            self.device = fake_device

            self.shape = (1, n)

    calls = {"mem": 0}
    state = {"free": 100 * GiB, "total": 141 * GiB}

    def fake_mem_get_info(_dev):
        calls["mem"] += 1
        return state["free"], state["total"]

    monkeypatch.setattr(torch.cuda, "mem_get_info", fake_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 0)
    monkeypatch.setattr(
        "halo.trainers.vram_gc_guard.enable_scoped_gradient_checkpointing",
        lambda m, gradient_checkpointing_kwargs=None: m.gradient_checkpointing_enable(gradient_checkpointing_kwargs),
    )

    # Step 0 and Step 1 at 2048 tokens with ample VRAM -> GC stays OFF and never installs.
    assert guard.before_forward({"input_ids": _FakeTensor(2048)}, fused_head_loss=True) == CHECKPOINTING_OFF
    assert guard.before_forward({"input_ids": _FakeTensor(2048)}, fused_head_loss=True) == CHECKPOINTING_OFF
    assert not guard.gc_installed
    assert model.gc_enabled_calls == 0
    assert calls["mem"] == 2

    # Step 2 at same token count -> zero mem_get_info calls!
    assert guard.before_forward({"input_ids": _FakeTensor(2048)}, fused_head_loss=True) == CHECKPOINTING_OFF
    assert calls["mem"] == 2

    # Step 3 spikes to 16384 tokens with tight free VRAM -> installs GC lazily and checkpoints selectively.
    state["free"] = 45 * GiB
    policy = guard.before_forward({"input_ids": _FakeTensor(16384)}, fused_head_loss=True)
    assert policy != CHECKPOINTING_OFF
    assert guard.gc_installed
    assert model.gc_enabled_calls == 1
    assert any(layer.gradient_checkpointing for layer in model.model.layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
