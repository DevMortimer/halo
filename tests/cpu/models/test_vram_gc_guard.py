"""Tests for the dynamic ``mem_get_info`` VRAM OOM-rescue selective GC guard (b4)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import dynamic_gc_guard_enabled
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF
from halo.models.vram_gc_guard import (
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
def test_select_policy_keeps_gc_off_when_under_88pct_and_rescues_h100_and_h200():
    model = _StubModel(num_layers=30)
    per_layer_2k, layer_in_2k = estimate_layer_activation_bytes(model, 2048, ep_size=2)
    per_layer_16k, layer_in_16k = estimate_layer_activation_bytes(model, 16384, ep_size=2)

    # 2048 tokens on 141 GiB H200 with ~80 GiB static: fits comfortably -> GC stays 100% OFF.
    policy_2k, _ = select_dynamic_gc_policy(
        num_layers=30,
        live_used_bytes=80 * GiB,
        pending_opt_bytes=0,
        per_layer_bytes=per_layer_2k,
        layer_input_bytes=layer_in_2k,
        head_bytes=128 * 1024 * 1024,
        total_bytes=141 * GiB,
    )
    assert policy_2k == CHECKPOINTING_OFF

    # 16384 tokens on 141 GiB H200 with ~80 GiB static: exceeds 88% (124 GiB) -> selective GC engages.
    policy_16k_h200, pred_h200 = select_dynamic_gc_policy(
        num_layers=30,
        live_used_bytes=80 * GiB,
        pending_opt_bytes=0,
        per_layer_bytes=per_layer_16k,
        layer_input_bytes=layer_in_16k,
        head_bytes=128 * 1024 * 1024,
        total_bytes=141 * GiB,
    )
    assert policy_16k_h200 != CHECKPOINTING_OFF
    assert pred_h200 <= int(141 * GiB * 0.88)

    # 80 GiB H100 with ~55 GiB static at 16384 tokens -> engages tighter GC to fit under 88% (70.4 GiB).
    policy_16k_h100, pred_h100 = select_dynamic_gc_policy(
        num_layers=30,
        live_used_bytes=55 * GiB,
        pending_opt_bytes=0,
        per_layer_bytes=per_layer_16k,
        layer_input_bytes=layer_in_16k,
        head_bytes=128 * 1024 * 1024,
        total_bytes=80 * GiB,
    )
    assert policy_16k_h100 != CHECKPOINTING_OFF
    assert dynamic_gc_checkpointed_count(30, policy_16k_h100) >= dynamic_gc_checkpointed_count(30, policy_16k_h200)
    assert pred_h100 <= int(80 * GiB * 0.88)


@pytest.mark.cpu
def test_guard_keeps_gc_uninstalled_until_vram_exceeds_threshold(monkeypatch):
    model = _StubModel(num_layers=12)
    guard = DynamicVRAMGCGuard(model, ep_size=2)
    fake_device = SimpleNamespace(type="cuda")

    class _FakeTensor:
        def __init__(self, n):
            self._n = n
            self.device = fake_device

        def numel(self):
            return self._n

    calls = {"mem": 0}
    state = {"free": 100 * GiB, "total": 141 * GiB}

    def fake_mem_get_info(_dev):
        calls["mem"] += 1
        return state["free"], state["total"]

    monkeypatch.setattr(torch.cuda, "mem_get_info", fake_mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _dev: 0)
    monkeypatch.setattr(
        "halo.models.vram_gc_guard.enable_scoped_gradient_checkpointing",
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
