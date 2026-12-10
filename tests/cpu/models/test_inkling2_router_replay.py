"""Inkling 2 full-GC training invariants: router replay in recompute, fused head default, exact rsqrt."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2TopKRouter

import halo.models.gradient_checkpointing as gc
from halo.env import inkling2_fused_head_enabled
from halo.models.families.inkling2 import _router_forward


def _router() -> Inkling2TopKRouter:
    torch.manual_seed(0)
    router = Inkling2TopKRouter(Inkling2TextConfig(hidden_size=64, n_routed_experts=16, num_experts_per_tok=2))
    nn.init.normal_(router.weight, std=0.2)
    return router


def _hidden() -> torch.Tensor:
    return torch.randn((4, 6, 64), generator=torch.Generator().manual_seed(1))


def _reroute(router: Inkling2TopKRouter) -> None:
    router.e_score_correction_bias.data = torch.randn(16, generator=torch.Generator().manual_seed(9)) * 5


def test_recompute_replays_first_pass_expert_indices():
    router, hidden = _router(), _hidden()
    scope = gc.RecomputeScope()
    with scope:
        first = _router_forward(router, hidden)[2]
    _reroute(router)
    with scope:
        replayed = _router_forward(router, hidden)[2]
    assert torch.equal(replayed, first)
    assert not torch.equal(_router_forward(router, hidden)[2], first)


def test_replay_off_reranks_in_the_recompute(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_ROUTER_REPLAY", "0")
    router, hidden = _router(), _hidden()
    scope = gc.RecomputeScope()
    with scope:
        first = _router_forward(router, hidden)[2]
    _reroute(router)
    with scope:
        assert not torch.equal(_router_forward(router, hidden)[2], first)


def test_scoped_checkpoint_never_skips_recompute(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(total_memory=141 * 2**30))
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda _: 1 * 2**30)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: False)
    calls: list[int] = []
    def inner(fn, *args, **kwargs):
        calls.append(1)
        return fn(*args, **kwargs)
    out = gc.scoped_checkpoint_func(inner)(lambda x: x + 1, 1)
    assert out == 2 and calls == [1]


def test_fused_head_is_on_unless_disabled(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FUSED_HEAD", raising=False)
    assert inkling2_fused_head_enabled()
    monkeypatch.setenv("HALO_INKLING2_FUSED_HEAD", "0")
    assert not inkling2_fused_head_enabled()


def test_fused_kernels_use_exact_reciprocal_sqrt():
    source = (Path(__file__).parents[3] / "halo/kernels/inkling2_fused.py").read_text()
    assert "tl.rsqrt(" not in source
    assert "1.0 / tl.sqrt_rn(" not in source
    assert source.count("tl.div_rn(1.0, tl.sqrt_rn(") == 3

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
