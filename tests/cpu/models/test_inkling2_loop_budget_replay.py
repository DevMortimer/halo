"""Inkling 2 loop training knobs: the router replays first-pass expert indices in a checkpoint recompute, a single rank
under its memory budget skips the recompute, the fused head stays on by default, and the fused kernels keep exact rsqrt."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2TopKRouter

import halo.models.gradient_checkpointing as gc
from halo.env import inkling2_fused_head_enabled, loop_budget_sac_max_alloc_gib
from halo.models.families.inkling2 import _router_forward

GIB = 2**30


def _router() -> Inkling2TopKRouter:
    torch.manual_seed(0)
    router = Inkling2TopKRouter(Inkling2TextConfig(hidden_size=64, n_routed_experts=16, num_experts_per_tok=2))
    nn.init.normal_(router.weight, std=0.2)
    return router


def _hidden() -> torch.Tensor:
    return torch.randn((4, 6, 64), generator=torch.Generator().manual_seed(1))


def _reroute(router: Inkling2TopKRouter) -> None:
    """A bias shift that reorders the top-k, standing in for rounding that reorders a near tie."""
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


@pytest.fixture
def gpu(monkeypatch):
    """A 141 GiB device with ``alloc`` GiB live, as a one-rank run."""
    state = SimpleNamespace(alloc=10.0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=141 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: int(state.alloc * GIB))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    return state


def _checkpointed(inner_calls: list) -> bool:
    """Whether a call through the scoped checkpoint function reached the underlying checkpoint."""

    def inner(function, *args, **kwargs):
        inner_calls.append(1)
        return function(*args, **kwargs)

    out = gc.scoped_checkpoint_func(inner)(lambda x: x + 1, 1)
    assert out == 2
    return bool(inner_calls)


def test_under_budget_runs_the_layer_uncheckpointed(gpu):
    assert not _checkpointed([])
    gpu.alloc = 96.0
    assert _checkpointed([])


def test_budget_leaves_headroom_on_a_small_device(gpu, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=80 * GIB))
    gpu.alloc = 50.0
    assert _checkpointed([])


def test_budget_ceiling_is_configurable(gpu, monkeypatch):
    monkeypatch.setenv("HALO_LOOP_SAC_MAX_ALLOC_GIB", "5")
    assert _checkpointed([])


def test_default_ceiling_scales_with_device_memory(monkeypatch):
    monkeypatch.delenv("HALO_LOOP_SAC_MAX_ALLOC_GIB", raising=False)
    assert loop_budget_sac_max_alloc_gib(80.0) == 62.4
    assert loop_budget_sac_max_alloc_gib(141.0) == 96.0
    monkeypatch.setenv("HALO_LOOP_SAC_MAX_ALLOC_GIB", "5")
    assert loop_budget_sac_max_alloc_gib(141.0) == 5.0


def test_always_checkpoints_when_disabled_multi_rank_or_in_backward(gpu, monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("HALO_INKLING2_LOOP_BUDGET_SAC", "0")
        assert _checkpointed([])
    with monkeypatch.context() as m:
        m.setattr(torch.distributed, "is_initialized", lambda: True)
        m.setattr(torch.distributed, "get_world_size", lambda: 2)
        assert _checkpointed([])
    with monkeypatch.context() as m:
        m.setattr(gc, "in_backward_pass", lambda: True)
        assert _checkpointed([])
    with torch.no_grad():
        assert _checkpointed([])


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
