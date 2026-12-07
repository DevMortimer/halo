#!/usr/bin/env python
"""Multi-tensor AdamWBF16 capability gating, HALO_ADAMW_FUSED_STEP toggle, SR index caching, and
single-rank deferred gradient clipping."""

import types

import pytest
import torch
import torch.nn as nn

from halo.env import env_pinned
from halo.optimizers.adamw_bf16 import (
    _MAX_TENSORS_PER_LAUNCH,
    _MULTI_TENSOR_LAUNCH_CAPABILITIES,
    AdamWBF16,
    _active_tensors_per_launch,
    _tensors_per_launch,
)
from halo.optimizers.stochastic_rounding import sr_param_index
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient


@pytest.fixture
def fake_capability(monkeypatch):
    _tensors_per_launch.cache_clear()

    def _set(major_minor: tuple[int, int]) -> None:
        _tensors_per_launch.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: major_minor)

    yield _set
    _tensors_per_launch.cache_clear()


@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0)])
def test_multi_tensor_enabled_on_ampere_through_blackwell_and_toggleable(fake_capability, cap):
    fake_capability(cap)
    assert cap in _MULTI_TENSOR_LAUNCH_CAPABILITIES
    with env_pinned("HALO_ADAMW_FUSED_STEP", "1"):
        assert _active_tensors_per_launch(torch.device("cuda", 0)) == _MAX_TENSORS_PER_LAUNCH
    with env_pinned("HALO_ADAMW_FUSED_STEP", "0"):
        assert _active_tensors_per_launch(torch.device("cuda", 0)) == 1


def test_sr_param_index_cache_preserves_state_dict_keys():
    p = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p)
    opt = AdamWBF16([("layer.0.weight", p)], lr=1e-3, use_triton=False)
    opt.step()
    assert set(opt.state[p].keys()) == {"step", "exp_avg", "exp_avg_sq"}
    assert sr_param_index("layer.0.weight") == sr_param_index("layer.0.weight")


class _StubDeferredClipTrainer(GradientClippingMixin):
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.base_calls = 0

        def _base_clip(parameters, max_norm, norm_type=2):
            self.base_calls += 1
            return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type)

        self.accelerator = types.SimpleNamespace(clip_grad_norm_=_base_clip)


def test_deferred_local_clip_hands_scale_to_adamw_bf16_without_mutating_grads(monkeypatch):
    monkeypatch.setattr("halo.trainers.parallelism.grad_clipping.current_device", lambda: torch.device("cpu"))
    params = [nn.Parameter(torch.randn(32, dtype=torch.bfloat16)) for _ in range(3)]
    for p in params:
        p.grad = torch.full_like(p, 2.0)
    orig_grads = [p.grad.clone() for p in params]
    opt = AdamWBF16([(f"w{i}", p) for i, p in enumerate(params)], lr=1e-3, use_triton=False)
    trainer = _StubDeferredClipTrainer(opt)
    trainer._install_deferred_local_clip()

    with env_pinned("HALO_ADAMW_FUSED_STEP", "1"):
        total_norm = trainer.accelerator.clip_grad_norm_(params, max_norm=1.0, norm_type=2)

    assert trainer.base_calls == 0
    assert opt._grad_scale is not None
    expected_norm = torch.linalg.vector_norm(torch.stack([g.float().norm() for g in orig_grads]))
    assert torch.allclose(total_norm, expected_norm, atol=1e-5, rtol=1e-5)
    assert torch.allclose(opt._grad_scale, clip_coefficient(1.0, expected_norm), atol=1e-6, rtol=1e-6)
    for p, orig in zip(params, orig_grads, strict=True):
        assert torch.equal(p.grad, orig)


def test_deferred_local_clip_falls_back_when_disabled_or_other_optimizer(monkeypatch):
    monkeypatch.setattr("halo.trainers.parallelism.grad_clipping.current_device", lambda: torch.device("cpu"))
    params = [nn.Parameter(torch.randn(16, dtype=torch.float32))]
    params[0].grad = torch.full_like(params[0], 3.0)
    opt = AdamWBF16([("w0", params[0])], lr=1e-3, use_triton=False)
    trainer = _StubDeferredClipTrainer(opt)
    trainer._install_deferred_local_clip()

    with env_pinned("HALO_ADAMW_FUSED_STEP", "0"):
        trainer.accelerator.clip_grad_norm_(params, max_norm=1.0, norm_type=2)
    assert trainer.base_calls == 1
    assert opt._grad_scale is None

    # Non-deferring optimizer always falls back even with HALO_ADAMW_FUSED_STEP=1.
    stock_opt = torch.optim.SGD(params, lr=1e-3)
    trainer2 = _StubDeferredClipTrainer(stock_opt)
    trainer2._install_deferred_local_clip()
    params[0].grad = torch.full_like(params[0], 3.0)
    with env_pinned("HALO_ADAMW_FUSED_STEP", "1"):
        trainer2.accelerator.clip_grad_norm_(params, max_norm=1.0, norm_type=2)
    assert trainer2.base_calls == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
