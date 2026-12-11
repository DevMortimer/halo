"""The plan field stays off by default and the checkpoint function itself never skips; the guard that moves layer flags is covered in test_vram_gc_guard.py."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.script_arguments import CommonScriptArguments
from halo.distributed import rank_uniform_env
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import plan_layers


def test_gradient_checkpointing_plan_defaults_to_off():
    assert CommonScriptArguments().gradient_checkpointing_plan == "off"


def test_full_gradient_checkpointing_stays_active_on_every_layer(monkeypatch):
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = plan_layers(model)
    assert len(layers) == 4
    assert all(bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers)

    # Even on single-rank CUDA with plenty of free VRAM, scoped_checkpoint_func must never skip checkpointing.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=141 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 1 * 2**30)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    calls: list[int] = []

    def _inner(fn, *args, **kwargs):
        calls.append(1)
        return fn(*args, **kwargs)

    wrapped = scoped_checkpoint_func(_inner)
    x = torch.randn(2, 4, requires_grad=True)
    y = wrapped(lambda t: t * 2.0, x)
    assert calls == [1] and torch.allclose(y, x * 2.0)


def test_rank_uniform_env_self_check_passes():
    if hasattr(rank_uniform_env, "verify_rank_uniform_env_coverage"):
        assert rank_uniform_env.verify_rank_uniform_env_coverage() == []
    else:
        assert isinstance(rank_uniform_env.rank_uniform_settings(), dict)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
