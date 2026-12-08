"""Compliance gate proving full gradient_checkpointing: true stays active on 100% of decoder layers."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.script_arguments import CommonScriptArguments
from halo.distributed.rank_uniform_env import verify_rank_uniform_env_coverage
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.gradient_checkpointing_plan import plan_layers

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_no_gc_skipping_or_sub_batching_modules_remain():
    removed = (
        ("halo", "trainers", "selective_uncheckpoint.py"),
        ("halo", "trainers", "vram_gc_guard.py"),
        ("halo", "trainers", "loop", "sub_batching.py"),
        ("halo", "kernels", "triton_grouped_mm.py"),
    )
    for parts in removed:
        assert not REPO_ROOT.joinpath(*parts).exists(), f"Removed module still exists: {parts[-1]}"


def test_gradient_checkpointing_plan_defaults_to_off():
    assert CommonScriptArguments().gradient_checkpointing_plan == "off"


def test_full_gradient_checkpointing_stays_active_on_every_layer():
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
    calls: list[int] = []

    def _inner(fn, *args, **kwargs):
        calls.append(1)
        return fn(*args, **kwargs)

    wrapped = scoped_checkpoint_func(_inner)
    x = torch.randn(2, 4, requires_grad=True)
    y = wrapped(lambda t: t * 2.0, x)
    assert calls == [1] and torch.allclose(y, x * 2.0)


def test_rank_uniform_env_self_check_passes():
    assert verify_rank_uniform_env_coverage() == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
