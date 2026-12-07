"""Unit tests for worst-case-guarded selective activation uncheckpointing."""

from __future__ import annotations

import datetime
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models.gradient_checkpointing_plan import plan_layers
from halo.trainers import selective_uncheckpoint as su
from tests.common.gloo import run_gloo_ranks

PG_TIMEOUT = datetime.timedelta(seconds=10)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _tiny_qwen(num_layers: int = 4, **overrides) -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        **overrides,
    )
    model = Qwen3ForCausalLM(cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _flags(model) -> list[bool]:
    return [bool(layer.gradient_checkpointing) for layer in plan_layers(model)]


def _run_args(**overrides):
    fields = {
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "gradient_checkpointing_plan": "off",
        "torch_compile": False,
        "per_device_train_batch_size": 2,
        "max_length": 512,
    }
    layout = {"pp_size": 1, "ep_size": 1, "is_cp_mode": False, "is_tp_mode": False}
    return (
        SimpleNamespace(**{**fields, **{k: v for k, v in overrides.items() if k in fields}}),
        SimpleNamespace(**{**layout, **{k: v for k, v in overrides.items() if k in layout}}),
    )


class _FakeDevice:
    def __init__(self, monkeypatch, total: int, free: int | None = None):
        self.total = total
        self.free = total if free is None else free
        self.reads = 0
        monkeypatch.setattr(torch.cuda, "mem_get_info", self.mem_get_info)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)

    def mem_get_info(self, _device=None):
        self.reads += 1
        return self.free, self.total


def test_select_uncheckpointed_suffix_respects_20pct_headroom():
    gib = 2**30
    total = 10 * gib
    layer_bytes = [gib // 2] * 8
    # 80% budget = 8.0 GiB. With 5.0 GiB live, 3.0 GiB remains: 6 layers (3.0 GiB) fit, 2 layers stay checkpointed.
    ckpt, predicted = su.select_uncheckpointed_suffix(
        layer_bytes=layer_bytes,
        live_used_bytes=5 * gib,
        pending_opt_bytes=0,
        pending_grad_bytes=0,
        unsharded_bytes=0,
        layer_input_bytes=0,
        head_bytes=0,
        total_bytes=total,
        threshold=su.SELECTIVE_UNCHECKPOINT_THRESHOLD,
    )
    assert ckpt == 2
    assert predicted <= int(total * 0.80)


def test_resolve_worst_case_shape_handles_sft_and_grpo():
    model = _tiny_qwen()
    sft_args = SimpleNamespace(per_device_train_batch_size=4, max_length=1024)
    assert su.resolve_worst_case_shape(model, sft_args, 2, 128) == (4, 1024)

    grpo_args = SimpleNamespace(per_device_train_batch_size=2, max_prompt_length=512, max_completion_length=1024)
    assert su.resolve_worst_case_shape(model, grpo_args, 2, 256) == (2, 1536)

    # Clamped to max_position_embeddings=2048.
    big_args = SimpleNamespace(per_device_train_batch_size=2, max_length=8192)
    assert su.resolve_worst_case_shape(model, big_args, 2, 128) == (2, 2048)


@pytest.mark.parametrize(
    "overrides",
    [
        {"gradient_checkpointing": False},
        {"gradient_checkpointing_kwargs": {"every_n_layers": 2}},
        {"gradient_checkpointing_kwargs": {"offload": True}},
        {"gradient_checkpointing_plan": "auto"},
        {"torch_compile": True},
        {"pp_size": 2},
        {"is_cp_mode": True},
        {"is_tp_mode": True},
    ],
)
def test_builder_defers_to_explicit_owners_and_unpriced_layouts(overrides):
    assert su.build_selective_uncheckpoint_guard(_tiny_qwen(), *_run_args(**overrides), pipelined=False) is None


def test_builder_respects_env_switch_dropout_and_plan_callback(monkeypatch):
    args, layout = _run_args()
    assert su.build_selective_uncheckpoint_guard(_tiny_qwen(), args, layout, pipelined=False) is not None
    assert su.build_selective_uncheckpoint_guard(_tiny_qwen(), args, layout, pipelined=True) is None
    assert (
        su.build_selective_uncheckpoint_guard(_tiny_qwen(attention_dropout=0.1), args, layout, pipelined=False) is None
    )

    plan_cb = type("GradientCheckpointingPlanCallback", (), {})()
    assert (
        su.build_selective_uncheckpoint_guard(_tiny_qwen(), args, layout, pipelined=False, callbacks=[plan_cb]) is None
    )

    monkeypatch.setenv("HALO_SELECTIVE_UNCHECKPOINT", "0")
    assert su.build_selective_uncheckpoint_guard(_tiny_qwen(), args, layout, pipelined=False) is None


def test_guard_leaves_cpu_batches_checkpointed_and_reverts_cleanly():
    model = _tiny_qwen(num_layers=4)
    guard = su.SelectiveUncheckpointGuard(args=_run_args()[0], enable_synthetic_probe=False)
    assert guard.before_forward(model, {"input_ids": torch.zeros(2, 16, dtype=torch.long)}, 0) == 0
    assert all(_flags(model))

    # Simulate partial uncheckpointing then OOM fallback.
    layers = plan_layers(model)
    for layer in layers:
        layer.gradient_checkpointing = False
    guard.num_layers = len(layers)
    guard.checkpointed_count = 0
    assert guard.can_revert_on_oom()
    guard.revert_to_full_checkpointing(model, step=7)
    assert not guard.can_revert_on_oom()
    assert guard.reverted_on_oom
    assert guard.checkpointed_count == 4
    assert all(_flags(model))


@cuda
def test_cuda_synthetic_probe_uncheckpoints_suffix_with_zero_steady_state_reads(monkeypatch):
    model = _tiny_qwen(num_layers=4).to(device="cuda", dtype=torch.bfloat16)
    args, _ = _run_args(per_device_train_batch_size=2, max_length=256)
    device = _FakeDevice(monkeypatch, total=16 * 2**30, free=15 * 2**30)
    guard = su.SelectiveUncheckpointGuard(args=args, enable_synthetic_probe=True)

    short_batch = {"input_ids": torch.ones(2, 64, dtype=torch.long, device="cuda")}
    assert guard.before_forward(model, short_batch, 0) == 0
    assert guard.probe_source == "synthetic_probe"
    assert not any(_flags(model))

    # Step 1 verifies post-optimizer memory once, then steps 2..10 make zero mem_get_info calls even on max_length.
    assert guard.before_forward(model, short_batch, 1) == 0
    reads_after_step1 = device.reads
    long_batch = {"input_ids": torch.ones(2, 256, dtype=torch.long, device="cuda")}
    for step in range(2, 11):
        assert guard.before_forward(model, long_batch, step) == 0
    assert device.reads == reads_after_step1


@cuda
def test_cuda_tight_vram_checkpoints_prefix_and_keeps_suffix_unchecked(monkeypatch):
    model = _tiny_qwen(num_layers=4).to(device="cuda", dtype=torch.bfloat16)
    args, _ = _run_args(per_device_train_batch_size=2, max_length=128)
    guard = su.SelectiveUncheckpointGuard(args=args, enable_synthetic_probe=False)
    anal_layers, anal_input = su.estimate_layer_activation_bytes(model, 2, 128)
    safe_layers = [int(v * su._ANALYTICAL_FALLBACK_MARGIN) for v in anal_layers]
    opt_b = su.estimate_pending_optimizer_bytes(model)
    grad_b = su.estimate_pending_gradient_bytes(model)
    total = 2 * 2**30
    budget = int(total * su.SELECTIVE_UNCHECKPOINT_THRESHOLD)
    # Leave room for head + 2 uncheckpointed suffix layers + 2 checkpointed boundaries, not 3 layers.
    target_live = (
        budget - opt_b - grad_b - su.SELECTIVE_FUSED_HEAD_BYTES - sum(safe_layers[2:]) - 2 * anal_input - 1024
    )
    _FakeDevice(monkeypatch, total=total, free=max(0, total - target_live))

    ckpt = guard.before_forward(model, {"input_ids": torch.ones(2, 128, dtype=torch.long, device="cuda")}, 0)
    assert ckpt == 2
    assert _flags(model) == [True, True, False, False]


class _FakeCudaDevice:
    type = "cuda"


def _multirank_selective_worker(rank, result_dir, mode):
    """Real 2-rank Gloo worker testing default-off, opt-in synchronized probing, and single-rank probe failure."""
    gib = 2**30
    total = 16 * gib
    if mode == "default_off":
        os.environ.pop("HALO_SELECTIVE_UNCHECKPOINT_MULTIRANK", None)
    else:
        os.environ["HALO_SELECTIVE_UNCHECKPOINT_MULTIRANK"] = "1"

    model = _tiny_qwen(num_layers=4)
    args, layout = _run_args(per_device_train_batch_size=2, max_length=128)
    builder_guard = su.build_selective_uncheckpoint_guard(model, args, layout, pipelined=False)

    reduce = dist.all_reduce

    def counting_all_reduce(*a, **kw):
        counting_all_reduce.count += 1
        return reduce(*a, **kw)

    counting_all_reduce.count = 0
    dist.all_reduce = counting_all_reduce

    su.SelectiveUncheckpointGuard._extract_batch_shape = staticmethod(
        lambda _inp: (2, 64 if rank == 0 else 128, _FakeCudaDevice())
    )
    torch.cuda.mem_get_info = lambda _d=None: (15 * gib if rank == 0 else 11 * gib, total)
    torch.cuda.memory_reserved = lambda _d=None: 0
    torch.cuda.memory_allocated = lambda _d=None: 0

    def fake_probe(_model, layers, worst_rows, worst_seq, _device):
        if mode == "probe_fail" and rank == 1:
            return "oom", None, 0
        # Rank 1 measures a much larger per-layer activation footprint (2 GiB vs 0.25 GiB).
        per_layer = [2 * gib if rank == 1 else gib // 4 for _ in layers]
        return "ok", per_layer, 0

    su._probe_worst_case_layer_bytes = fake_probe
    guard = su.SelectiveUncheckpointGuard(args=args, ep_size=2, enable_synthetic_probe=True)
    batch = {"input_ids": torch.ones(2, 64, dtype=torch.long)}

    ckpt0 = guard.before_forward(model, batch, 0)
    ckpt1 = guard.before_forward(model, batch, 1)
    syncs_after_step1 = counting_all_reduce.count
    steady_ckpts = [guard.before_forward(model, batch, step) for step in range(2, 6)]
    steady_syncs = counting_all_reduce.count - syncs_after_step1

    out = {
        "builder_is_none": builder_guard is None,
        "probe_source": guard.probe_source,
        "ckpt0": ckpt0,
        "ckpt1": ckpt1,
        "steady_ckpts": steady_ckpts,
        "flags": _flags(model),
        "syncs_after_step1": syncs_after_step1,
        "steady_syncs": steady_syncs,
        "probed_shape": list(guard._probed_shape),
    }
    with open(f"{result_dir}/{rank}.json", "w") as fh:
        json.dump(out, fh)


def test_multirank_default_keeps_full_checkpointing_and_zero_collectives(tmp_path):
    run_gloo_ranks(_multirank_selective_worker, 2, str(tmp_path), "default_off", pg_timeout=PG_TIMEOUT)
    r0, r1 = [json.loads((tmp_path / f"{r}.json").read_text()) for r in range(2)]
    for res in (r0, r1):
        assert res["builder_is_none"] is True
        assert res["probe_source"] == "multirank_disabled"
        assert res["ckpt0"] == 4
        assert res["ckpt1"] == 4
        assert res["steady_ckpts"] == [4, 4, 4, 4]
        assert res["flags"] == [True, True, True, True]
        assert res["syncs_after_step1"] == 0
        assert res["steady_syncs"] == 0


def test_multirank_opt_in_probing_synchronizes_max_bytes_and_zero_steady_syncs(tmp_path):
    run_gloo_ranks(_multirank_selective_worker, 2, str(tmp_path), "opt_in", pg_timeout=PG_TIMEOUT)
    r0, r1 = [json.loads((tmp_path / f"{r}.json").read_text()) for r in range(2)]
    assert r0["builder_is_none"] is False and r1["builder_is_none"] is False
    assert r0["probe_source"] == r1["probe_source"] == "multirank_synthetic_probe"
    assert r0["probed_shape"] == r1["probed_shape"] == [2, 128]
    # Rank 1 has 5 GiB live + 2 GiB/layer under 12.8 GiB budget -> at most 3 layers uncheckpointed -> ckpt >= 1.
    assert r0["ckpt0"] == r1["ckpt0"] >= 1
    assert r0["ckpt1"] == r1["ckpt1"] == r0["ckpt0"]
    assert r0["flags"] == r1["flags"]
    assert r0["steady_syncs"] == 0 and r1["steady_syncs"] == 0


def test_multirank_opt_in_single_rank_probe_failure_forces_full_checkpointing_everywhere(tmp_path):
    run_gloo_ranks(_multirank_selective_worker, 2, str(tmp_path), "probe_fail", pg_timeout=PG_TIMEOUT)
    r0, r1 = [json.loads((tmp_path / f"{r}.json").read_text()) for r in range(2)]
    assert r0["probe_source"] == r1["probe_source"] == "multirank_probe_failed"
    assert r0["ckpt0"] == r1["ckpt0"] == 4
    assert r0["flags"] == r1["flags"] == [True, True, True, True]
    assert r0["steady_syncs"] == 0 and r1["steady_syncs"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
