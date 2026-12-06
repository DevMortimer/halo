"""The chunked fused linear cross-entropy fallback for a Liger without ``chunk_mem_const``, and the dense offline GRPO
dynamic gradient-checkpointing guard."""

import pytest
import torch
import torch.nn as nn
from liger_kernel.transformers.model import loss_utils as liger_loss_utils
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import dynamic_grpo_gc_enabled
from halo.model_loading.liger import cross_entropy as ce
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, plan_layers
from halo.trainers import vram_gc_guard as vg

V, H = 151936, 1024
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture
def no_chunk_knob(monkeypatch):
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: False)


# ---------------------------------------------------------------- part A
def _meta(rows, width, dtype=torch.bfloat16):
    return torch.empty(rows, width, device="meta", dtype=dtype)


@pytest.fixture
def on_gpu(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


def test_fallback_chunks_a_small_batch_up_to_the_cap(no_chunk_knob, on_gpu):
    assert ce._fallback_chunk_rows(_meta(2046, H), _meta(V, H), None, None) == ce.flce_chunk_rows_cap()


@pytest.mark.parametrize(
    "tokens,width,bias,softcap,dtype",
    [
        (16384, 4096, None, None, torch.bfloat16),  # Liger's own chunk already reaches the cap
        (2046, H, torch.empty(V, device="meta"), None, torch.bfloat16),
        (2046, H, None, 30.0, torch.bfloat16),
        (2046, H, None, None, torch.float32),  # the weight is bf16
    ],
)
def test_fallback_leaves_what_it_cannot_score_to_liger(no_chunk_knob, on_gpu, tokens, width, bias, softcap, dtype):
    assert ce._fallback_chunk_rows(_meta(tokens, width, dtype), _meta(V, width), bias, softcap) == 0


def test_fallback_stands_down_for_env_off_and_for_a_liger_with_the_knob(monkeypatch, on_gpu):
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: False)
    monkeypatch.setenv("HALO_EXACT_STEP", "0")
    assert ce._fallback_chunk_rows(_meta(2046, H), _meta(V, H), None, None) == 0
    monkeypatch.delenv("HALO_EXACT_STEP")
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: True)
    assert ce._fallback_chunk_rows(_meta(2046, H), _meta(V, H), None, None) == 0


def test_cap_is_64_rows_up_to_16_gib_and_128_above(monkeypatch):
    class Props:
        def __init__(self, gib):
            self.total_memory = gib * 2**30

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for gib, rows in ((8, 64), (16, 64), (80, 128), (141, 128)):
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i, gib=gib: Props(gib))
        ce.flce_chunk_rows_cap.cache_clear()
        assert ce.flce_chunk_rows_cap() == rows
    ce.flce_chunk_rows_cap.cache_clear()


def _case(device, tokens=700, vocab=8192, width=256, ignore=True):
    torch.manual_seed(0)
    hidden = torch.randn(2, tokens // 2, width, device=device, dtype=torch.bfloat16)
    weight = (torch.randn(vocab, width, device=device) * 0.05).to(torch.bfloat16)
    labels = torch.randint(0, vocab, (2, tokens // 2), device=device)
    if ignore:
        labels[:, :50] = -100
        labels[0, 200:260] = -100
    return hidden, weight, labels


def _run(hidden0, weight0, labels, chunk_rows, shift_labels=None, **kwargs):
    h, w = hidden0.clone().requires_grad_(), weight0.clone().requires_grad_()
    if chunk_rows:
        loss, accuracy = ce._chunked_causal_lm_loss(h, w, labels, shift_labels, chunk_rows, kwargs)
    else:
        result = LigerForCausalLMLoss(
            hidden_states=h,
            lm_head_weight=w,
            labels=labels,
            shift_labels=shift_labels,
            hidden_size=h.shape[-1],
            **kwargs,
        )
        loss, _, accuracy, _ = unpack_cross_entropy_result(result)
    loss.backward()
    return loss.detach().float(), None if accuracy is None else accuracy.detach(), h.grad.float(), w.grad.float()


@cuda
@pytest.mark.parametrize("items", [None, 600])
@pytest.mark.parametrize("use_shift_labels", [False, True])
def test_chunked_fallback_matches_ligers_loss_accuracy_and_grads(items, use_shift_labels):
    hidden, weight, labels = _case("cuda")
    shift = torch.cat([labels[:, 1:], torch.full_like(labels[:, :1], -100)], 1) if use_shift_labels else None
    kwargs = {"return_token_accuracy": True, **({"num_items_in_batch": items} if items else {})}
    stock = _run(hidden, weight, labels, 0, shift, **kwargs)
    chunked = _run(hidden, weight, labels, 64, shift, **kwargs)
    assert chunked[0].item() == pytest.approx(stock[0].item(), rel=1e-5)
    assert float(chunked[1]) == pytest.approx(float(stock[1]), abs=1e-6)
    for a, b in zip(chunked[2:], stock[2:], strict=True):
        assert (a - b).norm() / b.norm() < 5e-3


@cuda
def test_chunked_fallback_handles_a_ragged_last_chunk_and_an_all_ignored_batch():
    hidden, weight, labels = _case("cuda", tokens=130)
    stock, chunked = _run(hidden, weight, labels, 0), _run(hidden, weight, labels, 64)
    assert chunked[0].item() == pytest.approx(stock[0].item(), rel=1e-5)
    loss, _ = ce._chunked_causal_lm_loss(hidden, weight, torch.full_like(labels, -100), None, 64, {})
    assert loss.item() == 0.0


def test_upstream_forward_scores_through_the_chunked_loss_once_patched(monkeypatch):
    monkeypatch.setattr(liger_loss_utils, "F", liger_loss_utils.F)
    ce.patch_upstream_fused_linear_cross_entropy()
    ce.patch_upstream_fused_linear_cross_entropy()
    scored = liger_loss_utils.F.liger_fused_linear_cross_entropy
    assert scored is ce._chunked_fused_linear_cross_entropy
    assert scored.__wrapped__ is ce.liger_fused_linear_cross_entropy
    assert liger_loss_utils.F.liger_layer_norm is not None  # every other name reads through


def test_upstream_scoring_takes_the_chunk_knob_and_keeps_what_it_cannot_chunk(monkeypatch, on_gpu):
    seen = []
    monkeypatch.setattr(ce, "liger_fused_linear_cross_entropy", lambda *a, **k: seen.append(k) or "upstream")
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: True)
    hidden, weight, target = _meta(2046, H), _meta(V, H), torch.empty(2046, dtype=torch.long, device="meta")
    assert ce._chunked_fused_linear_cross_entropy(hidden, weight, target, reduction="sum") == "upstream"
    assert seen[-1]["chunk_mem_const"] > 1
    ce._chunked_fused_linear_cross_entropy(hidden, weight, target, chunk_mem_const=3)
    assert seen[-1]["chunk_mem_const"] == 3
    monkeypatch.setattr(ce, "_flce_takes_chunk_mem_const", lambda: False)
    for kwargs in ({"softcap": 30.0}, {"label_smoothing": 0.1}, {"ignore_index": -1}, {"reduction": "none"}):
        ce._chunked_fused_linear_cross_entropy(hidden, weight, target, **kwargs)
        assert "chunk_mem_const" not in seen[-1]


@cuda
@pytest.mark.parametrize("items", [None, 600])
def test_upstream_forward_loss_takes_the_chunked_path_and_matches_ligers(no_chunk_knob, monkeypatch, items):
    hidden, weight, labels = _case("cuda")
    kwargs = {"return_token_accuracy": True, **({"num_items_in_batch": items} if items else {})}
    stock = _run(hidden, weight, labels, 0, **kwargs)
    monkeypatch.setattr(liger_loss_utils, "F", liger_loss_utils.F)
    ce.patch_upstream_fused_linear_cross_entropy()
    calls = []
    real_apply = ce._ChunkedFusedLinearCrossEntropy.apply
    monkeypatch.setattr(
        ce._ChunkedFusedLinearCrossEntropy, "apply", staticmethod(lambda *a: calls.append(a[3]) or real_apply(*a))
    )
    patched = _run(hidden, weight, labels, 0, **kwargs)
    assert calls == [ce.flce_chunk_rows_cap()]
    assert patched[0].item() == pytest.approx(stock[0].item(), rel=1e-5)
    assert float(patched[1]) == pytest.approx(float(stock[1]), abs=1e-6)
    for a, b in zip(patched[2:], stock[2:], strict=True):
        assert (a - b).norm() / b.norm() < 5e-3


@cuda
def test_fused_head_sum_matches_ligers_with_a_frozen_head(no_chunk_knob, monkeypatch):
    from halo.models.head_transform import HeadTransform

    hidden, weight, labels = _case("cuda")
    head = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
    head.weight.data.copy_(weight)
    rows, targets = hidden.reshape(-1, hidden.shape[-1]), labels.reshape(-1)
    transform = HeadTransform()
    out = {}
    for name, env in (("stock", "0"), ("chunked", "1")):
        monkeypatch.setenv("HALO_EXACT_STEP", env)
        h = rows.clone().requires_grad_()
        loss, predicted = ce.fused_head_ce_sum(head, transform, h, targets, frozen_head=True)
        loss.backward()
        out[name] = (loss.detach(), predicted, h.grad.float())
    assert out["chunked"][0].item() == pytest.approx(out["stock"][0].item(), rel=1e-5)
    assert torch.equal(out["chunked"][1], out["stock"][1])
    assert (out["chunked"][2] - out["stock"][2]).norm() / out["stock"][2].norm() < 5e-3


# ---------------------------------------------------------------- part B
def _tiny_qwen(layers=8, **extra):
    cfg = Qwen3Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        **extra,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def test_dense_without_dropout_is_the_only_guarded_model():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    assert vg.is_dense_and_dropout_free(_tiny_qwen())
    assert not vg.is_dense_and_dropout_free(_tiny_qwen(attention_dropout=0.1))
    moe = Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_experts=4,
            num_experts_per_tok=2,
            head_dim=16,
        )
    )
    assert not vg.is_dense_and_dropout_free(moe)
    model = _tiny_qwen()
    model.model.layers[0].mlp.add_module("drop", nn.Dropout(0.2))
    assert not vg.is_dense_and_dropout_free(model)


def test_env_knob_defaults_on_and_zero_turns_it_off(monkeypatch):
    assert dynamic_grpo_gc_enabled()
    monkeypatch.setenv("HALO_DYNAMIC_GRPO_GC", "0")
    assert not dynamic_grpo_gc_enabled()


def _flags(model):
    return [layer.gradient_checkpointing for layer in plan_layers(model)]


class _Device:
    """``mem_get_info`` / allocator readings of a card with ``free`` bytes of ``total`` free and nothing cached."""

    def __init__(self, monkeypatch, total):
        self.total, self.free, self.reads = total, total, 0
        monkeypatch.setattr(torch.cuda, "mem_get_info", self.mem_get_info)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)

    def mem_get_info(self, _device=None):
        self.reads += 1
        return self.free, self.total


@cuda
def test_guard_relaxes_with_room_keeps_checkpointing_when_tight_and_runs_both_ways(monkeypatch):
    model = _tiny_qwen().cuda()
    ids = torch.zeros(4, 128, dtype=torch.long, device="cuda")
    device = _Device(monkeypatch, 16 * 2**30)
    guard = vg.DynamicVRAMGCGuard(threshold=vg.DENSE_GRPO_GC_THRESHOLD)
    assert guard.before_forward(model, ids, 0) == CHECKPOINTING_OFF and not any(_flags(model))

    # Step 1: the optimizer's state now fills the card, so the same batch no longer fits without checkpointing.
    device.free = int(device.total * 0.05)
    assert guard.before_forward(model, ids, 1) == 1 and all(_flags(model))

    # Between the two, a selective policy checkpoints some layers only.
    guard = vg.DynamicVRAMGCGuard(threshold=vg.DENSE_GRPO_GC_THRESHOLD)
    layer_bytes, layer_input = vg.estimate_layer_activation_bytes(model, 4, 128)
    off_peak = sum(layer_bytes) + vg.FUSED_HEAD_LOGIT_BYTES
    device.total = 1 << 30
    device.free = device.total - int(vg.DENSE_GRPO_GC_THRESHOLD * device.total) + off_peak - sum(layer_bytes[:3])
    policy = guard.before_forward(model, ids, 0)
    assert policy not in (CHECKPOINTING_OFF, 1) and 0 < sum(_flags(model)) < len(_flags(model))


@cuda
def test_guard_reads_memory_again_only_for_a_larger_batch_after_step_one(monkeypatch):
    model = _tiny_qwen().cuda()
    device = _Device(monkeypatch, 16 * 2**30)
    guard = vg.DynamicVRAMGCGuard()
    small, large = (torch.zeros(r, 128, dtype=torch.long, device="cuda") for r in (4, 8))
    for step in range(2):
        guard.before_forward(model, small, step)
    reads = device.reads
    for step in range(2, 6):
        guard.before_forward(model, small, step)
    assert device.reads == reads
    guard.before_forward(model, large, 6)
    assert device.reads == reads + 1


def test_guard_leaves_a_cpu_batch_checkpointed():
    model = _tiny_qwen()
    guard = vg.DynamicVRAMGCGuard()
    assert guard.before_forward(model, torch.zeros(2, 8, dtype=torch.long), 0) == 1 and all(_flags(model))


def _run_args(**overrides):
    from types import SimpleNamespace

    fields = {
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "gradient_checkpointing_plan": "off",
        "torch_compile": False,
    }
    layout = {"pp_size": 1, "ep_size": 1, "is_cp_mode": False, "is_tp_mode": False}
    return SimpleNamespace(**{**fields, **{k: v for k, v in overrides.items() if k in fields}}), SimpleNamespace(
        **{**layout, **{k: v for k, v in overrides.items() if k in layout}}
    )


def test_a_dense_checkpointed_run_gets_the_guard_at_the_dense_budget():
    guard = vg.dense_grpo_guard(_tiny_qwen(), *_run_args(), pipelined=False)
    assert guard is not None and guard._threshold == vg.DENSE_GRPO_GC_THRESHOLD == 0.75


@pytest.mark.parametrize(
    "total_gib,predicted_gib,policy_off",
    [(80, 48, True), (80, 56, True), (141, 56, True), (80, 61, False), (8, 5.9, True), (8, 6.1, False)],
)
def test_dense_budget_drops_full_checkpointing_only_under_three_quarters(total_gib, predicted_gib, policy_off):
    gib = 2**30
    policy, _ = vg.select_dynamic_gc_policy(
        layer_bytes=[gib // 4] * 36,
        live_used_bytes=int((predicted_gib - 9) * gib),
        pending_opt_bytes=0,
        layer_input_bytes=0,
        head_bytes=0,
        total_bytes=int(total_gib * gib),
        threshold=vg.DENSE_GRPO_GC_THRESHOLD,
    )
    assert (policy == CHECKPOINTING_OFF) is policy_off


@pytest.mark.parametrize(
    "overrides",
    [
        {"gradient_checkpointing": False},
        {"gradient_checkpointing_kwargs": {"every_n_layers": 2}},
        {"gradient_checkpointing_kwargs": {"offload": True}},
        {"gradient_checkpointing_plan": "auto"},
        {"torch_compile": True},
        {"pp_size": 2},
        {"ep_size": 2},
        {"is_cp_mode": True},
        {"is_tp_mode": True},
    ],
)
def test_no_guard_where_another_owner_sets_the_policy_or_the_layout_is_unpriced(overrides):
    assert vg.dense_grpo_guard(_tiny_qwen(), *_run_args(**overrides), pipelined=False) is None


def test_no_guard_under_a_pipeline_runner_a_dropout_or_the_env_switch(monkeypatch):
    assert vg.dense_grpo_guard(_tiny_qwen(), *_run_args(), pipelined=True) is None
    assert vg.dense_grpo_guard(_tiny_qwen(attention_dropout=0.1), *_run_args(), pipelined=False) is None
    monkeypatch.setenv("HALO_DYNAMIC_GRPO_GC", "0")
    assert vg.dense_grpo_guard(_tiny_qwen(), *_run_args(), pipelined=False) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
