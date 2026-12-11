"""The adaptive checkpointing guard: what a measured shape relaxes, what a larger shape and a short prediction take
back, that every rank lands on one policy, and that a relaxed step's loss and gradients equal full checkpointing's on
each model family the reference rows train, a looped model staying fully checkpointed."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.loops import is_looped
from halo.trainers import vram_gc_guard
from halo.trainers.vram_gc_guard import VRAMGCGuard, adaptive_checkpointing, batch_shape, build_vram_gc_guard
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, TinyFamily, tiny_family_model

GIB = 2**30
LAYERS = 8
# The text decoders of the reference rows' model families beside dense Qwen3.
FAMILIES = {
    "muse_glimmer": TINY_DENSE_FAMILIES["muse_glimmer"],
    "nemotron_h": TINY_MOE_FAMILIES["nemotron_h"],
    "gemma4": TINY_MOE_FAMILIES["gemma4_text"],
    "mistral4": TINY_MOE_FAMILIES["mistral4"],
    "gpt_oss": TINY_MOE_FAMILIES["gpt_oss"],
    "inkling2": TINY_MOE_FAMILIES["inkling2_text"],
}


class FakeMemory:
    """Allocator readings a test sets: every ``allocated`` read grows by ``per_layer``, so a recompute's delta is
    ``per_layer``, and the peaks are ``peak``."""

    def __init__(self, per_layer: int = 0, peak: int = GIB):
        self.per_layer, self.peak, self._allocated = per_layer, peak, 0

    def _next_allocated(self) -> int:
        self._allocated += self.per_layer
        return self._allocated

    def reader(self) -> MemoryReader:
        return MemoryReader(self._next_allocated, lambda: self.peak, lambda: self.peak, lambda: None, lambda: 0)


def tiny_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    model = Qwen3ForCausalLM(config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()


def batch(rows: int, width: int, seed: int = 0) -> dict[str, torch.Tensor]:
    ids = torch.randint(0, 128, (rows, width), generator=torch.Generator().manual_seed(seed))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}


def family_model(family: TinyFamily):
    torch.manual_seed(0)
    model = tiny_family_model(family, overrides={"hidden_size": 64, "num_hidden_layers": 4})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()


def family_batch(seed: int) -> dict:
    """Ids clear of the tiny configs' special tokens, and ``use_cache`` off as the trainers pass it: a Nemotron-H
    Mamba block that builds a cache takes another code path, whose gradients differ in the last float32 bit."""
    ids = torch.randint(3, 100, (2, 16), generator=torch.Generator().manual_seed(seed))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids, "use_cache": False}


def assert_same_gradients(model, reference) -> None:
    compared = 0
    for (name, parameter), (_, expected) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert (parameter.grad is None) == (expected.grad is None), name
        if expected.grad is not None:
            assert torch.equal(parameter.grad, expected.grad), name
            compared += 1
    assert compared


class StubTrainer:
    """What ``build_vram_gc_guard`` reads off a trainer, for a plain single-stage text run."""

    SYNCS_TO_EXTERNAL_GENERATOR = False

    def __init__(self):
        self.args = SimpleNamespace(
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            torch_compile=False,
            auto_find_batch_size=False,
        )
        self.parallelism_config = SimpleNamespace(pp_size=1, ep_group_size=1)
        self.callback_handler = SimpleNamespace(callbacks=[])
        self.state = SimpleNamespace(global_step=0)


def flags(model) -> list[bool]:
    return [layer.gradient_checkpointing for layer in plan_layers(model)]


def run_micro_step(guard: VRAMGCGuard | None, model, inputs, global_step: int) -> tuple[float, list[bool]]:
    """One forward and backward; the loss and the layer flags the forward ran under."""
    model.zero_grad()
    if guard is None:
        loss = model(**inputs).loss
        loss.backward()
        return loss.item(), flags(model)
    with guard.micro_step(inputs, global_step):
        during = flags(model)
        loss = model(**inputs).loss
        loss.backward()
    return loss.item(), during


def test_batch_shape_reads_text_rows_and_rejects_other_payloads():
    assert batch_shape(batch(2, 16)) == (2, 16)
    grpo = {"prompt_input_ids": torch.zeros(3, 8, dtype=torch.long), "completion_input_ids": torch.zeros(3, 24)}
    assert batch_shape(grpo) == (3, 32)
    assert batch_shape({**batch(2, 16), "pixel_values": torch.zeros(2, 3, 4, 4)}) == (0, 0)
    assert batch_shape({"labels": torch.zeros(2, 16, dtype=torch.long)}) == (0, 0)


def test_first_optimizer_step_is_never_measured_and_a_measured_shape_relaxes():
    model = tiny_model()
    guard = VRAMGCGuard(model, 1, total_device_bytes=8 * GIB, reader=FakeMemory(per_layer=1024).reader())
    assert run_micro_step(guard, model, batch(2, 16), 0)[1] == [True] * LAYERS
    assert guard.plans == []
    assert run_micro_step(guard, model, batch(2, 16), 1)[1] == [True] * LAYERS
    assert guard.plans == [(2, 16, 0)]
    assert run_micro_step(guard, model, batch(2, 16), 2)[1] == [False] * LAYERS


def test_a_relaxed_step_matches_full_checkpointing_exactly():
    relaxed, reference = tiny_model(), tiny_model()
    guard = VRAMGCGuard(relaxed, 1, total_device_bytes=8 * GIB, reader=FakeMemory(per_layer=1024).reader())
    for step in range(4):
        inputs = batch(2, 16, seed=step)
        loss, during = run_micro_step(guard, relaxed, inputs, step)
        reference_loss, reference_flags = run_micro_step(None, reference, inputs, step)
        assert loss == reference_loss
        assert reference_flags == [True] * LAYERS
        assert_same_gradients(relaxed, reference)
    assert during == [False] * LAYERS


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_each_reference_family_relaxes_to_the_same_loss_and_gradients(name):
    relaxed, reference = family_model(FAMILIES[name]), family_model(FAMILIES[name])
    layers = len(plan_layers(relaxed))
    assert layers >= 4 and not is_looped(relaxed.config)
    guard = VRAMGCGuard(relaxed, 1, total_device_bytes=8 * GIB, reader=FakeMemory(per_layer=1024).reader())
    for step in range(4):
        inputs = family_batch(step)
        loss, during = run_micro_step(guard, relaxed, inputs, step)
        reference_loss, reference_flags = run_micro_step(None, reference, inputs, step)
        # Step 0 is the first optimizer step and step 1 the measured one; from step 2 no layer is checkpointed.
        assert during == [step < 2] * layers
        assert reference_flags == [True] * layers
        assert loss == reference_loss
        assert_same_gradients(relaxed, reference)
    assert guard.plans == [(2, 16, 0)] and not guard.locked


def test_a_looped_model_stays_fully_checkpointed(monkeypatch):
    looped = family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    layers = len(plan_layers(looped))
    assert layers and is_looped(looped.config)
    # The builder asks for a CUDA model before its refusal rules: a CPU parameter reports one.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.nn.Parameter, "is_cuda", True, raising=False)
    assert isinstance(build_vram_gc_guard(StubTrainer(), family_model(FAMILIES["inkling2"])), VRAMGCGuard)
    trainer = StubTrainer()
    for step in range(4):
        trainer.state.global_step = step
        with adaptive_checkpointing(trainer, looped, family_batch(step)):
            assert flags(looped) == [True] * layers
    assert trainer._vram_gc_guard is None


def test_a_prediction_past_the_budget_keeps_layers_checkpointed():
    model = tiny_model()
    # 6.0 GiB fully checkpointed against 0.82 * 8 = 6.56 GiB: at 1 GiB a layer no layer can go unchecked.
    memory = FakeMemory(per_layer=GIB, peak=6 * GIB)
    guard = VRAMGCGuard(model, 1, total_device_bytes=8 * GIB, reader=memory.reader())
    run_micro_step(guard, model, batch(2, 16), 1)
    assert guard.plans == [(2, 16, len(guard.policies) - 1)]
    assert run_micro_step(guard, model, batch(2, 16), 2)[1] == [True] * LAYERS
    # 0.04 GiB a layer: 8 unchecked layers would reach 6.32 GiB and fit.
    memory.per_layer = GIB // 25
    run_micro_step(guard, model, batch(4, 16), 3)
    assert guard.plans[-1] == (4, 16, 0)


def test_a_larger_shape_runs_fully_checkpointed_until_measured():
    model = tiny_model()
    memory = FakeMemory(per_layer=1024)
    guard = VRAMGCGuard(model, 1, total_device_bytes=8 * GIB, reader=memory.reader())
    run_micro_step(guard, model, batch(2, 16), 1)
    assert run_micro_step(guard, model, batch(2, 16), 2)[1] == [False] * LAYERS
    # The jump to four times the tokens: its own step is the fully checkpointed one, and it is tight.
    memory.per_layer, memory.peak = GIB, 6 * GIB
    assert run_micro_step(guard, model, batch(2, 64), 3)[1] == [True] * LAYERS
    assert run_micro_step(guard, model, batch(2, 64), 4)[1] == [True] * LAYERS
    # Back down: the small shape keeps the plan measured for it, and a shape between the two takes the larger one's.
    assert run_micro_step(guard, model, batch(2, 8), 5)[1] == [False] * LAYERS
    assert run_micro_step(guard, model, batch(2, 32), 6)[1] == [True] * LAYERS
    assert run_micro_step(guard, model, batch(4, 8), 7)[1] == [True] * LAYERS
    assert [plan[:2] for plan in guard.plans] == [(2, 16), (2, 64), (4, 8)]


def test_a_crossed_peak_locks_full_checkpointing_for_good():
    model = tiny_model()
    memory = FakeMemory(per_layer=1024)
    guard = VRAMGCGuard(model, 1, total_device_bytes=8 * GIB, reader=memory.reader())
    run_micro_step(guard, model, batch(2, 16), 1)
    memory.peak = int(0.9 * 8 * GIB)
    assert run_micro_step(guard, model, batch(2, 16), 2)[1] == [False] * LAYERS
    memory.peak = GIB
    for step in (3, 4):
        assert run_micro_step(guard, model, batch(2, 16), step)[1] == [True] * LAYERS
    assert guard.locked


def test_a_batch_that_is_not_text_rows_locks():
    model = tiny_model()
    guard = VRAMGCGuard(model, 1, total_device_bytes=8 * GIB, reader=FakeMemory(per_layer=1024).reader())
    run_micro_step(guard, model, batch(2, 16), 1)
    with guard.micro_step({"pixel_values": torch.zeros(1, 3, 4, 4)}, 2):
        assert flags(model) == [True] * LAYERS
    assert guard.locked


class TwoRankWorld:
    """``rank_max`` for two threads standing in for two ranks: a call waits for the peer's matching call, so a rank
    that issues a collective its peer does not breaks the barrier within the time limit instead of hanging."""

    def __init__(self):
        self._barrier = threading.Barrier(2, timeout=20)
        self._rank = threading.local()
        self._values: dict[int, list[int]] = {}

    def join(self, rank: int) -> None:
        self._rank.index = rank

    def rank_max(self, values: list[int], group=None) -> list[int]:
        self._values[self._rank.index] = list(values)
        self._barrier.wait()
        reduced = [max(pair) for pair in zip(self._values[0], self._values[1], strict=True)]
        self._barrier.wait()
        return reduced


def test_two_ranks_with_different_batches_and_memory_apply_one_policy(monkeypatch):
    world = TwoRankWorld()
    monkeypatch.setattr(vram_gc_guard, "rank_max", world.rank_max)
    monkeypatch.setattr(plan_callback, "rank_max", world.rank_max)
    # Rank 0 has room for every layer unchecked; rank 1 is tight, sees wider rows and crosses the latch at step 4.
    memories = [FakeMemory(per_layer=1024), FakeMemory(per_layer=GIB // 10, peak=6 * GIB)]
    widths = [[16, 16, 16, 64, 16, 16], [16, 24, 16, 16, 16, 16]]
    seen: list[list[list[bool]]] = [[], []]
    guards: list[VRAMGCGuard | None] = [None, None]
    errors: list[BaseException] = []

    def rank(index: int) -> None:
        try:
            world.join(index)
            model = tiny_model()
            guard = guards[index] = VRAMGCGuard(
                model, 1, total_device_bytes=(8 + index) * GIB, reader=memories[index].reader()
            )
            for step, width in enumerate(widths[index]):
                if index == 1 and step == 4:
                    memories[1].peak = int(0.95 * 9 * GIB)
                seen[index].append(run_micro_step(guard, model, batch(2, width, seed=step), step)[1])
        except BaseException as error:  # noqa: BLE001
            errors.append(error)
            world._barrier.abort()

    threads = [threading.Thread(target=rank, args=(index,)) for index in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors and not any(thread.is_alive() for thread in threads)
    assert seen[0] == seen[1]
    assert guards[0].plans == guards[1].plans
    # Shapes are the world's widest and the first policy is the tight rank's (every 3rd layer); the second prices the
    # tight rank's 16-wide reading at 64 wide, four times its bytes, so every layer stays checkpointed. Its crossed
    # peak then locks both ranks.
    assert guards[0].plans == [(2, 24, 3), (2, 64, len(guards[0].policies) - 1)]
    assert seen[0][5] == [True] * LAYERS and guards[0].locked and guards[1].locked


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
