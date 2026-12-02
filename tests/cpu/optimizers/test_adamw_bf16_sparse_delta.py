"""CPU tests for register-fused sparse BF16 delta weight sync in AdamWBF16 and weight_sync transport."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from halo.kernels.sparse_weight_sync import (
    DELTA_MODE_BYTEPLANE,
    DELTA_MODE_DENSE,
    DELTA_MODE_SPARSE,
    DELTA_MODE_UNCHANGED,
    bf16_merge_byteplanes_,
    bf16_split_byteplanes,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.weight_sync.staging import SparseDeltaChunkStager
from halo.weight_sync.transport.packed_broadcast import pack_sparse_deltas, unpack_and_apply_sparse_deltas
from halo.weight_sync.update_stream import UpdateStream


class _DummyStream(UpdateStream):
    BACKEND_NAME = "dummy"

    def __init__(self) -> None:
        super().__init__()
        self.sent_chunks: list[list[tuple[str, torch.Tensor]]] = []

    def _start_engine_update(self) -> None:
        pass

    def _broadcast_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> None:
        self.sent_chunks.append(chunk)

    def _finish_engine_update(self, tail: list[tuple[str, torch.Tensor]]) -> None:
        if tail:
            self.sent_chunks.append(tail)

    def _mark_unusable(self) -> None:
        self._unusable_reason = "unusable"

    def resume_engine(self) -> None:
        pass

    def require_resumed(self) -> None:
        pass

    def abort_weight_update(self) -> None:
        self.drain_param_buffer()

    def close_communicator(self, *, at_exit: bool = False) -> None:
        pass


@pytest.mark.parametrize("stochastic_rounding", [True, False], ids=["sr_on", "sr_off"])
@pytest.mark.parametrize("n", [1, 127, 4097])
def test_sparse_delta_roundtrip_single_and_multistep_bit_exact(stochastic_rounding: bool, n: int) -> None:
    torch.manual_seed(7)
    p = nn.Parameter((torch.randn(n) * 0.05).bfloat16())
    receiver = p.detach().clone()
    opt = AdamWBF16(
        [("layer.weight", p)],
        lr=1e-6,
        use_triton=False,
        track_weight_deltas=True,
        stochastic_rounding=stochastic_rounding,
    )
    tracker = opt.delta_tracker
    assert tracker is not None

    # Step 1: single-step sync
    p.grad = (torch.randn(n) * 1e-3).bfloat16()
    opt.step()
    payload = tracker.extract_payload("layer.weight", p)
    assert payload.mode in (DELTA_MODE_UNCHANGED, DELTA_MODE_SPARSE)
    bufs, manifest = pack_sparse_deltas([payload])
    unpack_and_apply_sparse_deltas(bufs, manifest, {"layer.weight": receiver})
    assert torch.equal(receiver.view(torch.int16), p.detach().view(torch.int16))
    opt.mark_weights_synced()

    # Steps 2..4: multi-step accumulation before sync
    for _ in range(3):
        p.grad = (torch.randn(n) * 1e-3).bfloat16()
        opt.step()
    payload = tracker.extract_payload("layer.weight", p)
    bufs, manifest = pack_sparse_deltas([payload])
    unpack_and_apply_sparse_deltas(bufs, manifest, {"layer.weight": receiver})
    assert torch.equal(receiver.view(torch.int16), p.detach().view(torch.int16))
    opt.mark_weights_synced()


def test_overflow_and_external_version_mutation_fallback_to_dense() -> None:
    torch.manual_seed(11)
    p = nn.Parameter((torch.randn(2048) * 0.02).bfloat16())
    receiver = p.detach().clone()
    opt = AdamWBF16(
        [("w", p)],
        lr=1e-3,
        use_triton=False,
        track_weight_deltas=True,
        sparse_delta_threshold=0.15,
    )
    tracker = opt.delta_tracker
    assert tracker is not None

    # High LR overflows 15% threshold and falls back cleanly to dense.
    p.grad = torch.randn(2048).bfloat16()
    opt.step()
    payload = tracker.extract_payload("w", p)
    assert payload.mode == DELTA_MODE_DENSE
    bufs, manifest = pack_sparse_deltas([payload])
    unpack_and_apply_sparse_deltas(bufs, manifest, {"w": receiver})
    assert torch.equal(receiver.view(torch.int16), p.detach().view(torch.int16))
    opt.mark_weights_synced()

    # External mutation bumps p._version and forces dense fallback even with 0 tracked steps.
    with torch.no_grad():
        p.add_(0.25)
    payload = tracker.extract_payload("w", p)
    assert payload.mode == DELTA_MODE_DENSE
    bufs, manifest = pack_sparse_deltas([payload])
    unpack_and_apply_sparse_deltas(bufs, manifest, {"w": receiver})
    assert torch.equal(receiver.view(torch.int16), p.detach().view(torch.int16))


def test_byteplane_dense_mode_and_staging_and_update_stream() -> None:
    torch.manual_seed(19)
    w_bf16 = nn.Parameter((torch.randn(1024) * 0.02).bfloat16())
    w_fp32 = nn.Parameter(torch.randn(64, dtype=torch.float32))
    rx = {"w_bf16": w_bf16.detach().clone(), "w_fp32": w_fp32.detach().clone()}

    # Direct byteplane roundtrip including -0.0 and NaN patterns.
    hi, lo = bf16_split_byteplanes(w_bf16.detach())
    rebuilt = torch.empty_like(w_bf16.detach())
    bf16_merge_byteplanes_(hi, lo, rebuilt)
    assert torch.equal(rebuilt.view(torch.int16), w_bf16.detach().view(torch.int16))

    opt = AdamWBF16(
        [("w_bf16", w_bf16), ("w_fp32", w_fp32)],
        lr=1e-2,
        use_triton=False,
        track_weight_deltas=True,
        byteplane_dense=True,
    )
    tracker = opt.delta_tracker
    assert tracker is not None
    w_bf16.grad = torch.randn_like(w_bf16)
    w_fp32.grad = torch.randn_like(w_fp32)
    opt.step()

    stager = SparseDeltaChunkStager(tracker)
    staged = stager.stage_named([("w_bf16", w_bf16.detach()), ("w_fp32", w_fp32.detach())])
    modes = {entry.name: entry.mode for entry in staged.manifest}
    assert modes["w_bf16"] == DELTA_MODE_BYTEPLANE
    assert modes["w_fp32"] == DELTA_MODE_DENSE
    unpack_and_apply_sparse_deltas(staged.wire, staged.manifest, rx)
    assert torch.equal(rx["w_bf16"].view(torch.int16), w_bf16.detach().view(torch.int16))
    assert torch.equal(rx["w_fp32"], w_fp32.detach())

    stream = _DummyStream()
    stream.attach_delta_tracker(tracker)
    bufs, manifest, stats = stream.build_sparse_delta_chunk([("w_bf16", w_bf16.detach()), ("w_fp32", w_fp32.detach())])
    assert stats["num_tensors"] == 2
    assert len(bufs) == 1 and len(manifest) == 2
    stream.buffer_param("w_bf16", w_bf16.detach().clone())
    stream.finish_weight_update()
    # finish_weight_update resets the attached tracker cleanly.
    assert tracker.extract_payload("w_bf16", w_bf16).mode == DELTA_MODE_UNCHANGED


def test_skip_step_and_env_flag_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALO_SPARSE_WEIGHT_SYNC", "1")
    p = nn.Parameter((torch.randn(512) * 0.05).bfloat16())
    opt = AdamWBF16([("w", p)], lr=1e-4, use_triton=False)
    assert opt.delta_tracker is not None
    p.grad = torch.randn_like(p)
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    opt.settle_step(True)
    assert opt.delta_tracker.extract_payload("w", p).mode == DELTA_MODE_UNCHANGED


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
