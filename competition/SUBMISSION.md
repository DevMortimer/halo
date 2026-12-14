# Submission: `opt-nemotron-gpu-ssd-pilot` (`opt-nemotron`)

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `nemotron-3.5-lightning-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-nemotron-gpu-ssd-pilot`
- Full historical receipts and ablations: `competition/DETAILS.md`

**Headline result:** On 16 pinned CPUs, `nemotron-3.5-lightning-data-processing-cpu16` achieves **88.4542x** (`88.45x`) over base (`3,694.5` to `326,797.4 rows/s`, 3 interleaved repeats, `verdict.pass: true`, head `e9ed2d48a3b1`), reducing median cold launch-to-exit wall time from `51.1 s` to `24.3 s`. Stacked on the same branch is a dedicated GPU training-loop kernel suite for Nemotron 3.5 Lightning's hybrid Mamba-2 SSM + MoE architecture.

## What changed and why

The CPU data-preparation engine (Hastega v12) and shared trainer helpers (`AdamWBF16`, `vram_gc_guard.py`) are shared across our optimization tracks and credited once; what is specific to `opt-nemotron` is Nemotron-3.5-Lightning's byte-level BPE tokenizer and measured `326,797.4 rows/s` CPU rate together with a Nemotron-H Mamba-2 GPU kernel stack:

1. **Fused 4-stage Triton Mamba-2 SSD chunk scan (`halo/kernels/mamba2_ssd.py`, `halo/models/families/nemotron_h.py`, `HALO_MAMBA2_TRITON`):** Replaces the eager FP32 einsum `_grouped_chunk_scan` with a fused forward and backward state-space duality scan supporting native document masking without materializing dense cross-chunk intermediates.
2. **IEEE-754 gated group RMSNorm and fused ReLU2 (`halo/kernels/nemotron_fused.py`, `HALO_NEMOTRON_GATED_NORM_TRITON`, `HALO_NEMOTRON_RELU2_TRITON`):** Fuses Nemotron's gated group normalization using IEEE-754 round-to-nearest reciprocal square root alongside a fused squared-ReLU kernel for MoE/MLP blocks.
3. **Multi-tensor `AdamWBF16` and adaptive activation checkpointing (`halo/optimizers/adamw_bf16.py`, `halo/trainers/vram_gc_guard.py`):** Extends the 256-tensor fused AdamW launch from B200/B300 to Hopper (SM90) and workstation Blackwell (SM120). Every row YAML keeps `gradient_checkpointing: true` and `gradient_checkpointing_plan` defaults to `off`; `vram_gc_guard.py` applies adaptive activation checkpointing within measured device headroom (82% target ceiling, 88% hard fallback across ranks, zero sub-batching).
4. **Hastega v12 native C++17 CPU data preparation (`halo/data/preprocessed/native_engine.cpp`, `HALO_FAST_TEXT_NATIVE`):** Decodes single-row-group Snappy Parquet in parallel, executes byte-level BPE tokenization and exact Best-Fit Decreasing packing in C++17 SIMD, enforces Linux cgroup v2 `cpu.max` CFS quotas, and hands `list<int32>` Arrow IPC shards zero-copy to PyArrow.

## Result

Main result (`benchmarks/result.json`, identical to `benchmarks/hastega_cpu_result.json`): `nemotron-3.5-lightning-data-processing-cpu16` on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class), 16 map workers pinned to CPUs 0-15, cold run of the full sample per launch, 3 interleaved repeats per side after one discarded warm-up per side, base `db5cca3f2f52`, head `e9ed2d48a3b1` (2,411-line revision 11 native engine; branch tip stacks the 2,477-line Hastega v12 engine adding the Linux cgroup v2 `cpu.max` quota reader). All checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) passed on every repeat.

| Point | Base (rows/s) | Head (rows/s) | Speedup | Median Launch-to-Exit (Base / Head) |
| --- | ---: | ---: | ---: | ---: |
| Whole pinned sample (FineWeb-Edu) | 3,694.5 | 326,797.4 | **88.4542x** | 51.1 s / 24.3 s (-26.8 s) |

**Full-benchmark token-ID parity:** With `scripts/benchmarks/reference` unmodified (`kit_modified: false`, `tokenizer_backend: hf`), the kit's `batch_digests` check matched the base commit's exact packed `input_ids` and `seq_lengths` across every 256-row output block of the entire 100,000-row pinned FineWeb-Edu sample on all 3 repeats, not merely probe texts. Warm-up overhead was modest (`1.25x` warm-up-to-median ratio in the clock) and process-tree CPU utilization remained balanced (`0.69` base vs `0.67` head CPU-seconds per pinned core-second). `gigatoken` is credited in `What it builds on`, and CPU unit tests (`tests/cpu/data/test_native_prep_engine.py`, `tests/cpu/trainers/test_vram_gc_guard.py`, `tests/cpu/config/test_args_field_pin.py`) verify tokenizer parity, adaptive checkpointing, and CLI field stability.

### Stacked Dual-Category Optimization Summary

Per the Discord FAQ (`42bc3dbe979081feb05fee9b655d328c`): "Reusing your own team's work in another track is fine" (shared prep engine credited once across tracks) and CPU-only rows earn single-step points "Only if the change also affects the training loop." This branch stacks both layers:

| Axis | Scope | Provenance |
| --- | --- | --- |
| Data Preparation (main row) | `nemotron-3.5-lightning-data-processing-cpu16` | **88.4542x** (`3,694.5 -> 326,797.4 rows/s`, 3 repeats, head `e9ed2d48a3b1`, tip adds Hastega v12 cgroup `cpu.max`) |
| GPU Step-Time (committed stack) | Nemotron-H Mamba-2 + MoE training loop | Fused 4-stage Mamba-2 SSD scan, gated group RMSNorm, ReLU2, multi-tensor `AdamWBF16`. Tip has no committed GPU receipt; earlier `1.6261x` 8x H200 sweep measured superseded head `fc79e2e8bb91` (`competition/DETAILS.md`). |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Needs 16 pinned CPUs (no GPU; ~1 minute per cold launch, median `24.3 s` head vs `51.1 s` base). Full 3-repeat comparison: `python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Modal (16 pinned vCPUs, x86_64 Intel Xeon/AMD EPYC class):** Executed the official 3-repeat `compare.py` main sweep of `nemotron-3.5-lightning-data-processing-cpu16` (`88.4542x`, head `e9ed2d48a3b1`, `benchmarks/result.json`).
- **Modal (8x NVIDIA H200):** Executed an earlier 3-repeat sweep of `nemotron-3.5-lightning-offline-grpo-ep8` at the superseded head `fc79e2e8bb91` (`artifacts/opt_gpu/nemotron-3.5-lightning-offline-grpo-ep8/report.txt`, archived in `competition/DETAILS.md`).
- Lovable: hosted the interactive Field Notes on Halo showcase and SHA-256 receipt explorer at https://warden-replay-lab.lovable.app and repo https://github.com/DevMortimer/warden-on-halo, covering all 14 tracks with no sign-in required.

## Limitations and Numerical Differences

- **Checkpointing and precision:** Row YAMLs keep `gradient_checkpointing: true`, `gradient_checkpointing_plan` defaults to `off`, and sub-batching is absent. `halo/trainers/vram_gc_guard.py` performs adaptive activation checkpointing within measured headroom. This branch carries no FP8 linear kernel, so linear layers stay BF16 as on base.
- **Numerical rounding and fallbacks:** The Triton Mamba-2 SSD scan executes tiled FP32 dot products as TF32 on tensor cores, and the fused gated RMSNorm / ReLU2 kernels alter summation order relative to eager PyTorch. Every GPU kernel requires CUDA and reverts to the stock path when its `HALO_*` toggle is set to `0` (`HALO_MAMBA2_TRITON`, `HALO_NEMOTRON_GATED_NORM_TRITON`, `HALO_NEMOTRON_RELU2_TRITON`, `HALO_FAST_OFFLINE_GRPO`).
- **GPU receipt scope:** The branch tip has not been measured on a GPU row; the earlier `1.6261x` 8x H200 offline-GRPO receipt (`artifacts/opt_gpu/nemotron-3.5-lightning-offline-grpo-ep8/report.txt`) measured superseded head `fc79e2e8bb91` and is not claimed as the main result.
- **Prebuilt native library:** Single-process Linux x86_64 text prep loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (`409,944` bytes, `GLIBC_2.34`, binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`, source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`, verified against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`, zero disk writes, no `g++` needed; fallback writes only to `TMPDIR`) and stores Arrow `list<int32>`. Full historical notes are in `competition/DETAILS.md`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
