# Submission: `opt-gpt-oss-stacked` (`opt-gpt-oss`)

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `gpt-oss-20b-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-gpt-oss-stacked`
- Full historical receipts and ablations: `competition/DETAILS.md`

**Headline result:** On 16 pinned CPUs, `gpt-oss-20b-data-processing-cpu16` achieves **105.4548x** (`105.45x`) over base (`2,318.5` to `244,498.8 rows/s`, 3 interleaved repeats, `verdict.pass: true`, head `e81537d9d473`), cutting median cold launch-to-exit wall time from `81.7 s` to `39.1 s`. Stacked on the same branch is a dedicated GPU training-loop kernel suite targeting GPT-OSS 20B's trainable attention sinks and 201,088-token vocabulary.

## What changed and why

The CPU data-preparation engine (Hastega v12) and shared trainer utilities (`AdamWBF16`, `vram_gc_guard.py`, raw-stream Triton launcher caching) are shared across our speed tracks and credited once; what is specific to `opt-gpt-oss` is GPT-OSS 20B's 201,088-token o200k byte-level BPE tokenizer, its measured `244,498.8 rows/s` CPU rate, and a dedicated GPT-OSS GPU kernel layer:

1. **Deterministic fused attention-sink rescale (`halo/kernels/gpt_oss_sink_rescale.py`, `halo/models/attention/gpt_oss_sinks.py`, `HALO_GPT_OSS_FUSED_SINK_RESCALE`):** Replaces eager PyTorch attention-sink rescaling with a deterministic fused Triton forward and backward kernel, accumulating reductions in FP32 and returning the run dtype.
2. **Byte-budget chunked FLCE for 201k vocab (`halo/kernels/gpt_oss_flce.py`, `halo/model_loading/liger/applier.py`, `halo/trainers/grpo/logprob_scoring.py`, `HALO_GPT_OSS_FLCE`):** Replaces small-chunk Liger head loops with a byte-budget chunked linear cross-entropy and fused selective log-softmax tailored to the 201,088-token head, skipping redundant head checkpointing when logits fit in memory.
3. **Zero-sync sliding-window masks and shared GPU optimizations (`halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/active_token_flce.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/vram_gc_guard.py`):** Precomputes `mask_all_ones` on CPU to eliminate GPU-to-host syncs, caches uniform sliding-window 4D SDPA / `BlockMask` objects, extends multi-tensor `AdamWBF16` to SM90/SM120, and lifts Liger's fallback chunk size (`HALO_EXACT_STEP`). Every row YAML keeps `gradient_checkpointing: true` and `gradient_checkpointing_plan` defaults to `off`, while `vram_gc_guard.py` performs adaptive activation checkpointing within measured VRAM headroom (82% target ceiling, 88% hard fallback, zero sub-batching).
4. **Hastega v12 native C++17 CPU data preparation (`halo/data/preprocessed/native_engine.cpp`, `HALO_FAST_TEXT_NATIVE`):** Parallel Snappy Parquet decode, o200k byte-level BPE tokenization, exact Best-Fit Decreasing packing, Linux cgroup v2 `cpu.max` quota clamping, and parallel zero-copy `list<int32>` Arrow IPC shards plus threaded lazy safetensors reads (`HALO_LAZY_LOAD_THREADS=4`).

## Result

Main result (`benchmarks/result.json`, identical to `benchmarks/hastega_cpu_result.json`): `gpt-oss-20b-data-processing-cpu16` on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class), 16 map workers pinned to CPUs 0-15, cold run of the full sample per launch, 3 interleaved repeats per side after one discarded warm-up per side, base `db5cca3f2f52`, head `e81537d9d473` (2,411-line revision 11 native engine; branch tip stacks 2,477-line Hastega v12 adding the Linux cgroup v2 `cpu.max` CFS quota reader). All checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) passed on every repeat.

| Point | Base (rows/s) | Head (rows/s) | Speedup | Median Launch-to-Exit (Base / Head) |
| --- | ---: | ---: | ---: | ---: |
| Whole pinned sample (FineWeb-Edu) | 2,318.5 | 244,498.8 | **105.4548x** | 81.7 s / 39.1 s (-42.6 s) |

**Full-benchmark token-ID parity:** With `scripts/benchmarks/reference` unmodified (`kit_modified: false`, `tokenizer_backend: hf`), the kit's `batch_digests` check matched the base commit's exact packed `input_ids` and `seq_lengths` across every 256-row output block of the entire 100,000-row pinned FineWeb-Edu sample on all 3 repeats, not merely probe texts. Warm-up overhead was `1.22x` over median in the clock, median wall time dropped by `42.6 s` per cold launch (`81.7 s` to `39.1 s`), and process-tree CPU utilization stayed balanced (`0.65` base vs `0.69` head CPU-seconds per pinned core-second). `gigatoken` is credited in `What it builds on`. Shared MoE backward kernels also reuse one-hot expert-bias gradient buffers and widen `_scale_fp32_kernel` to 4096-element blocks while separating static `AdamWBF16` parameter layouts from dynamic gradient offsets. Unit tests (`tests/cpu/data/test_native_prep_engine.py`, `tests/cpu/trainers/test_vram_gc_guard.py`, `tests/cpu/kernels/test_sm90_active_dispatch_gate.py`) verify tokenizer parity, adaptive checkpointing, and SM90 dispatch gating.

### Stacked Dual-Category Optimization Summary

Per the Discord FAQ (`42bc3dbe979081feb05fee9b655d328c`): "Reusing your own team's work in another track is fine" (shared prep engine credited once across tracks) and CPU-only rows earn single-step points "Only if the change also affects the training loop." This branch stacks both layers:

| Axis | Scope | Provenance |
| --- | --- | --- |
| Data Preparation (main row) | `gpt-oss-20b-data-processing-cpu16` | **105.4548x** (`2,318.5 -> 244,498.8 rows/s`, 3 repeats, head `e81537d9d473`, tip adds Hastega v12 cgroup `cpu.max`) |
| GPU Step-Time (committed stack) | GPT-OSS 20B training loop | Fused Triton attention-sink rescale, 201k-vocab byte-budget chunked FLCE, zero-sync sliding masks, multi-tensor `AdamWBF16`. No GPU receipt is committed on this branch. |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Needs 16 pinned CPUs (no GPU; ~2 minutes per cold launch, median `39.1 s` head vs `81.7 s` base). Full 3-repeat comparison: `python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Modal (16 pinned vCPUs, x86_64 Intel Xeon/AMD EPYC class):** Executed the official 3-repeat `compare.py` main sweep of `gpt-oss-20b-data-processing-cpu16` (`105.4548x`, head `e81537d9d473`, `benchmarks/result.json`).
- **Local CPU workstation:** Unit, convention, and parity testing via `pytest` and `ruff`.
- Lovable: hosted the interactive Field Notes on Halo showcase and SHA-256 receipt explorer at https://warden-replay-lab.lovable.app and repo https://github.com/DevMortimer/warden-on-halo, covering all 14 tracks with no sign-in required.

## Limitations and Numerical Differences

- **Checkpointing and FP8 defaults:** Row YAMLs keep `gradient_checkpointing: true`, `gradient_checkpointing_plan` defaults to `off`, and sub-batching is absent. `halo/trainers/vram_gc_guard.py` performs adaptive activation checkpointing within measured headroom. `HALO_SM90_FP8_LINEAR` defaults to `0` on this track, so linear layers run in BF16 as on base.
- **Numerical rounding and GPU receipt scope:** Fused Triton sink-rescale and chunked FLCE kernels require CUDA, compute reductions in FP32, and cast outputs to BF16/FP32 (altering summation order by BF16 rounding). Setting `HALO_GPT_OSS_FUSED_SINK_RESCALE=0` or `HALO_GPT_OSS_FLCE=0` restores the stock path. No GPU training-loop receipt is committed on this branch, so no GPU speedup is claimed.
- **Prebuilt native library:** Single-process Linux x86_64 text prep loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (`409,944` bytes, `GLIBC_2.34`, binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`, source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`, verified against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`, zero disk writes, no `g++` needed; fallback writes only to `TMPDIR`) and stores Arrow `list<int32>`. Full historical notes are in `competition/DETAILS.md`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
