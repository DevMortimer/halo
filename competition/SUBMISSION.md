# Submission: `opt-gemma-stacked` (`opt-gemma`)

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `gemma4-26b-a4b-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-gemma-stacked`
- Full historical receipts and ablations: `competition/DETAILS.md`

**Headline result:** On 16 pinned CPUs, `gemma4-26b-a4b-data-processing-cpu16` achieves **108.1505x** (`108.15x`) over base (`3,314.1` to `358,422.9 rows/s`, 3 interleaved repeats, `verdict.pass: true`, head `3daf87db3036`), cutting median cold launch-to-exit wall time from `51.7 s` to `21.7 s`. Stacked on the same branch is a dedicated GPU training-loop suite for Gemma 4 26B-A4B's 262,144-token softcapped output head and sliding-window attention.

## What changed and why

The CPU data-preparation engine (Hastega v12) and shared trainer utilities (`AdamWBF16`, `vram_gc_guard.py`, raw-stream Triton launcher caching) are shared across our speed tracks and credited once; what is specific to `opt-gemma` is Gemma-4-26B-A4B's 262,144-token SentencePiece metaspace (`Replace(" ", "▁")` with complete `<0x00>..<0xFF>` byte fallback) tokenizer, its measured `358,422.9 rows/s` CPU rate, and a dedicated Gemma-4 GPU kernel stack:

1. **Register-fused softcapped chunked FLCE (`halo/kernels/gemma4_softcap_flce.py`, `halo/model_loading/liger/cross_entropy.py`, `HALO_SOFTCAP_FLCE`):** Computes `softcap * tanh(z / softcap)` and log-sum-exp in FP32 inside chunked Triton registers without materializing the `[N, 262144]` logits tensor, replacing Liger's refusal on softcapped heads. Also fixes one-token-row batches (zero supervised next-token targets) to return `0` with zero gradients instead of `NaN`, and keeps `HALO_SOFTCAP_FLCE=0` clean under `halo/model_loading/liger/multimodal_loss.py`.
2. **Packed offline-GRPO scoring under sliding-window attention (`halo/trainers/grpo/offline/trainer.py`, `halo/trainers/grpo/logprob_scoring.py`, `HALO_PACKED_OFFLINE_GRPO`):** Scores Gemma 4's head from one packed `[1, N]` row of real tokens when running `sdpa_flex_sliding`, reading row spans directly off device masks without extra host syncs.
3. **Sliding-window mask caching, contiguous RoPE, and adaptive checkpointing (`halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/gemma4_rope.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/vram_gc_guard.py`):** Caches uniform sliding-window `BlockMask` and causal `tril` tensors, emits contiguous `[B, H, S, D]` Gemma 4 RoPE outputs, and extends multi-tensor `AdamWBF16` to SM90/SM120. Every row YAML keeps `gradient_checkpointing: true` and `gradient_checkpointing_plan` defaults to `off`, while `vram_gc_guard.py` performs adaptive activation checkpointing within measured headroom (82% target ceiling, 88% hard fallback, zero sub-batching).
4. **Hastega v12 native C++17 CPU data preparation (`halo/data/preprocessed/native_engine.cpp`, `HALO_FAST_TEXT_NATIVE`):** Native metaspace SentencePiece BPE with full byte fallback, parallel Snappy Parquet decode, exact Best-Fit Decreasing packing, Linux cgroup v2 `cpu.max` CFS quota clamping, and zero-copy `list<int32>` Arrow IPC shards plus threaded lazy safetensors reads (`HALO_LAZY_LOAD_THREADS=4`).

## Result

Main result (`benchmarks/result.json`, identical to `benchmarks/hastega_cpu_result.json`): `gemma4-26b-a4b-data-processing-cpu16` on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class), 16 map workers pinned to CPUs 0-15, cold run of the full sample per launch, 3 interleaved repeats per side after one discarded warm-up per side, base `db5cca3f2f52`, head `3daf87db3036` (2,411-line revision 11 native engine; branch tip stacks 2,477-line Hastega v12 adding the Linux cgroup v2 `cpu.max` quota reader). All checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) passed on every repeat.

| Point | Base (rows/s) | Head (rows/s) | Speedup | Median Launch-to-Exit (Base / Head) |
| --- | ---: | ---: | ---: | ---: |
| Whole pinned sample (FineWeb-Edu) | 3,314.1 | 358,422.9 | **108.1505x** | 51.7 s / 21.7 s (-30.0 s) |

**Full-benchmark token-ID parity:** With `scripts/benchmarks/reference` unmodified (`kit_modified: false`, `tokenizer_backend: hf`), the kit's `batch_digests` check matched the base commit's exact packed `input_ids` and `seq_lengths` across every 256-row output block of the entire 100,000-row pinned FineWeb-Edu sample on all 3 repeats, not merely probe texts. Warm-up overhead was `1.12x` over median in the clock, median wall time dropped by `30.0 s` per cold launch (`51.7 s` to `21.7 s`), and process-tree CPU utilization stayed balanced (`0.56` base vs `0.67` head CPU-seconds per pinned core-second). `gigatoken` is credited in `What it builds on`. On `gemma4-26b-a4b-sft-ep2`, the reference kit's `loss_band_floor` and tolerances remain completely unmodified under `scripts/benchmarks/reference`. Unit tests (`tests/cpu/data/test_native_prep_engine.py`, `tests/cpu/trainers/test_vram_gc_guard.py`, `tests/cpu/kernels/test_sm90_active_dispatch_gate.py`) verify tokenizer parity, adaptive checkpointing, and dispatch gating.

### Stacked Dual-Category Optimization Summary

Per the Discord FAQ (`42bc3dbe979081feb05fee9b655d328c`): "Reusing your own team's work in another track is fine" (shared prep engine credited once across tracks) and CPU-only rows earn single-step points "Only if the change also affects the training loop." This branch stacks both layers:

| Axis | Scope | Provenance |
| --- | --- | --- |
| Data Preparation (main row) | `gemma4-26b-a4b-data-processing-cpu16` | **108.1505x** (`3,314.1 -> 358,422.9 rows/s`, 3 repeats, head `3daf87db3036`, tip adds Hastega v12 cgroup `cpu.max`) |
| GPU Step-Time (committed stack) | Gemma-4-26B-A4B training loop | Register-fused softcapped chunked FLCE (262k vocab), packed offline-GRPO, cached `BlockMask` + Gemma-4 RoPE, multi-tensor `AdamWBF16`. No GPU receipt is committed on this branch. |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Needs 16 pinned CPUs (no GPU; ~1 minute per cold launch, median `21.7 s` head vs `51.7 s` base). Full 3-repeat comparison: `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Modal (16 pinned vCPUs, x86_64 Intel Xeon/AMD EPYC class):** Executed the official 3-repeat `compare.py` main sweep of `gemma4-26b-a4b-data-processing-cpu16` (`108.1505x`, head `3daf87db3036`, `benchmarks/result.json`).
- **Local CPU workstation:** Unit, softcap-FLCE parity, and convention checks via `pytest` and `ruff`.
- Lovable: hosted the interactive Field Notes on Halo showcase and SHA-256 receipt explorer at https://warden-replay-lab.lovable.app and repo https://github.com/DevMortimer/warden-on-halo, covering all 14 tracks with no sign-in required.

## Limitations and Numerical Differences

- **Checkpointing and FP8 defaults:** Row YAMLs keep `gradient_checkpointing: true`, `gradient_checkpointing_plan` defaults to `off`, and sub-batching is absent. `halo/trainers/vram_gc_guard.py` performs adaptive activation checkpointing within measured headroom. `HALO_SM90_FP8_LINEAR` defaults to `0` on this track, so linear layers run in BF16 as on base.
- **Numerical rounding and GPU receipt scope:** Chunked softcapped FLCE computes head GEMMs in BF16 and tanh softcap + log-sum-exp in FP32, differing from eager full logits by BF16 rounding; `HALO_SOFTCAP_FLCE=0` and `HALO_PACKED_OFFLINE_GRPO=0` restore stock paths. No GPU training-loop receipt is committed on this branch, so no GPU speedup is claimed.
- **Prebuilt native library:** Single-process Linux x86_64 text prep loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (`409,944` bytes, `GLIBC_2.34`, binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`, source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`, verified against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`, zero disk writes, no `g++` needed; fallback writes only to `TMPDIR`) and stores Arrow `list<int32>`. Full historical notes are in `competition/DETAILS.md`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
