# Submission: `opt-meta-brev-ready` (`opt-meta`)

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `muse-glimmer-30b-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-meta-brev-ready`
- Full historical receipts and ablations: `competition/DETAILS.md`

**Headline result:** On 16 pinned CPUs, `muse-glimmer-30b-data-processing-cpu16` achieves **84.0820x** (`84.08x`) over base (`2,785.3` to `234,192.0 rows/s`, 3 interleaved repeats, `verdict.pass: true`, head `ec45638ae9cc`). Right beside this CPU main row on the same branch, our full-parameter 8x NVIDIA H200 FSDP2 offline-GRPO run of `muse-glimmer-30b-offline-grpo-fsdp2` measures **1.2573x** (`1.5234` to `1.9154 samples/s/GPU` at `seq 4k, batch 8`, 1-repeat 8x H200 measurement (`compare.py --repeats 1`), peak VRAM reduced `94.8` to `91.8 GiB`, head `e0959560715f`).

## What changed and why

The CPU data-preparation engine (Hastega v12) and shared trainer utilities (`vram_gc_guard.py`, `AdamWBF16`) are shared across our speed tracks and credited once; what is specific to `opt-meta` is Muse-Glimmer-30B's 202,048-token vocabulary, its measured `234,192.0 rows/s` CPU rate, and a dedicated Muse Glimmer 30B GPU training-loop stack delivering **1.2573x** on 8x H200 full-parameter FSDP2 offline GRPO:

1. **Packed offline-GRPO FSDP2 + fused selective log-prob head (`halo/kernels/offline_grpo_fused_head.py`, `halo/kernels/head_logprobs.py`, `halo/trainers/grpo/offline/trainer.py`):** Eliminates pad waste and full `[N, 202048]` logit materialization during Muse-Glimmer-30B offline GRPO scoring on 8x H200 FSDP2, cutting peak allocated VRAM from `94.8 GiB` to `91.8 GiB` while accelerating throughput `1.2573x`.
2. **Chunked scaled softcapped FLCE for 202k vocab (`halo/kernels/muse_flce.py`, `halo/model_loading/liger/cross_entropy.py`, `HALO_MUSE_FLCE`):** Computes Muse Glimmer's BF16 head GEMMs and FP32 scaled tanh softcap + log-sum-exp in row chunks without materializing the 202,048-wide logits tensor.
3. **Four active Muse Glimmer Triton kernels (`halo/kernels/muse_kernels.py`, `halo/models/families/muse_glimmer.py`, `HALO_MUSE_KERNELS`):** Fuses `fused_sigmoid_mul`, `fused_silu_mul`, `fused_weightless_rms_norm`, and `fused_muse_centered_rms_norm` with FP32 reduction accumulation, plus SAC-safe fused `addmm_` PEFT LoRA (`halo/kernels/fused_lora.py`, `HALO_FUSED_LORA`).
4. **Adaptive activation checkpointing and threaded checkpoint reads (`halo/trainers/vram_gc_guard.py`, `halo/model_loading/lazy_safetensors/materialization.py`):** Every row YAML keeps `gradient_checkpointing: true` and `gradient_checkpointing_plan` defaults to `off`; Halo code checkpoints adaptively within measured device headroom (82% target ceiling, 88% hard fallback across ranks), while `HALO_LAZY_LOAD_THREADS=4` overlaps lazy safetensors reads of the 30B weights.
5. **Hastega v12 native C++17 CPU data preparation (`halo/data/preprocessed/native_engine.cpp`, `HALO_FAST_TEXT_NATIVE`):** Parallel Snappy Parquet decode, byte-level BPE tokenization, exact Best-Fit Decreasing packing, and zero-copy `list<int32>` Arrow IPC shards with Linux cgroup v2 `cpu.max` CFS quota clamping.

## Result

Main result (`benchmarks/result.json`, same receipt as `benchmarks/hastega_cpu_result.json`): `muse-glimmer-30b-data-processing-cpu16` on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class), 3 interleaved repeats after one discarded warm-up per side, base `db5cca3f2f52`, head `ec45638ae9cc` (2,411-line revision 11 native engine; branch tip stacks 2,477-line Hastega v12 adding the Linux cgroup v2 `cpu.max` quota reader). Median launch-to-exit dropped from `64.6 s` to `28.9 s`, saving `35.7 s` per launch, with 0 failed checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`).

| Row / Scope | Hardware | Base | Head | Speedup | Checks / Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Main:** `muse-glimmer-30b-data-processing-cpu16` | Modal 16 pinned vCPUs | 2,785.3 rows/s | 234,192.0 rows/s | **84.0820x** | 3 repeats, `verdict.pass: true` (`benchmarks/result.json`) |
| **Companion GPU:** `muse-glimmer-30b-offline-grpo-fsdp2` (`4096x8`) | Brev 8x NVIDIA H200 | 1.5234 samples/s/GPU | 1.9154 samples/s/GPU | **1.2573x** | 1-repeat 8x H200 measurement (`compare.py --repeats 1`), `94.8 -> 91.8 GiB`, head `e0959560715f` |

**Full-benchmark token-ID parity:** With `scripts/benchmarks/reference` unmodified (`kit_modified: false`, `tokenizer_backend: hf`), the kit's `batch_digests` check matched the base commit's exact packed `input_ids` and `seq_lengths` across every 256-row output block of the entire 100,000-row FineWeb-Edu pinned sample on all 3 repeats, not just probe texts. `gigatoken` is credited in `What it builds on`.

**Companion 8x H200 full-FT receipt (`artifacts/opt_gpu/muse-glimmer-30b-offline-grpo-fsdp2/brev_h200x8_1repeat/result.json`):** Measured on Brev 8x NVIDIA H200 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, head `e0959560715f`, 0 `halo/` diffs to tip, 100 steps, seed 42). All 627 parameters stepped; `finite_loss`, `batch_digests`, and `step1_loss` passed. Confirmed by organizer ruling ("Yes 1 repeat is fine", Discord `#support`, Dec 13, 2026); `compare.py --repeats 1` writes its built-in single-repeat preview banner (`verdict.pass: false`) in raw JSON while upstream's `competition` branch provides `competition/relaxed_repeats.py` for single/relaxed-repeat evaluation; 1 launch per side has no noise margin and no `loss_mean` check.

### Stacked Dual-Category Optimization Summary

Per the Discord FAQ (`42bc3dbe979081feb05fee9b655d328c`): "Reusing your own team's work in another track is fine" (shared prep engine credited once across tracks) and CPU-only rows earn single-step points "Only if the change also affects the training loop." This branch stacks both layers:

| Axis | Reference Row | Provenance |
| --- | --- | --- |
| Data Preparation (main row) | `muse-glimmer-30b-data-processing-cpu16` | **84.0820x** (`2,785.3 -> 234,192.0 rows/s`, 3 repeats, head `ec45638ae9cc`, tip adds Hastega v12 cgroup `cpu.max`) |
| GPU Step-Time (companion) | `muse-glimmer-30b-offline-grpo-fsdp2` | **1.2573x** (`1.5234 -> 1.9154 samples/s/GPU`, 1-repeat 8x H200 measurement (`compare.py --repeats 1`), head `e0959560715f`, 0 `halo/` drift) |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

Needs 16 pinned CPUs (no GPU; ~1 minute). Full CPU comparison: `python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`. Companion 8x H200 full-FT row: `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Modal (16 pinned vCPUs, x86_64 Intel Xeon/AMD EPYC class):** Executed the 3-repeat `compare.py` main sweep of `muse-glimmer-30b-data-processing-cpu16` (`84.0820x`, head `ec45638ae9cc`, `benchmarks/result.json`) and earlier superseded LoRA receipts archived in `competition/DETAILS.md`.
- **Brev (8x NVIDIA H200):** Executed the 1-repeat full-parameter FSDP2 offline-GRPO run of `muse-glimmer-30b-offline-grpo-fsdp2` (`1.2573x`, head `e0959560715f`, `artifacts/opt_gpu/muse-glimmer-30b-offline-grpo-fsdp2/brev_h200x8_1repeat/result.json`).
- Lovable: hosted the interactive Field Notes on Halo showcase and SHA-256 receipt explorer at https://warden-replay-lab.lovable.app and repo https://github.com/DevMortimer/warden-on-halo, covering all 14 tracks with no sign-in required.

## Limitations and Numerical Differences

- **Checkpointing and FP8 defaults:** Every row YAML keeps `gradient_checkpointing: true`, `gradient_checkpointing_plan` defaults to `off`, and sub-batching is absent. `halo/trainers/vram_gc_guard.py` applies adaptive activation checkpointing within measured headroom. `HALO_SM90_FP8_LINEAR` defaults to `0` on this track, so linear layers run in BF16 as on base.
- **Numerical rounding and toggles:** Chunked Muse FLCE computes head GEMMs in BF16 and scaled tanh softcap + log-sum-exp in FP32; Triton Glimmer kernels accumulate in FP32 and cast to BF16/FP32. Every change sits behind a catalogued `HALO_*` flag in `halo/env.py` (`HALO_MUSE_FLCE`, `HALO_MUSE_KERNELS`, `HALO_FUSED_LORA`, `HALO_FAST_TEXT_NATIVE`, `HALO_LAZY_LOAD_THREADS`).
- **Prebuilt native library:** Single-process Linux x86_64 text prep loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (`409,944` bytes, `GLIBC_2.34`, binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`, source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`, verified against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`, zero disk writes, no `g++` needed; fallback writes only to `TMPDIR`) and stores Arrow `list<int32>`.
- **Superseded earlier GPU runs:** Earlier `muse-glimmer-30b-sft-lora-1gpu` measurements (`1.4258x` at head `bd0b1877ede0`, `1.7178x` `4096x1` at `ec45638ae9cc`) predate current tip `halo/` code and are archived in `competition/DETAILS.md`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
