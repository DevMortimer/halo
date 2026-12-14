# Submission: `opt-inkling-gpu-sft-v2` (`opt-inkling`)

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Small`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `inkling2-small-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-inkling-gpu-sft-v2`
- Full historical receipts and ablations: `competition/DETAILS.md`

**Headline result:** On 16 pinned CPUs, `inkling2-small-data-processing-cpu16` achieves **91.2847x** (`91.28x`) over base (`3,803.7` to `347,222.2 rows/s`, 3 interleaved repeats, `verdict.pass: true`, head `5255aa24df2e`), cutting median cold launch-to-exit wall time from `45.5 s` to `20.8 s`. Stacked on the same branch is a looped-transformer GPU SFT kernel suite for Inkling 2 verified for exact IEEE-754 PTX `div.rn` rounding (`0 / 16,777,216` mismatches vs PyTorch FP32 on Tesla T4).

## What changed and why

The CPU data-preparation engine (Hastega v12) and shared trainer utilities (`vram_gc_guard.py`, `fused_lora.py`) are shared across our speed tracks and credited once; what is specific to `opt-inkling` is the Inkling-2 tokenizer (identical across Inkling-2-Small and Inkling-2-Mini), its measured `347,222.2 rows/s` CPU rate, and a dedicated Inkling-2 looped-transformer GPU kernel stack:

1. **IEEE-754 `div.rn` fused attention residual, message gate, short conv, and softcapped head FLCE (`halo/kernels/inkling2_fused.py`, `halo/models/families/inkling2.py`):** Fuses Inkling 2's block/message attention residuals (`HALO_INKLING2_FUSED_ATTN_RES`), dual-RMSNorm + tanh message gate (`HALO_INKLING2_FUSED_MESSAGE_GATE`), static/dynamic causal short convolutions (`HALO_INKLING2_FUSED_SHORT_CONV`), and chunked softcapped head FLCE (`HALO_INKLING2_FUSED_HEAD`). All three reciprocal-square-root normalization sites use `tl.div_rn(1.0, tl.sqrt_rn(x))` (`div.rn.f32 + sqrt.rn.f32`) instead of approximate `tl.rsqrt` so recurrent loop iterations never drift from PyTorch FP32 (`0 / 16,777,216` mismatches on T4, vs `5,160,829` for `tl.rsqrt` and `2,157,301` for `1.0 / tl.sqrt_rn`, receipt `artifacts/inkling_gpu/colab_t4_divrn_receipt.json`).
2. **Checkpoint recompute router replay and fused softcapped SwiGLU (`halo/models/families/inkling2.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/kernels/fused_glu.py`):** Reuses first-pass top-k expert indices during activation checkpoint recompute (`HALO_INKLING2_ROUTER_REPLAY`) and wires fused Triton softcapped SwiGLU onto `EPFrozenBankMixin`, paired with SAC-safe fused `addmm_` PEFT LoRA (`HALO_FUSED_LORA`).
3. **Checkpointing safety on looped layers (`halo/trainers/vram_gc_guard.py`):** Every row YAML keeps `gradient_checkpointing: true` and `gradient_checkpointing_plan` defaults to `off`. While `vram_gc_guard.py` provides adaptive activation checkpointing for standard decoders, it explicitly declines on looped layers so Inkling 2's recurrent blocks stay fully checkpointed (`tests/cpu/trainers/test_vram_gc_guard.py`, `tests/cpu/models/test_inkling2_router_replay.py`).
4. **Hastega v12 native C++17 CPU data preparation (`halo/data/preprocessed/native_engine.cpp`, `HALO_FAST_TEXT_NATIVE`):** Parallel Snappy Parquet decode, Inkling-2 BPE tokenization, exact Best-Fit Decreasing packing, Linux cgroup v2 `cpu.max` CFS quota clamping, and zero-copy `list<int32>` Arrow IPC shards.

## Result

Main result (`benchmarks/result.json`, identical to `benchmarks/hastega_cpu_result.json`): `inkling2-small-data-processing-cpu16` on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class), 16 map workers pinned to CPUs 0-15, cold run of the full sample per launch, 3 interleaved repeats per side after one discarded warm-up per side, base `db5cca3f2f52`, head `5255aa24df2e` (2,411-line revision 11 native engine; branch tip stacks 2,477-line Hastega v12 adding the Linux cgroup v2 `cpu.max` quota reader). All checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) passed on every repeat.

| Point | Base (rows/s) | Head (rows/s) | Speedup | Median Launch-to-Exit (Base / Head) |
| --- | ---: | ---: | ---: | ---: |
| Whole pinned sample (FineWeb-Edu) | 3,803.7 | 347,222.2 | **91.2847x** | 45.5 s / 20.8 s (-24.7 s) |

**Full-benchmark token-ID parity:** With `scripts/benchmarks/reference` unmodified (`kit_modified: false`, `tokenizer_backend: hf`), the kit's `batch_digests` check matched the base commit's exact packed `input_ids` and `seq_lengths` across every 256-row output block of the entire 100,000-row pinned FineWeb-Edu sample on all 3 repeats, not merely probe texts. Warm-up overhead was `1.16x` over median in the clock, median wall time dropped by `24.7 s` per cold launch (`45.5 s` to `20.8 s`), and process-tree CPU utilization held steady at `0.66` CPU-seconds per pinned core-second. Because `Inkling-2-Small` and `Inkling-2-Mini` ship the exact same tokenizer, this CPU row covers both. `gigatoken` is credited in `What it builds on`, and unit tests (`tests/cpu/models/test_inkling2_router_replay.py`, `tests/cpu/trainers/test_vram_gc_guard.py`) verify router replay, `tl.div_rn` rounding, and looped-layer checkpointing safety.

### Stacked Dual-Category Optimization Summary

Per the Discord FAQ (`42bc3dbe979081feb05fee9b655d328c`): "Reusing your own team's work in another track is fine" (shared prep engine credited once across tracks) and CPU-only rows earn single-step points "Only if the change also affects the training loop." This branch stacks both layers:

| Axis | Scope | Provenance |
| --- | --- | --- |
| Data Preparation (main row) | `inkling2-small-data-processing-cpu16` | **91.2847x** (`3,803.7 -> 347,222.2 rows/s`, 3 repeats, head `5255aa24df2e`, tip adds Hastega v12 cgroup `cpu.max`) |
| GPU Step-Time (committed stack) | Inkling-2 looped-transformer SFT loop | IEEE-754 `div.rn` attention residual/message gate (`0 / 16,777,216` T4 parity), fused SwiGLU, short conv, chunked head FLCE, router replay, fused LoRA. Earlier H200 LoRA receipts predated `b9950793` (`competition/DETAILS.md`). |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

Needs 16 pinned CPUs (no GPU; ~1 minute per cold launch, median `20.8 s` head vs `45.5 s` base). Full 3-repeat comparison: `python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Modal (16 pinned vCPUs, x86_64 Intel Xeon/AMD EPYC class):** Executed the official 3-repeat `compare.py` main sweep of `inkling2-small-data-processing-cpu16` (`91.2847x`, head `5255aa24df2e`, `benchmarks/result.json`).
- **Google Colab (Tesla T4, CUDA 13.0, Triton 3.8.0):** Verified exhaustive `16,777,216`-element PTX `div.rn.f32 + sqrt.rn.f32` bit parity (`0 / 16,777,216` mismatches vs PyTorch FP32, `artifacts/inkling_gpu/colab_t4_divrn_receipt.json`).
- **Modal (1x NVIDIA H200):** Executed earlier historical LoRA measurements at older commits (`2417b87c27d2`, `5255aa24df2e`) archived in `competition/DETAILS.md`.
- Lovable: hosted the interactive Field Notes on Halo showcase and SHA-256 receipt explorer at https://warden-replay-lab.lovable.app and repo https://github.com/DevMortimer/warden-on-halo, covering all 14 tracks with no sign-in required.

## Limitations and Numerical Differences

- **Checkpointing and precision:** Row YAMLs keep `gradient_checkpointing: true`, `gradient_checkpointing_plan` defaults to `off`, and sub-batching is absent. `halo/trainers/vram_gc_guard.py` implements adaptive activation checkpointing for non-looped decoders and keeps Inkling 2's looped layers fully checkpointed. This branch carries no FP8 linear kernel and leaves `halo/optimizers` unchanged.
- **Numerical rounding and historical GPU receipts:** Non-`rsqrt` Triton reductions accumulate in FP32 and cast to BF16/FP32; every Inkling-2 kernel reverts to stock PyTorch when its `HALO_*` toggle is `0`. Earlier H200 LoRA receipts (`1.7009x` at `2417b87c27d2`, `2.2422x` `4096x1` at `5255aa24df2e`) predated removal of looped-layer checkpoint skipping (`b9950793`) and do not measure the branch tip, so we declare the 3-repeat `91.2847x` CPU main row cleanly and archive those receipts in `competition/DETAILS.md`.
- **Prebuilt native library:** Single-process Linux x86_64 text prep loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (`409,944` bytes, `GLIBC_2.34`, binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`, source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`, verified against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`, zero disk writes, no `g++` needed; fallback writes only to `TMPDIR`) and stores Arrow `list<int32>`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
