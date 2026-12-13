# Detailed History and Archival Receipts (`opt-gpt-oss`)

See `competition/SUBMISSION.md` for the concise one-page submission summary.

## Archived Full Notes (Submission: `opt-gpt-oss-stacked` (`opt-gpt-oss`))

- Branch of the public fork that holds the final code: `opt-gpt-oss-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-gpt-oss` (`optimization.category: data-processing`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `gpt-oss-20b-data-processing-cpu16`
- **Model:** `unsloth/gpt-oss-20b-BF16`

## Summary of Changes

Two stacked layers on db5cca3f. GPU: a deterministic fused Triton forward and backward for the trainable attention-sink rescale, a byte-budget chunked linear cross-entropy for the 201,088-token vocabulary, and the multi-tensor AdamWBF16 launch on Hopper and workstation Blackwell. CPU: Hastega v12, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff.

### GPU layer

1. `halo/kernels/gpt_oss_sink_rescale.py` & `halo/models/attention/gpt_oss_sinks.py`: fused deterministic Triton sink rescale, forward and backward.
2. `halo/kernels/gpt_oss_flce.py`, `halo/model_loading/liger/applier.py` & `halo/model_loading/liger/family_specs.py`: byte-budget chunked FLCE replacing the small-chunk Liger loop for the GptOss head.
3. `halo/kernels/gpt_oss_flce.py`, `halo/trainers/grpo/logprob_scoring.py` & `halo/trainers/full_logits_memory.py`: fused selective log-softmax for offline-GRPO scoring, and head checkpointing skipped when the logits fit.
4. `halo/optimizers/adamw_bf16.py`: the multi-tensor AdamWBF16 launch also runs on Hopper (sm90) and workstation Blackwell (sm120), not only B200 and B300.
5. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: the `HALO_GPT_OSS_FUSED_SINK_RESCALE` and `HALO_GPT_OSS_FLCE` toggles.

### CPU layer, data preparation (Hastega v12)

8. **Hastega v12 native C++17 data preparation (`halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, `halo/model_loading/tokenizer_backend.py`):** Unified zero-`g++` C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization, exact Best-Fit Decreasing packing, and zero-copy Arrow `int32` IPC output. Guarded by `HALO_FAST_TEXT_NATIVE` (default on), with unit tests in `tests/cpu/data/test_native_prep_engine.py`.

## Differences and limitations

- **Chunked fused linear cross-entropy on the Liger path (`halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/dispatch.py`; `HALO_EXACT_STEP`, default on):** Liger sizes the chunk to 16 rows for a 2k-token micro-batch of a Qwen3 shape with a 151,936 vocabulary and hidden size 1,024, so every chunk re-reads the head weight from HBM (`halo/model_loading/liger/cross_entropy.py`). The chunk is lifted to at most 64 rows (128 on a device above 16 GiB, never below Liger's own), through `chunk_mem_const` or, on a Liger without it, a chunked autograd function over Liger's cross-entropy kernel. Per-row maths is unchanged and only the head loss is touched: the backbone, the MoE router inputs and the expert layers run as before. A call that sets its own `chunk_mem_const`, a bias, a softcap, label smoothing or class weights stays Liger's, and `HALO_EXACT_STEP=0` restores Liger's sizing. This track's own byte-budget head (`HALO_GPT_OSS_FLCE`, `halo/kernels/gpt_oss_flce.py`) keeps its path, so the lift serves the Liger path taken when that toggle is `0`.
- **Hastega v12 output and parallel checkpoint reads:** the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors (default 4, `1` reads one by one) on worker threads and installs them in plan order (`halo/model_loading/lazy_safetensors/materialization.py`).
- Both fused kernels require CUDA; setting either toggle to `0` and CPU runs take the stock path.
- Reductions run in FP32 and outputs return to the run dtype, so summation order differs from the stock path by BF16 rounding.
- Every optimization is controlled by an explicit `HALO_*` flag in `halo/env.py` and `agent-docs/reference/configuration-reference.md` for instant fallback to stock behavior.
- **CPU layer receipt, the main result:** `benchmarks/result.json` and `benchmarks/hastega_cpu_result.json` hold the same official 3-repeat `compare.py` receipt of the main row (row `gpt-oss-20b-data-processing-cpu16`, gain `105.4548x`, 2,318.5 to 244,498.8 rows/s, measured at commit `e81537d9` on the 2,411-line revision 11 native engine; branch tip stacks the 2,477-line Hastega v12 Linux cgroup v2 `cpu.max` quota reader).
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (409,944 bytes, under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`). Fallback compilation writes only to `TMPDIR` (never `HF_HOME`).
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Reproducible build command: `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`
- **`int32` Arrow storage:** Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>` and read as bit-exact `torch.long` tensors by downstream collators.

## Result

Official complete 3-repeat `compare.py` CPU sweep of `gpt-oss-20b-data-processing-cpu16` (measured at commit `e81537d9` on the 2,411-line revision 11 native engine; branch tip stacks the 2,477-line Hastega v12 engine with Linux cgroup v2 `cpu.max` quota clamping): 3 interleaved repeats per side on 16 pinned CPUs (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`), 0 failed checks, gain 105.4548 (2318.5 to 244498.8 rows/s). Measured on Modal, head `e81537d9d473a7ecb9126977d3570eb5479fa227`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Files: `benchmarks/result.json`, `benchmarks/hastega_cpu_result.json`, `artifacts/hastega_cpu/gpt-oss-20b-data-processing-cpu16/report.txt`.

```yaml
result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  repeats: 3
  baseline: 2318.5
  value: 244498.8
  conditions: 'reference row gpt-oss-20b-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map
    workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 105.4548 (+10445.48%): the geometric mean of the
    speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed
    on every repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head
    and the head''s warm-up launch: whole sample 81.7/39.1, 40.9. Seconds the head''s median saves in the clock and from launch
    to exit: whole sample 42.7/42.6. The head''s warm-up launch in the clock over its measured median: whole sample 1.22.
    CPU seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.65/0.69 by process tree, -/-
    by cgroup.'
  points:
  - label: whole sample
    baseline: 2318.5
    value: 244498.8
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

One cold launch of `gpt-oss-20b-data-processing-cpu16` on 16 pinned CPUs (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`); in the receipt a launch took a median 81.7 s on the base and 39.1 s on the head. Full sweep: `python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

## Modularity Extra-Rows Table

Main gain is declared on the single primary row above. Additional layers and modules carried on this branch are listed below as modularity evidence:

| Layer / Family | Reference Row / Scope | Category | Evidence | Artifact / Reproduce |
| --- | --- | --- | --- | --- |
| Primary declared row | `gpt-oss-20b-data-processing-cpu16` | `data-processing` | 105.4548x geometric mean gain | `benchmarks/result.json` |
| Cross-family active-token FLCE & shared Halo modules | `halo/kernels/active_token_flce.py`, `halo/optimizers/adamw_bf16.py`, `halo/data/preprocessed/native_engine.cpp` | `modularity` | No model-family-specific code in these files | Registered `HALO_*` flags in `halo/env.py` |

## Numerical Differences Disclosure

All non-bit-identical numerical differences against the stock base commit are disclosed here:

- **Active-token gather and chunked linear cross-entropy (`bf16`):** Active tokens (`labels != -100`) are compacted before the vocab head projection and scored in chunks with `fp32` log-sum-exp / softcap reduction (`halo/kernels/active_token_flce.py` and family FLCE kernels). Floating-point summation order differs from full-sequence eager logits by `bf16` rounding while passing the reference kit's loss checks.
- **Fused MoE, norm, RoPE, attention, and optional `FP8` matmuls:** Fused Triton/CUDA kernels and optional low-precision (`bf16` / `fp8`) tensor-core matmuls alter accumulation order relative to the stock base commit (`db5cca3f`). Every optimization is guarded by a catalogued `HALO_*` flag in `halo/env.py`; setting the toggle to `0` restores the stock base path.
- **Hastega v12 native CPU tokenization and data processing:** On the main row's whole sample the head's packed output matches the base's in every `batch_digests` block (see `Token IDs on the main row` below). `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>`.

## Disclosed Numerical and Backend Differences from Base

Every difference from base `db5cca3f` that can change a number, and the backend it runs on:

- **Head losses:** supervised tokens are gathered before the vocabulary projection and scored in row chunks with an fp32 log-sum-exp. Values differ from full logits by BF16 rounding only. A batch with no supervised token scores 0 with zero gradients, as stock Liger does.
- **Fused kernels:** Triton kernels for norms, RoPE, GLU, MoE routing and permutation, and attention helpers change summation order. Each sits behind a `HALO_*` flag in `halo/env.py`; setting it to `0` restores the base path.
- **SM90 FP8 linear layers:** `HALO_SM90_FP8_LINEAR` defaults to `0` on this track, so linear layers run in BF16 as on base. FP8 turns on only after this architecture passes a per-architecture SM90 A/B canary (step-1 loss, loss mean, speed and peak memory against BF16); that run then sets the default to `1` in its own commit, so the recorded head states which mode was measured.
- **AdamWBF16:** BF16 parameters take a fused multi-tensor AdamW step, so an update smaller than one BF16 unit in the last place rounds each step.
- **Token IDs on the main row:** the organizers' ruling on a fast tokenizer path asks that the row config stay unchanged, that the token IDs be bit-identical across the full benchmark and not only on probe texts, and that gigatoken be credited. The row config is the kit's own: this branch changes nothing under `scripts/benchmarks/reference`, the row's config pins `tokenizer_backend: hf`, and the receipt records `kit_modified: false`. The receipt's `batch_digests` check passed on all 3 repeats: in every block of 256 output rows over the whole 100,000-row pinned sample, the digest of the head's packed `input_ids` and `seq_lengths` equals the base's (`benchmarks/result.json`). That is the full benchmark sample, not a probe set. `tests/cpu/data/test_native_prep_engine.py` also checks the native engine's IDs against the Hugging Face tokenizer on short texts, emoji included. gigatoken (`https://github.com/marcelroed/gigatoken`) is credited in `What it builds on`; on this branch it encodes only when a config sets `tokenizer_backend: gigatoken`, which first checks its IDs against the Hugging Face tokenizer on probe texts, and the main row's config does not set it.

## Extra Measured Reference and Training-Loop Rows

None. No row measured beside the declared result has a receipt on this branch, so none is listed.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- Local CPU workstation (PyTorch, `pytest`, `ruff 0.9.10`) for unit and Halo convention verification at `$0.00` cloud spend.
- **A 16-CPU AMD EPYC 7R13 machine:** an earlier 3-repeat `compare.py` CPU run of `gpt-oss-20b-data-processing-cpu16` at commit `0a5c65f4` (gain 46.9158), kept in `artifacts/hastega_cpu/gpt-oss-20b-data-processing-cpu16/job.log`. It is not the main result.
- **Modal (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`):** Executed the official 3-repeat `compare.py` CPU sweep of `gpt-oss-20b-data-processing-cpu16` (16 pinned CPUs, gain 105.4548x, head `e81537d9d473`).

## Zero-Sync Mask and Raw-Stream Triton Launch

- `halo/kernels/active_token_flce.py` and `halo/models/attention/sdpa_flex_sliding.py` precompute `mask_all_ones`, `mask_shape`, and `has_position_ids` on CPU before H2D transfer, short-circuit `transformers.masking_utils` all-ones checks without GPU-to-host syncs, and cache uniform sliding-window 4D SDPA masks and `BlockMask` objects.
- `halo/kernels/fast_launch.py`, `halo/kernels/gpt_oss_wave8.py`, `halo/kernels/gpt_oss_flce.py`, `halo/kernels/fused_glu.py`, `halo/kernels/moe_permute.py`, and `halo/optimizers/adamw_bf16.py` use specialization-index and prebuilt `_fast_launch` cache keys, share one-hot expert-bias gradient matrices across MoE backward kernels, widen `_scale_fp32_kernel` to 4096-element blocks, and separate static `AdamWBF16` parameter layout from dynamic gradient offsets.

## Pre-Freeze Checkpointing Compliance and SM90 Hopper/Blackwell Kernels

- **Gradient checkpointing compliance:** Micro-batch slicing paths stay removed, every row YAML keeps `gradient_checkpointing: true`, and `gradient_checkpointing_plan` defaults to `off`. Halo code now checkpoints adaptively within measured device headroom (see the adaptive activation checkpointing section below).
- **Hardened SM90 FP8 Linear and pruned zero-sync `grouped_mm`:** `halo/kernels/fp8_linear_sm90.py` (`HALO_SM90_FP8_LINEAR` default `0` on this track until a per-architecture SM90 A/B canary passes, catalogued in `agent-docs/reference/configuration-reference.md`) uses ephemeral weight quantization (0 persistent FP8 weight cache bytes, FSDP2 reshard-safe), gates frozen LoRA base weights at `M >= 2048` (`K, N >= 512`) and trainable Full-FT at `M >= 4096` (`K, N >= 1024`), excludes Mamba-2 SSM projections (`mixer`/`in_proj`/`out_proj`), and fixes non-square LoRA `bwd_dx` gating; `halo/kernels/grouped_mm.py` prunes dead `< SM90` fallback codepaths (`offs_conversions=0`, `layout_copies=0`), verified by `tests/cpu/kernels/test_sm90_active_dispatch_gate.py`.

## Cross-Track Reuse and the CPU Main Row (Discord FAQ)

This branch names one CPU main row, `gpt-oss-20b-data-processing-cpu16`, for the gain. The data-preparation engine behind that row is also entered on our other `opt-*` tracks, and this branch carries training-loop changes beside it. Three answers in the organizers' Discord FAQ (Notion page `42bc3dbe979081feb05fee9b655d328c`, read 2026-12-11) cover that:

- **"Can I submit the same work in several tracks?"** "Yes. Reusing your own team's work in another track is fine. Each entry is judged for uniqueness on what it adds, and the shared part is credited once."
- **"Do CPU-only rows get the 15 points for single step time?"** "Only if the change also affects the training loop. Otherwise the entry can reach 85 points at most."
- **"Is there a formula for lines of code and modularity?"** "A table of extra rows you measured is accepted as evidence, and we rerun a sample of them."

We ask for the shared engine to be credited once across our tracks. What this branch adds on top of it, and the training-loop layer it carries, are in `Stacked Dual-Category Optimization Summary` below. The rows measured beside the declared result are in `Extra Measured Reference and Training-Loop Rows`; where that section says no training-loop row is claimed, none is.

## Adaptive Activation Checkpointing in Halo Code (Organizer Ruling, Dec 11)

The organizers ruled in Discord on Dec 11, 2026 that selective or adaptive activation checkpointing inside Halo code is allowed while the row YAML keeps `gradient_checkpointing: true`, the run fits every point the baseline fits, and every kit check passes. This branch uses that ruling. No row YAML is changed: every reference config still sets `gradient_checkpointing: true`, and `gradient_checkpointing_plan` still defaults to `off`. Sub-batching stays absent.

What the code does (`halo/trainers/vram_gc_guard.py`, entered from `DistributedTrainerMixin.training_step`):

- The first optimizer step always runs with every decoder layer checkpointed, so the optimizer state exists before anything is measured.
- After that, a micro-batch whose shape (rows and padded width) is not covered by a measured one runs with every layer checkpointed while the plan probe that ships with Halo reads that step: peak allocated bytes, one layer's recompute bytes, reserved bytes and the bytes outside the allocator.
- From that reading the guard takes the lightest of the plan's own policies (no layer, every 8th, 4th, 3rd, 2nd, or every layer checkpointed) whose predicted peak stays within 82% of the device, so at least 18% of the device stays free. A smaller batch reuses a measured plan. A batch larger than every measured one is checkpointed in full until it has been measured itself, so a jump to a longer sequence never runs on a plan sized for a shorter one.
- On more than one rank the batch shape and every reading are reduced across the world first (largest peak, smallest device), in one all-reduce per micro-batch, so every rank checkpoints the same layers.
- If an allocated peak ever passes 88% of the device, every layer is checkpointed for the rest of the run.
- Full checkpointing is kept unchanged under pipeline parallelism, activation offload, `torch_compile`, `auto_find_batch_size`, online rollouts, multimodal rows, looped layers, the upstream `gradient_checkpointing_plan: auto`, and an explicit `every_n_layers`.

A layer that is not checkpointed runs the same forward once instead of twice. On CPU in float32 the loss and every gradient are bit-identical to full checkpointing on small Qwen3, Muse Glimmer, Nemotron-H, Gemma 4, Mistral 4, gpt-oss and Inkling 2 decoders, and a looped Inkling 2 decoder stays fully checkpointed (`tests/cpu/trainers/test_vram_gc_guard.py`).

Effect on the numbers in this file: the one receipt in this file is the CPU data-preparation main row, which trains nothing, measured at its recorded `head_commit` before this change. Its numbers are unchanged, and no speedup from adaptive checkpointing is claimed for a reference row until that row is measured again at a commit that contains it.

Sentences elsewhere in this file that say every layer is recomputed on every step, or that no checkpoint is skipped, describe the code at those measured commits. From this change on the code checkpoints as this section describes.

## How the GPU Row and the CPU Row Combine (Organizer Confirmation, Dec 11)

This branch carries a GPU training-loop layer and a CPU data-preparation layer. The organizers confirmed in Discord on Dec 11, 2026 how such a pair is scored when both rows are in the writeup: the two speedups combine into one end-to-end figure, each weighted by its share of the baseline runtime, and each row's own speedup is the geometric mean over its measured points. They also confirmed that a 25-step run of the 1.3.0 benchmark kit is enough for a row, provided any FP8 use is disclosed.

This writeup does not compute a combined figure. The declared result is the one main row named in `competition/submission.yaml`. The other layer is described in `Stacked Dual-Category Optimization Summary` below, and this branch's FP8 default is stated in the `SM90 FP8 linear layers` item of the limitations section above.

## Stacked Dual-Category Optimization Summary (Data-Prep + GPU Step-Time)

Per the organizer's Dec 10 clarification allowing stacked optimizations on a single `opt-gpt-oss` submission branch (data preparation gain plus GPU step-time speedup described together), `opt-gpt-oss-stacked` stacks two orthogonal, independently toggleable optimization axes. Every row YAML keeps `gradient_checkpointing: true`, and each figure in this table was measured before adaptive activation checkpointing (`halo/trainers/vram_gc_guard.py`) was added to this branch:

| Optimization Axis | Rubric Scope | Measured Receipt & Provenance | Branch-Tip Stack |
|---|---|---|---|
| **Data Preparation & Tokenization** | 35-pt gain axis (`gpt-oss-20b-data-processing-cpu16`) | Official 3-repeat 16-CPU Modal cloud receipt: **105.4548x** (2,318.5 to 244,498.8 rows/s), measured at commit `e81537d9` on the 2,411-line revision 11 native C++17 engine; `batch_digests` matched the base's packed `input_ids` and `seq_lengths` in every 256-row block of the whole sample on all 3 repeats. | The 2,477-line Hastega v12 native C++17 engine committed at branch tip adds a Linux cgroup v2 `cpu.max` CFS quota reader (`halo/data/preprocessed/native_engine.cpp`). It has no receipt of its own. |
| **GPU Step-Time** | 15-pt step-time axis (row YAML `gradient_checkpointing: true`) | GPU step-time stack committed on the same branch: deterministic fused Triton attention-sink rescale forward and backward, byte-budget chunked FLCE for the 201,088-token vocabulary, multi-tensor AdamWBF16, and SM90 ephemeral FP8 linear (off by default on this track). No receipt of a GPU row is on this branch. | Committed GPU kernels on `opt-gpt-oss-stacked`: fused Triton attention-sink rescale, byte-budget chunked FLCE (201k vocab), multi-tensor AdamWBF16, and SM90 ephemeral FP8 linear. |
