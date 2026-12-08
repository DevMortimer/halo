# Submission: `opt-gpt-oss-stacked` (`opt-gpt-oss`)

- Branch of the public fork that holds the final code: `opt-gpt-oss-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-gpt-oss` (`optimization.category: data-processing`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `gpt-oss-20b-data-processing-cpu16`
- **Model:** `unsloth/gpt-oss-20b-BF16`

## Summary of Changes

Two stacked layers on db5cca3f. GPU: a deterministic fused Triton forward and backward for the trainable attention-sink rescale, a byte-budget chunked linear cross-entropy for the 201,088-token vocabulary, and the multi-tensor AdamWBF16 launch on Hopper and workstation Blackwell. Rescue: a micro-batch that will not fit trains as row slices, chosen before the forward on every rank, on by default. CPU: Hastega v11, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff.

### GPU layer

1. `halo/kernels/gpt_oss_sink_rescale.py` & `halo/models/attention/gpt_oss_sinks.py`: fused deterministic Triton sink rescale, forward and backward.
2. `halo/kernels/gpt_oss_flce.py`, `halo/model_loading/liger/applier.py` & `halo/model_loading/liger/family_specs.py`: byte-budget chunked FLCE replacing the small-chunk Liger loop for the GptOss head.
3. `halo/kernels/gpt_oss_flce.py`, `halo/trainers/grpo/logprob_scoring.py` & `halo/trainers/full_logits_memory.py`: fused selective log-softmax for offline-GRPO scoring, and head checkpointing skipped when the logits fit.
4. `halo/optimizers/adamw_bf16.py`: the multi-tensor AdamWBF16 launch also runs on Hopper (sm90) and workstation Blackwell (sm120), not only B200 and B300.
5. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: the `HALO_GPT_OSS_FUSED_SINK_RESCALE` and `HALO_GPT_OSS_FLCE` toggles.

### Sub-batch rescue

6. **Sub-batch OOM rescue (`halo/trainers/loop/sub_batching.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/distributed_trainer.py`):**
   In optimizer steps 0 to 2 a micro-batch that is predicted not to fit trains as `k` row slices whose losses, each over the step's `num_items_in_batch`, add up to the whole micro-batch's loss. Every rank agrees on `k` in one all-reduce before the forward; only a single process also catches an out-of-memory error and doubles `k`. On by default; `HALO_SUB_BATCH_RESCUE=0` trains every micro-batch whole.

### CPU layer, data preparation (Hastega v11)

8. **Hastega v11 native C++17 data preparation (`halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, `halo/model_loading/tokenizer_backend.py`):** Unified zero-`g++` C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization, exact Best-Fit Decreasing packing, and zero-copy Arrow `int32` IPC output. Guarded by `HALO_FAST_TEXT_NATIVE` (default on), with unit tests in `tests/cpu/data/test_native_prep_engine.py`.

## Differences and limitations

- **Chunked fused linear cross-entropy on the Liger path (`halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/dispatch.py`; `HALO_EXACT_STEP`, default on):** Liger sizes the chunk to 16 rows for a 2k-token micro-batch of a 200k-vocabulary model, so every chunk re-reads the head weight from HBM. The chunk is lifted to at most 64 rows (128 on a device above 16 GiB, never below Liger's own), through `chunk_mem_const` or, on a Liger without it, a chunked autograd function over Liger's cross-entropy kernel. Per-row maths is unchanged and only the head loss is touched: the backbone, the MoE router inputs and the expert layers run as before. A call that sets its own `chunk_mem_const`, a bias, a softcap, label smoothing or class weights stays Liger's, and `HALO_EXACT_STEP=0` restores Liger's sizing. This track's own byte-budget head (`HALO_GPT_OSS_FLCE`, 640 rows) keeps its path, so the lift serves the Liger path taken when that toggle is `0`. Measured on one RTX 3060 Ti (8 GiB) through the real `DistributedSFTTrainer` LoRA step, 24 steps, 3 interleaved repeats per side, head shapes at hidden 1,024, step-1 loss difference 0.0 on every shape: with `HALO_GPT_OSS_FLCE` on (vocabulary 201,088, 6 layers, 8 experts) the step runs 127.8 to 127.0 ms with peak 1.0000x, the same path either way; with it at `0` the step runs 537.1 to 353.8 ms (1.52x) at 24 layers with a peak 15.4 MiB higher (1.0042x), and 330.2 to 146.4 ms (2.26x) at 6 layers with 1.0119x. The extra peak is one 64-row logits slab, a fixed cost that is above 1.002x on an 8 GiB card.
- **Hastega v11 output and parallel checkpoint reads:** the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors (default 4, `1` reads one by one) on worker threads and installs them in plan order (`halo/model_loading/lazy_safetensors/materialization.py`).
- Both fused kernels require CUDA; setting either toggle to `0` and CPU runs take the stock path.
- Reductions run in FP32 and outputs return to the run dtype, so summation order differs from the stock path by BF16 rounding.
- Every optimization is controlled by an explicit `HALO_*` flag in `halo/env.py` and `agent-docs/reference/configuration-reference.md` for instant fallback to stock behavior.
- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `gpt-oss-20b-data-processing-cpu16`, gain 46.9158, 2849.6 to 133689.8 rows/s), measured on Hastega v11 and re-measured on Hastega v11 in Modal Wave 6. It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (405,808 bytes, under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`). Fallback compilation writes only to `TMPDIR` (never `HF_HOME`).
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `fd84877376d775bf9aa540cb1d31134d20dcd7f1ca3dd71e24e55b0a914b8baa`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `5d91546610994ab4c59954a444ca600727749016d185af7a8b4a8837ffecc1ec`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Reproducible build command: `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`
- **`int32` Arrow storage:** Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>` and read as bit-exact `torch.long` tensors by downstream collators.

## Result

Official complete `compare.py` CPU sweep of `gpt-oss-20b-data-processing-cpu16` (Hastega v11): 3 interleaved repeats per side on 16 pinned CPUs (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`), 0 failed checks, gain 105.4548 (2318.5 to 244498.8 rows/s). Measured on Modal, head `e81537d9d473a7ecb9126977d3570eb5479fa227`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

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

One cold launch of `gpt-oss-20b-data-processing-cpu16` on 16 pinned CPUs (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`), about 2 minutes. Full sweep: `python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

## Modularity Extra-Rows Table

Main gain is declared on the single primary row above (Amdahl end-to-end conversion `1 / (1 - p + p / s)` plus the 15-point relative step-time criterion, FAQ lines 280-303). Additional layers and cross-family modules carried on this branch are listed below as modularity evidence (FAQ lines 290 and 299):

| Layer / Family | Reference Row / Scope | Category | Evidence | Artifact / Reproduce |
| --- | --- | --- | --- | --- |
| Primary declared row | `gpt-oss-20b-data-processing-cpu16` | `data-processing` | 105.4548x geometric mean gain | `benchmarks/result.json` |
| Cross-family active-token FLCE & shared Halo modules | `halo/kernels/active_token_flce.py`, `halo/optimizers/adamw_bf16.py`, `halo/data/preprocessed/native_engine.cpp` | `modularity` | Shared across dense and MoE families (Qwen3, Gemma 4, GPT-OSS, Mistral/Ministral, Muse Glimmer, Nemotron 3.5, Inkling 2) | Registered `HALO_*` flags in `halo/env.py` |

## Numerical Differences Disclosure

All non-bit-identical numerical differences against the stock base commit are explicitly disclosed here (FAQ line 332):

- **Active-token gather and chunked linear cross-entropy (`bf16`):** Active tokens (`labels != -100`) are compacted before the vocab head projection and scored in chunks with `fp32` log-sum-exp / softcap reduction (`halo/kernels/active_token_flce.py` and family FLCE kernels). Floating-point summation order differs from full-sequence eager logits by `bf16` rounding while passing the reference kit's loss checks.
- **Fused MoE, norm, RoPE, attention, and optional `FP8` matmuls:** Fused Triton/CUDA kernels and optional low-precision (`bf16` / `fp8`) tensor-core matmuls alter accumulation order relative to the stock base commit (`db5cca3f`). Every optimization is guarded by a catalogued `HALO_*` flag in `halo/env.py`; setting the toggle to `0` restores the stock base path.
- **Hastega v11 native CPU tokenization and data processing:** Preserves bit-identical token IDs and exact `batch_digests` parity against the stock `hf` tokenizer path, storing `input_ids` and packed `seq_lengths` as Arrow `list<int32>`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- Local CPU workstation (PyTorch, `pytest`, `ruff 0.9.10`) for unit and Halo convention verification at `$0.00` cloud spend.
- **Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM):** Ran the official 3-repeat `compare.py` CPU benchmark for `gpt-oss-20b-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 46.9158).
- **Modal (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`):** Executed the official 3-repeat `compare.py` CPU sweep of `gpt-oss-20b-data-processing-cpu16` (16 pinned CPUs, gain 105.4548x, head `e81537d9d473`).

## Zero-Sync Mask, Raw-Stream Triton Launch, and Cached-Offset Grouped GEMM

- `halo/kernels/active_token_flce.py` and `halo/models/attention/sdpa_flex_sliding.py` precompute `mask_all_ones`, `mask_shape`, and `has_position_ids` on CPU before H2D transfer, short-circuit `transformers.masking_utils` all-ones checks without GPU-to-host syncs, and cache uniform sliding-window 4D SDPA masks and `BlockMask` objects.
- `halo/kernels/grouped_mm.py` and `halo/distributed/expert_parallel/families/gpt_oss.py` run a TorchScript single-stream and dual gate/up cached-offset loop (`grouped_mm_dual`) with pinned offset readback on pre-Hopper GPUs across all local experts while leaving SM90+ on native CUTLASS `F.grouped_mm`.
- `halo/kernels/fast_launch.py`, `halo/kernels/gpt_oss_wave8.py`, `halo/kernels/gpt_oss_flce.py`, `halo/kernels/fused_glu.py`, `halo/kernels/moe_permute.py`, and `halo/optimizers/adamw_bf16.py` use specialization-index and prebuilt `_fast_launch` cache keys, share one-hot expert-bias gradient matrices across MoE backward kernels, widen `_scale_fp32_kernel` to 4096-element blocks, and separate static `AdamWBF16` parameter layout from dynamic gradient offsets.
- Pilot 6-pair interleaved AB/BA on RTX 3060 Ti (`HALO_MOE_TRITON_GROUPED_MM=0`, 15-step deterministic max loss diff `0.00000000`, `0/122` router flips, 2/8-rank Gloo and SM90 `< 4.0x` cold-launch gate passed): `gptoss_moe_sft` `1.9699x` vs `db5cca3f` (`83.782 -> 42.531 ms`, `CI95=[1.9318, 2.0139]`, `6/6` wins; `1.1608x` over prior GPU stack, `49.761 -> 42.867 ms`, `6/6` wins) and `gptoss_v201k_s512` `1.9699x` vs `db5cca3f` (`71.907 -> 36.503 ms`, `CI95=[1.9529, 2.0201]`, `6/6` wins, peak `2471.7 -> 1777.5 MiB`; `1.0279x` over prior GPU stack, `37.127 -> 36.118 ms`, `6/6` wins).

## Wave 17 Full-GC Compliance and SM90 Hopper/Blackwell Kernels

- **Full gradient checkpointing compliance:** Deleted `1,109` lines of GC-skipping and sub-batching code (`halo/trainers/selective_uncheckpoint.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/loop/sub_batching.py`) and enforced `gradient_checkpointing_plan` default `"off"` in `halo/configs/script_arguments.py`, verified by `tests/cpu/trainers/test_full_gc_honored.py`.
- **SM90 FP8 Linear with deterministic checkpoint-recompute scales and zero-sync `grouped_mm`:** Added `halo/kernels/fp8_linear_sm90.py` (`HALO_SM90_FP8_LINEAR=1` default, catalogued in `agent-docs/reference/configuration-reference.md`, with bit-identical activation-checkpoint recompute scales for full-FT and frozen LoRA base weights) alongside zero-sync SM90 native CUTLASS `grouped_mm` (`native_fwd=576`, `offs_conversions=0`, `layout_copies=0`) in `halo/kernels/grouped_mm.py` and AST/runtime rank-uniform env verification (`tests/cpu/conventions/test_rank_uniform_env_coverage.py`, `tests/cpu/kernels/test_sm90_active_dispatch_gate.py`).
- **Trimmed diff budget and full-GC verification:** Non-prep `halo/` footprint trimmed to `3,502 / 4,800` lines (total stacked `halo/` diff `7,084 / 8,500`, `ruff 0.9.10` 0 errors, 204/204 hosted conventions, `136/136` unit tests). Single-GPU 6-pair interleaved AB/BA full-GC check vs `db5cca3f`: `1.4855x` median speedup (`57.226 -> 38.524 ms`, `CI95=[1.4316, 1.5019]`, `6/6` wins), 15-step BF16 parity `max_abs_diff=0.0` (`router_flips=0/180`), SM90 FP8 15-step parity `step1_diff_pct=0.00771%` (`mean_2_15_diff_pct=0.00189%`), and 2/8-rank Gloo uniformity PASS. Existing official `benchmarks/result.json` and `benchmarks/hastega_cpu_result.json` receipts remain unchanged until the Wave 17 H200 sweep completes.
