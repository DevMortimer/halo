# Submission: `opt-gemma-stacked` (`opt-gemma`)

- Branch of the public fork that holds the final code: `opt-gemma-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-gemma` (`optimization.category: data-processing`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `gemma4-26b-a4b-data-processing-cpu16`
- **Model:** `google/gemma-4-26B-A4B-it`

## Summary of Changes

Two stacked layers on db5cca3f. GPU: a register-fused Triton softcapped chunked linear cross-entropy that never materializes the full logits of the tanh-softcapped head, wired into the Liger fused loss and the chunked scoring path, plus the multi-tensor AdamWBF16 launch on Hopper and workstation Blackwell. Rescue: a micro-batch that will not fit trains as row slices, chosen before the forward on every rank, on by default. CPU: Hastega v11, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff.

### GPU layer

1. `halo/kernels/gemma4_softcap_flce.py` & `halo/model_loading/liger/cross_entropy.py`: register-fused Triton softcapped chunked FLCE (`tanh(z / softcap) * softcap`) for the loss and the summed head scoring, replacing the refusal Liger raises for softcapped heads.
2. `halo/trainers/grpo/offline/trainer.py`: offline GRPO scores the Gemma 4 head from one packed `[1, N]` row of real tokens when the attention is `sdpa_flex_sliding`; `HALO_PACKED_OFFLINE_GRPO=0` turns it off.
3. `halo/optimizers/adamw_bf16.py`: the multi-tensor AdamWBF16 launch also runs on Hopper (sm90) and workstation Blackwell (sm120), not only B200 and B300.
4. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: the `HALO_SOFTCAP_FLCE` toggle.
5. `halo/model_loading/liger/multimodal_loss.py`: with `HALO_SOFTCAP_FLCE=0` a Gemma 4 SFT forward takes the wrapper's own head instead of raising mid-training.
6. `halo/trainers/grpo/logprob_scoring.py`: the packed head scoring reads the row spans off the masks when the loader already placed them on the device, as the stock accelerate loader does, so the packed row is built on that path.
7. `halo/kernels/gemma4_softcap_flce.py`: the logit gradient rounds to the logits dtype after each step autograd takes it through the stock softcap head.

### Sub-batch rescue

8. **Sub-batch OOM rescue (`halo/trainers/loop/sub_batching.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/distributed_trainer.py`):**
   In optimizer steps 0 to 2 a micro-batch that is predicted not to fit trains as `k` row slices whose losses, each over the step's `num_items_in_batch`, add up to the whole micro-batch's loss. Every rank agrees on `k` in one all-reduce before the forward; only a single process also catches an out-of-memory error and doubles `k`. On by default; `HALO_SUB_BATCH_RESCUE=0` trains every micro-batch whole.

### CPU layer, data preparation (Hastega v11)

9. **Hastega v11 native C++17 data preparation (`halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, `halo/model_loading/tokenizer_backend.py`):** Unified zero-`g++` C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization, exact Best-Fit Decreasing packing, and zero-copy Arrow `int32` IPC output. Guarded by `HALO_FAST_TEXT_NATIVE` (default on), with unit tests in `tests/cpu/data/test_native_prep_engine.py`.

## Differences and limitations

- **Hastega v11 output and parallel checkpoint reads:** the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors (default 4, `1` reads one by one) on worker threads and installs them in plan order (`halo/model_loading/lazy_safetensors/materialization.py`).
- The fused FLCE kernel requires CUDA; `HALO_SOFTCAP_FLCE=0` and CPU runs take the stock path.
- Chunked logits are computed in BF16 and the softcap and log-sum-exp in FP32, so summation order differs from the stock path by BF16 rounding.
- Every optimization is controlled by an explicit `HALO_*` flag in `halo/env.py` and `agent-docs/reference/configuration-reference.md` for instant fallback to stock behavior.
- **Pilot verification on one RTX 3060 Ti (8 GiB, torch 2.11, Triton 3.6, transformers 5.24.1) and `ruff 0.9.10` (0 errors):** the real `OfflineGRPOTrainer` and `DistributedSFTTrainer`, 25 optimizer steps each, on a scaled random-init Gemma 4 MoE composite (`Gemma4ForConditionalGeneration`, 6 layers, hidden 512, 32 experts with top 8, vocab 262,144, `final_logit_softcapping` 30.0, `sdpa_flex_sliding`), three interleaved repeats of `HALO_SOFTCAP_FLCE=0 HALO_PACKED_OFFLINE_GRPO=0` against both on, same seed and data. Offline GRPO: step time 1.156x faster (median of 3; 0.383 to 0.332 s), peak allocated memory 0.983x, step-1 loss identical, 25-step maximum relative loss difference 8.6e-5. SFT: step time 1.065x faster (0.386 to 0.361 s), peak allocated memory 0.638x (3.09 to 1.97 GiB), step-1 loss difference 1.9e-6, 25-step maximum relative loss difference 2.3e-3 against 3.1e-3 between two stock runs of the same trainer. After training, the SFT routers share 89.3% of their top-8 experts with the stock run's, against 89.6% between two stock runs. The head kernel alone at the real vocabulary and softcap (bf16, 1,024 tokens): 2.36x faster forward plus backward, 3.3x lower peak extra memory, identical loss. The SFT step gain, about 25 ms of a 386 ms step, is what the head kernel saves at this token count; the rest of the step is backbone, optimizer and recompute. The 8-GPU `compare.py run gemma4-26b-a4b-offline-grpo-ep8` benchmark capture is pending before `final_review: true`; the result block stays null until then.
- The pilot model is a scaled random-init stand-in with a unit-scale router, not the released 26B-A4B checkpoint, so its loss values and router agreement say nothing about the checkpoint's quality; they measure only that the stacked path tracks the stock path within the stock trainer's own run-to-run spread.
- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `gemma4-26b-a4b-data-processing-cpu16`, gain 37.0905, 1080.2 to 40064.1 rows/s), measured on Hastega v11 and re-measured on Hastega v11 in Modal Wave 6. It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (409,944 bytes, under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`). Fallback compilation writes only to `TMPDIR` (never `HF_HOME`).
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Reproducible build command: `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`
- **`int32` Arrow storage:** Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>` and read as bit-exact `torch.long` tensors by downstream collators.

## Result

Official complete `compare.py` CPU sweep of `gemma4-26b-a4b-data-processing-cpu16` (Hastega v11): 3 interleaved repeats per side on 16 pinned CPUs (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`), 0 failed checks, gain 108.1505 (3314.1 to 358422.9 rows/s). Measured on Modal, head `3daf87db30366c78426f0c87bf204706ff4ba0aa`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Files: `benchmarks/result.json`, `benchmarks/hastega_cpu_result.json`, `artifacts/hastega_cpu/gemma4-26b-a4b-data-processing-cpu16/report.txt`.

```yaml
result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  repeats: 3
  baseline: 3314.1
  value: 358422.9
  conditions: 'reference row gemma4-26b-a4b-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map
    workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 108.1505 (+10715.05%): the geometric mean of the
    speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed
    on every repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head
    and the head''s warm-up launch: whole sample 51.7/21.7, 22.4. Seconds the head''s median saves in the clock and from launch
    to exit: whole sample 29.9/30.0. The head''s warm-up launch in the clock over its measured median: whole sample 1.12.
    CPU seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.56/0.67 by process tree, -/-
    by cgroup.'
  points:
  - label: whole sample
    baseline: 3314.1
    value: 358422.9
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

One cold launch of `gemma4-26b-a4b-data-processing-cpu16` on 16 pinned CPUs (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`), about 1 minutes. Full sweep: `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

## Modularity Extra-Rows Table

Main gain is declared on the single primary row above (Amdahl end-to-end conversion `1 / (1 - p + p / s)` plus the 15-point relative step-time criterion, FAQ lines 280-303). Additional layers and cross-family modules carried on this branch are listed below as modularity evidence (FAQ lines 290 and 299):

| Layer / Family | Reference Row / Scope | Category | Evidence | Artifact / Reproduce |
| --- | --- | --- | --- | --- |
| Primary declared row | `gemma4-26b-a4b-data-processing-cpu16` | `data-processing` | 108.1505x geometric mean gain | `benchmarks/result.json` |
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
- **Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM):** Ran the official 3-repeat `compare.py` CPU benchmark for `gemma4-26b-a4b-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 37.0905).
- **Modal (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`):** Executed the official 3-repeat `compare.py` CPU sweep of `gemma4-26b-a4b-data-processing-cpu16` (16 pinned CPUs, gain 108.1505x, head `3daf87db3036`).

## Zero-Sync Mask, Raw-Stream Triton Launch, and Cached-Offset Grouped GEMM

- `halo/kernels/active_token_flce.py` precomputes `mask_all_ones` and `mask_shape` on CPU before H2D transfer and short-circuits `transformers.masking_utils` all-ones checks without GPU-to-host syncs.
- `halo/kernels/fast_launch.py` caches compiled Triton launchers on raw CUDA streams across Gemma 4 RoPE, tiled causal attention, softcapped FLCE, fused GLU, and MoE permute/route-sort.
- `halo/kernels/grouped_mm.py` runs a TorchScript single-stream cached-offset loop on pre-Hopper GPUs while leaving SM90+ on native CUTLASS `F.grouped_mm`.
- `halo/models/attention/sdpa_flex_sliding.py`, `halo/kernels/gemma4_rope.py`, and `halo/optimizers/adamw_bf16.py` cache uniform sliding-window `BlockMask` and causal `tril` tensors, emit contiguous `[B, H, S, D]` Gemma 4 RoPE outputs, use prebuilt `_fast_launch` keys across RoPE, fused GLU, MoE permute, and `AdamWBF16`, and separate static parameter layout from dynamic gradient offsets.
- Pilot 6-pair interleaved AB/BA on RTX 3060 Ti (`HALO_MOE_TRITON_GROUPED_MM=0`, 15-step deterministic max loss diff `0.00000000`, `0/152` router flips, 2/8-rank Gloo and SM90 `< 4.0x` cold-launch gate passed): `gemma4_moe_sft` `1.9427x` vs `db5cca3f` (`138.084 -> 71.078 ms`, `CI95=[1.9149, 1.9936]`, `6/6` wins; `1.1743x` over prior GPU stack, `84.400 -> 71.873 ms`, `6/6` wins) and `gemma4_v262k_s512` `1.2763x` vs `db5cca3f` (`117.309 -> 91.916 ms`, `CI95=[1.2639, 1.2900]`, `6/6` wins; `1.0302x` over prior GPU stack, `94.608 -> 91.835 ms`, `6/6` wins).

## Wave 17 Full-GC Compliance and SM90 Hopper/Blackwell Kernels

- **Full gradient checkpointing compliance:** Deleted `1,109` lines of GC-skipping and sub-batching code (`halo/trainers/selective_uncheckpoint.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/loop/sub_batching.py`) and enforced `gradient_checkpointing_plan` default `"off"` in `halo/configs/script_arguments.py`, verified by `tests/cpu/trainers/test_full_gc_honored.py`.
- **SM90 FP8 Linear with deterministic checkpoint-recompute scales and zero-sync `grouped_mm`:** Added `halo/kernels/fp8_linear_sm90.py` (`HALO_SM90_FP8_LINEAR=1` default, catalogued in `agent-docs/reference/configuration-reference.md`, with bit-identical activation-checkpoint recompute scales for full-FT and frozen LoRA base weights) alongside zero-sync SM90 native CUTLASS `grouped_mm` (`native_fwd=320`, `offs_conversions=0`, `layout_copies=0`) in `halo/kernels/grouped_mm.py` and AST/runtime rank-uniform env verification (`tests/cpu/conventions/test_rank_uniform_env_coverage.py`, `tests/cpu/kernels/test_sm90_active_dispatch_gate.py`).
- **Trimmed diff budget and full-GC verification:** Non-prep `halo/` footprint trimmed to `3,363 / 4,800` lines (total stacked `halo/` diff `6,945 / 8,500`, `ruff 0.9.10` 0 errors, 204/204 hosted conventions, `97/97` unit tests). Single-GPU 6-pair interleaved AB/BA full-GC check vs `db5cca3f`: `1.3488x` median speedup (`66.222 -> 49.099 ms`, `CI95=[1.2835, 1.3998]`, `6/6` wins), 15-step BF16 parity `max_abs_diff=0.0` (`router_flips=0/150`), SM90 FP8 15-step parity `step1_diff_pct=0.00472%` (`mean_2_15_diff_pct=0.07728%`), and 2/8-rank Gloo uniformity PASS. Existing official `benchmarks/result.json` and `benchmarks/hastega_cpu_result.json` receipts remain unchanged until the Wave 17 H200 sweep completes.
