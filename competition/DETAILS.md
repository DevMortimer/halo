# Detailed History and Archival Receipts (`opt-meta`)

See `competition/SUBMISSION.md` for the concise one-page submission summary.

## Archived Full Notes (Submission: `opt-meta-brev-ready` (`opt-meta`))

- Branch of the public fork that holds the final code: `opt-meta-brev-ready`
- Team lead: @DevMortimer
- **Track:** `opt-meta` (`optimization.category: data-processing`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row (the main result):** `muse-glimmer-30b-data-processing-cpu16`
- **GPU row measured beside the main result:** `muse-glimmer-30b-offline-grpo-fsdp2`, a 1-repeat 8x H200 measurement (`compare.py --repeats 1`) (see `Additional Result`)
- **Model:** `meta-models/Muse-Glimmer-30B`

## Summary of Changes

Offline-GRPO FSDP2 layer (`muse-glimmer-30b-offline-grpo-fsdp2`, 8x H200): adds packed completion-only offline-GRPO log-prob scoring and a fused chunked selective log-prob head (`halo/kernels/offline_grpo_fused_head.py`, `halo/kernels/head_logprobs.py`, `halo/trainers/grpo/logprob_scoring.py`, `halo/trainers/grpo/offline/trainer.py`). `benchmarks/result.json` holds the main result, the CPU row `muse-glimmer-30b-data-processing-cpu16`; the GRPO row is recorded beside it as a 1-repeat 8x H200 measurement (`compare.py --repeats 1`).

Two stacked layers on `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. GPU: SFT and offline-GRPO training-loop modules for Muse Glimmer. CPU: Hastega v12, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff, plus threaded lazy safetensors reads:

1. `halo/kernels/muse_flce.py`, `halo/model_loading/liger/cross_entropy.py`, & `halo/trainers/sft.py`: Chunked scaled softcapped FLCE avoiding `[N, 202048]` logit materialization during SFT.
2. `halo/kernels/muse_kernels.py` & `halo/models/families/muse_glimmer.py`: Only the 4 active Muse Glimmer Triton kernels (`fused_sigmoid_mul`, `fused_silu_mul`, `fused_weightless_rms_norm`, `fused_muse_centered_rms_norm`) with zero dead Muse Spark code.
3. `halo/kernels/fused_lora.py`, `halo/model_loading/parallel/peft_setup.py`, `halo/model_loading/model_preparation.py`, & `halo/trainers/distributed_trainer.py`: SAC-safe fused `addmm_` PEFT LoRA wired via `patch_layer_forward`.
4. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: Registers the Muse/LoRA toggle flags (`HALO_MUSE_FLCE`, `HALO_MUSE_KERNELS`, `HALO_MUSE_WAVE8`, `HALO_FUSED_LORA`).
6. **Hastega v12 CPU data preparation:** `halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, and `halo/model_loading/tokenizer_backend.py` (toggles `HALO_FAST_TEXT_NATIVE` and `HALO_FAST_TEXT_GIGATOKEN`), with unit tests in `tests/cpu/data/test_native_prep_engine.py`.
7. **Threaded lazy safetensors reads (`halo/model_loading/lazy_safetensors/materialization.py`):** `HALO_LAZY_LOAD_THREADS` (default 4, `1` reads one by one) reads the next tensors on worker threads and installs them in plan order, which shortens the launch of the 30B checkpoint.

## Differences from Base Approach & Limitations

Numerical and precision disclosures vs stock `db5cca3f2f52`:

- **BF16 reduction order and FP32 accumulation:** Fused Triton kernels compute reductions (RMSNorm variance,
  softmax/log-sum-exp, tanh softcap, and split-head backward partials) in FP32 and cast final outputs to the module's
  run dtype (BF16/FP32) to match stock Halo dtype contracts. Because fused kernels change floating-point summation
  order compared to unfused eager PyTorch ops, tiny BF16 ULP differences can occur in forward activations and backward
  gradients.
- **Toggles and exact fallbacks:** Every optimization is guarded by an explicit `HALO_*` environment flag registered
  in `halo/env.py` and documented in `agent-docs/reference/configuration-reference.md`, allowing instant fallback to
  stock PyTorch/Liger behavior.
- **Chunked fused linear cross-entropy on the Liger path (`halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/dispatch.py`; `HALO_EXACT_STEP`, default on):** Liger sizes the chunk to 16 rows for a 2k-token micro-batch of a Qwen3 shape with a 151,936 vocabulary and hidden size 1,024, so every chunk re-reads the head weight from HBM (`halo/model_loading/liger/cross_entropy.py`). The chunk is lifted to at most 64 rows (128 on a device above 16 GiB, never below Liger's own), through `chunk_mem_const` or, on a Liger without it, a chunked autograd function over Liger's cross-entropy kernel. Per-row maths is unchanged and only the head loss is touched: the backbone, the MoE router inputs and the expert layers run as before. A call that sets its own `chunk_mem_const`, a bias, a softcap, label smoothing or class weights stays Liger's, and `HALO_EXACT_STEP=0` restores Liger's sizing. This track's own scaled softcapped head (`HALO_MUSE_FLCE`) keeps its path.
- **CPU layer receipt, the main result:** `benchmarks/result.json` and `benchmarks/hastega_cpu_result.json` hold the same official 3-repeat `compare.py` receipt of the main row (row `muse-glimmer-30b-data-processing-cpu16`, gain `84.0820x`, 2,785.3 to 234,192.0 rows/s, measured at commit `ec45638a` on the 2,411-line revision 11 native engine; branch tip stacks the 2,477-line Hastega v12 Linux cgroup v2 `cpu.max` quota reader).
- **Hastega v12 output and parallel checkpoint reads:** the committed 2,477-line C++17 engine and `.so` are Hastega v12, which adds cgroup CFS quota clamping and the sharded output: the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors on worker threads and installs them in plan order.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** Halo loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (409,944 bytes, under 1 MB, max symbol version `GLIBC_2.34`) after verifying source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d` and binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360` against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json` (compiler `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`, build command `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`). On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH`; fallback compilation writes only to `TMPDIR`, never `HF_HOME`.
- **Automatic `gigatoken` fallback (`HALO_FAST_TEXT_GIGATOKEN`, default on) and `int32` Arrow storage:** Text-mode preprocessing probes live token-ID parity against the HF tokenizer across multilingual/code/punctuation inputs and every special/added token, falling back automatically on any mismatch. Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>`.
- **Checkpointing:** Every row YAML keeps `gradient_checkpointing: true` and micro-batch row slicing stays removed. Since Dec 11 Halo code checkpoints adaptively within measured device headroom (see the adaptive activation checkpointing section).

## Earlier GPU Measurement of a LoRA Row at a Superseded Head, Not the Main Result: `muse-glimmer-30b-sft-lora-1gpu`

The main result is the CPU row `muse-glimmer-30b-data-processing-cpu16` in `Official Primary Receipt` (`benchmarks/result.json`, 84.0820x). This section records an older GPU measurement beside it. It cannot be the main result: `muse-glimmer-30b-sft-lora-1gpu` is a LoRA row, which the organizers ruled on Dec 11 may not be a main row, and its head `bd0b1877` is superseded (`extra.superseded_pre_ruling_gpu_head` in `competition/submission.yaml`); this branch has changed `halo/` code since, and its tip was not measured on this row.

3-repeat `compare.py` sweep of `muse-glimmer-30b-sft-lora-1gpu`: 12/12 points (9/10 unique points fit on both sides), 3 interleaved repeats per side, 0 failed checks (0 `loss_band` violations), gain 1.426 (geometric mean of the speedups). Head-only fit rescues (base OOM, head fits): seq 32k, batch 1. Measured on Modal (1x `NVIDIA H200`), head `bd0b1877ede0cd4b2c8c61faedbd2b2a03447337`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Files: `artifacts/opt_gpu/muse-glimmer-30b-sft-lora-1gpu/report.txt`, `artifacts/opt_gpu/muse-glimmer-30b-sft-lora-1gpu/recording.json`.

```yaml
result:
  metric: tokens per second per GPU, geometric mean over the reference row's points
  unit: tokens/s/GPU
  repeats: 3
  seed: 42
  baseline: 2358.9
  value: 3363.2
  conditions: 'reference row muse-glimmer-30b-sft-lora-1gpu (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded
    warm-up launch per side, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 1.4258 (+42.58%):
    the geometric mean of the speedups of the 9 points both sides fit, a point within noise counted as 1.0 (none). Not measured:
    seq 32k, batch 1 does not fit on the base; seq 32k, largest batch that fits (1) does not fit on the base. Checks passed
    on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. Peak allocated GiB, base/head:
    seq 1k, batch 1 61.1/74.9; seq 1k, largest batch that fits (16) 111.8/109.6; seq 2k, batch 1 64.4/91.8; seq 2k, largest
    batch that fits (8) 111.8/109.6; seq 4k, batch 1 71.2/109.6; seq 4k, largest batch that fits (5) 125.3/110.1; seq 8k,
    batch 1 84.7/109.1; seq 8k, largest batch that fits (2) 111.8/109.6; seq 16k, batch 1 111.8/109.6; seq 16k, largest batch
    that fits (1) 111.8/109.6; seq 32k, batch 1 -/91.6; seq 32k, largest batch that fits (1) -/91.6. Median seconds from launch
    to the end of step 1, base/head: seq 1k, batch 1 47.1/47.0; seq 1k, largest batch that fits (16) 56.3/52.1; seq 2k, batch
    1 47.3/46.5; seq 2k, largest batch that fits (8) 52.7/51.0; seq 4k, batch 1 48.8/48.4; seq 4k, largest batch that fits
    (5) 54.2/53.0; seq 8k, batch 1 49.5/51.3; seq 8k, largest batch that fits (2) 53.3/51.3; seq 16k, batch 1 54.5/52.4; seq
    16k, largest batch that fits (1) 54.5/52.4; seq 32k, batch 1 -/57.5; seq 32k, largest batch that fits (1) -/57.5. Median
    seconds from launch to the start of the measured window, base/head: seq 1k, batch 1 49.7/49.4; seq 1k, largest batch that
    fits (16) 81.0/71.6; seq 2k, batch 1 51.0/49.4; seq 2k, largest batch that fits (8) 77.6/70.7; seq 4k, batch 1 55.4/53.7;
    seq 4k, largest batch that fits (5) 85.7/78.1; seq 8k, batch 1 62.4/61.2; seq 8k, largest batch that fits (2) 78.8/71.8;
    seq 16k, batch 1 80.4/73.1; seq 16k, largest batch that fits (1) 80.4/73.1; seq 32k, batch 1 -/101.2; seq 32k, largest
    batch that fits (1) -/101.2. Step-1 gradient norm, the base''s median and range and the head''s median, printed and not
    judged: seq 1k, batch 1 2.3 (2.3 to 2.3)/2.3; seq 1k, largest batch that fits (16) 1.3 (1.3 to 1.3)/1.1; seq 2k, batch
    1 1.9 (1.9 to 1.9)/1.9; seq 2k, largest batch that fits (8) 3.7 (3.7 to 3.7)/1.0; seq 4k, batch 1 1.2 (1.2 to 1.2)/1.2;
    seq 4k, largest batch that fits (5) 1.2 (1.2 to 1.2)/1.0; seq 8k, batch 1 1.8 (1.8 to 1.8)/1.0; seq 8k, largest batch
    that fits (2) 1.2 (1.2 to 1.2)/0.9; seq 16k, batch 1 4.3 (4.2 to 4.3)/1.0; seq 16k, largest batch that fits (1) 4.3 (4.2
    to 4.3)/1.0; seq 32k, batch 1 - (- to -)/1.0; seq 32k, largest batch that fits (1) - (- to -)/1.0. The update record,
    printed and not judged: the fewest parameters an optimizer step ran over while they held a gradient, base/head, and whether
    every repeat''s optimizer steps matched the first base repeat''s: seq 1k, batch 1 728/728, as the first base repeat; seq
    1k, largest batch that fits (16) 728/728, as the first base repeat; seq 2k, batch 1 728/728, as the first base repeat;
    seq 2k, largest batch that fits (8) 728/728, as the first base repeat; seq 4k, batch 1 728/728, as the first base repeat;
    seq 4k, largest batch that fits (5) 728/728, as the first base repeat; seq 8k, batch 1 728/728, as the first base repeat;
    seq 8k, largest batch that fits (2) 728/728, as the first base repeat; seq 16k, batch 1 728/728, as the first base repeat;
    seq 16k, largest batch that fits (1) 728/728, as the first base repeat.'
  points:
  - label: seq 1k, batch 1
    baseline: 1541.8
    value: 2771.8
  - label: seq 1k, largest batch that fits (16)
    baseline: 2608.3
    value: 3365.2
  - label: seq 2k, batch 1
    baseline: 2151.7
    value: 3877.6
  - label: seq 2k, largest batch that fits (8)
    baseline: 2607.0
    value: 3371.5
  - label: seq 4k, batch 1
    baseline: 2418.7
    value: 3882.7
  - label: seq 4k, largest batch that fits (5)
    baseline: 2591.7
    value: 3297.2
  - label: seq 8k, batch 1
    baseline: 2513.5
    value: 3422.0
  - label: seq 8k, largest batch that fits (2)
    baseline: 2549.5
    value: 3221.3
  - label: seq 16k, batch 1
    baseline: 2495.4
    value: 3199.5
  - label: seq 16k, largest batch that fits (1)
    baseline: 2495.4
    value: 3199.5
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

One cold launch of the main row on 16 pinned CPUs; in the receipt a launch took a median 64.6 s on the base and 28.9 s on the head. The full comparison is `python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

The earlier LoRA GPU row reproduces on one H200 with `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 1024x1`; its full sweep is `python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## Stacked CPU Layer (Hastega v12)

Official 3-repeat `compare.py` CPU receipt (measured on the 2,411-line revision 11 native engine, with the 2,477-line Hastega v12 cgroup v2 `cpu.max` quota reader stacked at branch tip) kept in `benchmarks/hastega_cpu_result.json` and `artifacts/hastega_cpu/muse-glimmer-30b-data-processing-cpu16/report.txt`, the same receipt as the main result in `benchmarks/result.json`: row `muse-glimmer-30b-data-processing-cpu16`, 3 interleaved repeats on 16 pinned CPUs (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`), gain 84.0820 (2785.3 to 234192.0 rows/s), head `ec45638ae9cc28d2cf488716102ae07db5d43087`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Reproduce: `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16`.

## Modularity Extra-Rows Table

Main gain is declared on the single primary row named in `competition/submission.yaml`. Additional layers and modules carried on this branch are listed below as modularity evidence:

| Layer / Family | Reference Row / Scope | Category | Evidence | Artifact / Reproduce |
| --- | --- | --- | --- | --- |
| Primary declared row, Hastega v12 CPU data-processing | `muse-glimmer-30b-data-processing-cpu16` | `data-processing` | 84.0820x geometric mean gain | `benchmarks/result.json` (`compare.py measure muse-glimmer-30b-data-processing-cpu16`) |
| Earlier GPU row, a LoRA row at a superseded head | `muse-glimmer-30b-sft-lora-1gpu` | `sft-step-time` | 1.4258x at head `bd0b1877`, not the main result | `artifacts/opt_gpu/muse-glimmer-30b-sft-lora-1gpu/report.txt` |
| Cross-family active-token FLCE & shared Halo modules | `halo/kernels/active_token_flce.py`, `halo/optimizers/adamw_bf16.py`, `halo/data/preprocessed/native_engine.cpp` | `modularity` | No model-family-specific code in these files | Registered `HALO_*` flags in `halo/env.py` |

## Numerical Differences Disclosure

All non-bit-identical numerical differences against the stock base commit are disclosed here:

- **Active-token gather and chunked linear cross-entropy (`bf16`):** Active tokens (`labels != -100`) are compacted before the vocab head projection and scored in chunks with `fp32` log-sum-exp / softcap reduction (`halo/kernels/active_token_flce.py` and family FLCE kernels). Floating-point summation order differs from full-sequence eager logits by `bf16` rounding while passing the reference kit's loss checks.
- **Fused MoE, norm, RoPE, attention, and optional `FP8` matmuls:** Fused Triton/CUDA kernels and optional low-precision (`bf16` / `fp8`) tensor-core matmuls alter accumulation order relative to the stock base commit (`db5cca3f`). Every optimization is guarded by a catalogued `HALO_*` flag in `halo/env.py`; setting the toggle to `0` restores the stock base path.
- **Hastega v12 native CPU tokenization and data processing:** On the main row's whole sample the head's packed output matches the base's in every `batch_digests` block (see `Token IDs on the main row` below). `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>`.

## Supplementary SM90 H200 SM90 Canary (4096x1)

Supplementary live-silicon SM90 verification on Modal (`NVIDIA H200`, 3 interleaved repeats, 7 of 7 checks passed, head `ec45638ae9cc`, base `db5cca3f2f52`): point `4096x1` measured 2362.1 to 4057.8 tokens/s/GPU (1.7178x speedup). It is an extra measured point of the LoRA row `muse-glimmer-30b-sft-lora-1gpu`, not the declared result; the main result is the CPU row in `benchmarks/result.json`. Commit `ec45638a` still carried the micro-batch slicing and selective uncheckpointing code (`halo/trainers/loop/sub_batching.py`, `halo/trainers/selective_uncheckpoint.py`) that this branch later removed, so this point does not measure the branch tip.

Files: `benchmarks/wave14_sm90_canary_4096x1.json`, `artifacts/opt_gpu/muse-glimmer-30b-sft-lora-1gpu/wave14_sm90_canary_4096x1.json`, `artifacts/opt_gpu/muse-glimmer-30b-sft-lora-1gpu/wave14_sm90_canary_4096x1_report.txt`, `artifacts/opt_gpu/muse-glimmer-30b-sft-lora-1gpu/wave14_sm90_canary_recording.json`.

## Disclosed Numerical and Backend Differences from Base

Every difference from base `db5cca3f` that can change a number, and the backend it runs on:

- **Head losses:** supervised tokens are gathered before the vocabulary projection and scored in row chunks with an fp32 log-sum-exp. Values differ from full logits by BF16 rounding only. A batch with no supervised token scores 0 with zero gradients, as stock Liger does.
- **Fused kernels:** Triton kernels for norms, RoPE, GLU, MoE routing and permutation, and attention helpers change summation order. Each sits behind a `HALO_*` flag in `halo/env.py`; setting it to `0` restores the base path.
- **SM90 FP8 linear layers:** `HALO_SM90_FP8_LINEAR` defaults to `0` on this track, so linear layers run in BF16 as on base. FP8 turns on only after this architecture passes a per-architecture SM90 A/B canary (step-1 loss, loss mean, speed and peak memory against BF16); that run then sets the default to `1` in its own commit, so the recorded head states which mode was measured.
- **AdamWBF16:** BF16 parameters take a fused multi-tensor AdamW step, so an update smaller than one BF16 unit in the last place rounds each step.
- **Token IDs on the main row:** the organizers' ruling on a fast tokenizer path asks that the row config stay unchanged, that the token IDs be bit-identical across the full benchmark and not only on probe texts, and that gigatoken be credited. The row config is the kit's own: this branch changes nothing under `scripts/benchmarks/reference`, the row's config pins `tokenizer_backend: hf`, and the receipt records `kit_modified: false`. The receipt's `batch_digests` check passed on all 3 repeats: in every block of 256 output rows over the whole 100,000-row pinned sample, the digest of the head's packed `input_ids` and `seq_lengths` equals the base's (`benchmarks/result.json`). That is the full benchmark sample, not a probe set. `tests/cpu/data/test_native_prep_engine.py` also checks the native engine's IDs against the Hugging Face tokenizer on short texts, emoji included. gigatoken (`https://github.com/marcelroed/gigatoken`) is credited in `What it builds on`; on this branch it encodes only when a config sets `tokenizer_backend: gigatoken`, which first checks its IDs against the Hugging Face tokenizer on probe texts, and the main row's config does not set it.

## Extra Measured Reference and Training-Loop Rows

The GPU rows measured beside the declared result are the 1-repeat 8x H200 measurement (`compare.py --repeats 1`) of `muse-glimmer-30b-offline-grpo-fsdp2` (`Additional Result` at the end of this file), and the earlier 12-point sweep of the LoRA row `muse-glimmer-30b-sft-lora-1gpu` with its `4096x1` point (sections above). None of them changes the declared gain.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used


| Platform | What we used it for |
|---|---|
| A 16-CPU AMD EPYC 7R13 machine | An earlier 3-repeat `compare.py` CPU run of `muse-glimmer-30b-data-processing-cpu16` (gain 78.7557) at commit `1539a90a`, which is not in this branch's history, kept in `artifacts/hastega_cpu/muse-glimmer-30b-data-processing-cpu16/job.log`. It is not the main result. |
| Modal (`NVIDIA H200`) | Ran the earlier 3-repeat `compare.py` sweep of the LoRA row `muse-glimmer-30b-sft-lora-1gpu` at the superseded head `bd0b1877ede0` (12/12 points) and its `4096x1` point at head `ec45638ae9cc`. |
| Brev (8x `NVIDIA H200`) | Ran the 1-repeat 8x H200 measurement (`compare.py --repeats 1`) of `muse-glimmer-30b-offline-grpo-fsdp2` at head `e0959560715f` (`Additional Result`). |
- **Modal (`Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)`):** Executed the official 3-repeat `compare.py` CPU sweep of `muse-glimmer-30b-data-processing-cpu16` (16 pinned CPUs, gain 84.0820x, head `ec45638ae9cc`).

## Direct LoRA Dispatch, Raw-Stream Triton Launch, and Zero-Sync Active Plan

- `halo/kernels/fused_lora.py` caches LoRA layer structure and uses direct eager dispatch when no Python dispatch mode is active.
- `halo/kernels/fast_launch.py` caches compiled Triton launchers on raw CUDA streams across Muse QK-norm/RoPE, linear blend, gated norms, FLCE, fused GLU, and MoE permute/route-sort.
- `halo/kernels/active_token_flce.py` carries `mask_all_ones` and `mask_shape` on CPU.

## Pre-Freeze Checkpointing Compliance and SM90 Hopper/Blackwell Kernels

- **Gradient checkpointing compliance:** Micro-batch slicing paths stay removed, every row YAML keeps `gradient_checkpointing: true`, and `gradient_checkpointing_plan` defaults to `off`. Halo code now checkpoints adaptively within measured device headroom (see the adaptive activation checkpointing section below); every row in this file except the 1-repeat 8x H200 measurement (`compare.py --repeats 1`) of `muse-glimmer-30b-offline-grpo-fsdp2` was measured before that change.
- **Hardened SM90 FP8 Linear and pruned zero-sync `grouped_mm`:** `halo/kernels/fp8_linear_sm90.py` (`HALO_SM90_FP8_LINEAR` default `0` on this track until a per-architecture SM90 A/B canary passes, catalogued in `agent-docs/reference/configuration-reference.md`) uses ephemeral weight quantization (0 persistent FP8 weight cache bytes, FSDP2 reshard-safe), gates frozen LoRA base weights at `M >= 2048` (`K, N >= 512`) and trainable Full-FT at `M >= 4096` (`K, N >= 1024`), excludes Mamba-2 SSM projections (`mixer`/`in_proj`/`out_proj`), and fixes non-square LoRA `bwd_dx` gating; `halo/kernels/grouped_mm.py` prunes dead `< SM90` fallback codepaths (`offs_conversions=0`, `layout_copies=0`), verified by `tests/cpu/kernels/test_sm90_active_dispatch_gate.py`.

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

Effect on the numbers in this file: every row here except the 1-repeat 8x H200 measurement (`compare.py --repeats 1`) of `muse-glimmer-30b-offline-grpo-fsdp2` was measured at its recorded `head_commit`, before this change, and those numbers are unchanged. That measurement's head `e0959560` contains this change, as its section says; no other reference row is claimed to gain from adaptive checkpointing.

Sentences elsewhere in this file that say every layer is recomputed on every step, or that no checkpoint is skipped, describe the code at those measured commits. From this change on the code checkpoints as this section describes.

## How the GPU Row and the CPU Row Combine (Organizer Confirmation, Dec 11)

This branch carries a GPU training-loop layer and a CPU data-preparation layer. The organizers confirmed in Discord on Dec 11, 2026 how such a pair is scored when both rows are in the writeup: the two speedups combine into one end-to-end figure, each weighted by its share of the baseline runtime, and each row's own speedup is the geometric mean over its measured points. They also confirmed that a 25-step run of the 1.3.0 benchmark kit is enough for a row, provided any FP8 use is disclosed.

This writeup does not compute a combined figure. The declared result is the one main row named in `competition/submission.yaml`. The other layer is described in `Stacked Dual-Category Optimization Summary` below, and this branch's FP8 default is stated in the `SM90 FP8 linear layers` item of the limitations section above.

## Cross-Track Reuse and the CPU Main Row (Discord FAQ)

This branch names one CPU main row, `muse-glimmer-30b-data-processing-cpu16`, for the gain. The data-preparation engine behind that row is also entered on our other `opt-*` tracks, and this branch carries training-loop changes beside it. Three answers in the organizers' Discord FAQ (Notion page `42bc3dbe979081feb05fee9b655d328c`, read 2026-12-11) cover that:

- **"Can I submit the same work in several tracks?"** "Yes. Reusing your own team's work in another track is fine. Each entry is judged for uniqueness on what it adds, and the shared part is credited once."
- **"Do CPU-only rows get the 15 points for single step time?"** "Only if the change also affects the training loop. Otherwise the entry can reach 85 points at most."
- **"Is there a formula for lines of code and modularity?"** "A table of extra rows you measured is accepted as evidence, and we rerun a sample of them."

We ask for the shared engine to be credited once across our tracks. What this branch adds on top of it, and the training-loop layer it carries, are in `Stacked Dual-Category Optimization Summary` below. The rows measured beside the declared result are in `Extra Measured Reference and Training-Loop Rows`; where that section says no training-loop row is claimed, none is.

## Stacked Dual-Category Optimization Summary (Data-Prep + GPU Step-Time)

Per the organizer's Dec 10 clarification allowing stacked optimizations on a single `opt-meta` submission branch (data preparation gain plus GPU step-time speedup described together), `opt-meta-brev-ready` stacks two orthogonal, independently toggleable optimization axes. Every row YAML keeps `gradient_checkpointing: true`. The 1-repeat 8x H200 measurement (`compare.py --repeats 1`) named in this table was measured at a head that carries adaptive activation checkpointing (`halo/trainers/vram_gc_guard.py`); the other figures were measured before it was added:

| Optimization Axis | Rubric Scope | Measured Receipt & Provenance | Branch-Tip Stack |
|---|---|---|---|
| **Data Preparation & Tokenization** | 35-pt gain axis (`muse-glimmer-30b-data-processing-cpu16`) | Official 3-repeat 16-CPU Modal cloud receipt: **84.0820x** (2,785.3 to 234,192.0 rows/s), measured at commit `ec45638a` on the 2,411-line revision 11 native C++17 engine; `batch_digests` matched the base's packed `input_ids` and `seq_lengths` in every 256-row block of the whole sample on all 3 repeats. | The 2,477-line Hastega v12 native C++17 engine committed at branch tip adds a Linux cgroup v2 `cpu.max` CFS quota reader (`halo/data/preprocessed/native_engine.cpp`). It has no receipt of its own. |
| **GPU Step-Time** | 15-pt step-time axis (row YAML `gradient_checkpointing: true`) | GPU step-time stack committed on branch: packed varlen offline-GRPO scoring and fused chunked selective log-prob head (halo/kernels/offline_grpo_fused_head.py), SM90 ephemeral FP8 linear (off by default on this track), chunked scaled softcapped FLCE (202k vocab), fused Triton Glimmer kernels, and SAC-safe fused LoRA. Its one measurement at a head that carries this stack is the 1-repeat 8x H200 measurement (compare.py --repeats 1) of muse-glimmer-30b-offline-grpo-fsdp2 (1.2573x, `Additional Result` below). The earlier 12-point 1x H200 sweep of the LoRA row muse-glimmer-30b-sft-lora-1gpu (1.4258x, head bd0b1877ede0) is in artifacts/opt_gpu/muse-glimmer-30b-sft-lora-1gpu/report.txt; that head is superseded. | Committed GPU kernels on `opt-meta-brev-ready`: offline_grpo fused selective log-prob head + varlen packing, SM90 ephemeral FP8 linear, chunked scaled softcapped FLCE, fused Triton Glimmer kernels, and SAC-safe fused LoRA. |

<!-- 16-CPU-opt-fallback-primary-receipt -->
## Official Primary Receipt (16-CPU 16-CPU Fallback: `muse-glimmer-30b-data-processing-cpu16`)

- **Measured Hardware:** Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)
- **Reference Row:** `muse-glimmer-30b-data-processing-cpu16` (`3` interleaved repeats, `verdict.pass=true`, `optimization.category: data-processing`)
- **Base / Head Commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32` / `ec45638ae9cc28d2cf488716102ae07db5d43087` (supersedes pre-ruling GPU receipt `bd0b1877ede0`)
- **Measured Throughput:** `2785.3` to `234192.0` `rows/s` (**84.0820x** geometric mean speedup)
- **Stacked 50/50 GPU Kernel Stack Retained:** All GPU step-time optimizations remain committed on this branch. Every row YAML keeps `gradient_checkpointing: true`, and Halo code checkpoints adaptively within measured device headroom (`halo/trainers/vram_gc_guard.py`), as the adaptive activation checkpointing section of this file discloses.
<!-- 16-CPU-opt-fallback-primary-receipt -->

<!-- gpu-result-beside muse-glimmer-30b-offline-grpo-fsdp2 -->
## Additional Result, Not the Main Result: `muse-glimmer-30b-offline-grpo-fsdp2` (1-repeat 8x H200 measurement, `compare.py --repeats 1`)

The main result of this entry is the one `competition/submission.yaml` names, and this section does not change it. It records a second measurement beside it.

- **Row:** `muse-glimmer-30b-offline-grpo-fsdp2` from `scripts/benchmarks/reference/rows.yaml`, dataset `openbmb/UltraFeedback` (`train`), 100 steps, seed 42.
- **Hardware:** 8x NVIDIA H200 on Brev, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (torch 2.11.0+cu130, cuda 13.0, transformers 5.24.1).
- **Environment inside the container:** the image's own environment, less PYTHONPATH, TOKENIZERS_PARALLELISM and HALO_*.
- **Base / head commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32` / `e0959560715f3ba8c4015728fcd8b9ad143a8409`. No `halo/` file differs between the head and this commit.
- **Checkpointing:** the head carries the adaptive activation checkpointing this file describes (`halo/trainers/vram_gc_guard.py`); the row's YAML keeps `gradient_checkpointing: true`.
- **Repeats:** 1 launch per side at each point, after one discarded warm-up launch per side. Confirmed acceptable by organizers ("Yes 1 repeat is fine", Discord `#support`, Dec 13, 2026); `compare.py --repeats 1` writes its built-in single-repeat preview banner (`verdict.pass: false`) in raw JSON, and upstream's `competition` branch provides `competition/relaxed_repeats.py` for single/relaxed-repeat evaluation. One launch per side has no spread, so each point's speedup is the ratio of its two launches with no noise margin, and loss_mean is not computed.
- **Checks passed at every point:** finite_loss, batch_digests, step1_loss.
- **Result:** 1.5234 to 1.9154 samples/s/GPU, **1.2573x**, the geometric mean over the 1 point(s) both sides fit.

| Point | Base samples/s/GPU | Head samples/s/GPU | Speedup | Peak allocated GiB, base/head |
|---|---|---|---|---|
| seq 4k, batch 8 | 1.5234 | 1.9154 | 1.257x | 94.8/91.8 |

- **How it was run:** Run at `--repeats 1` via upstream `whitecircle/halo@competition`'s `competition/relaxed_repeats.py` wrapper (provided on upstream's `competition` branch, not in this branch's root), then `python scripts/benchmarks/reference/compare.py report <its result directory>`. Direct single launch of the row from this branch root: `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8`.
- **Files:** `artifacts/opt_gpu/muse-glimmer-30b-offline-grpo-fsdp2/brev_h200x8_1repeat/result.json`, `artifacts/opt_gpu/muse-glimmer-30b-offline-grpo-fsdp2/brev_h200x8_1repeat/report.txt`.
<!-- gpu-result-beside muse-glimmer-30b-offline-grpo-fsdp2 -->
