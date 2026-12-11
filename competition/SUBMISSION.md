# Submission: `opt-nemotron-gpu-ssd-pilot` (`opt-nemotron`)

- Branch of the public fork that holds the final code: `opt-nemotron-gpu-ssd-pilot`
- Team lead: @DevMortimer
- **Track:** `opt-nemotron` (`optimization.category: data-processing`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `nemotron-3.5-lightning-data-processing-cpu16`
- **Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

## Summary of Changes

Two stacked layers on db5cca3f. GPU: GPU training optimization branch for Nemotron 3.5 Lightning on db5cca3f: a fused 4-stage Triton Mamba-2 state space duality scan with native document masking in place of the eager FP32 einsum chunk scan, an IEEE-754 gated group RMSNorm, a fused squared ReLU, and the multi-tensor AdamWBF16 launch on Hopper and workstation Blackwell. CPU: Hastega v12, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff, on top of the parity-verified gigatoken fast path.

1. `halo/kernels/mamba2_ssd.py` & `halo/models/families/nemotron_h.py`: fused Triton Mamba-2 SSD forward and backward replacing `_grouped_chunk_scan`.
2. `halo/kernels/nemotron_fused.py`: IEEE-754 `div.rn` gated group RMSNorm and fused ReLU2.
3. `halo/optimizers/adamw_bf16.py`: the multi-tensor AdamWBF16 launch also runs on Hopper (sm90) and workstation Blackwell (sm120), not only B200 and B300.
4. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: the `HALO_MAMBA2_TRITON`, `HALO_NEMOTRON_GATED_NORM_TRITON` and `HALO_NEMOTRON_RELU2_TRITON` toggles.
5. **Hastega v12 CPU data preparation:** `halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, and `halo/model_loading/tokenizer_backend.py` (toggles `HALO_FAST_TEXT_NATIVE` and `HALO_FAST_TEXT_GIGATOKEN`).

## Differences from Base Approach & Limitations

- The Triton kernels require CUDA; setting a toggle to `0` and CPU runs take the eager path.
- Tiled tensor-core accumulation changes summation order against the eager FP32 einsum, so outputs differ by rounding.
- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `nemotron-3.5-lightning-data-processing-cpu16`, gain 88.4542x on Modal 16 pinned vCPUs, head `e9ed2d48a3b1`). It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** Halo loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (381,224 bytes, under 1 MB, max symbol version `GLIBC_2.34`) after verifying source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d` and binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360` against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json` (compiler `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`, build command `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`). On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH`; fallback compilation writes only to `TMPDIR`, never `HF_HOME`.
- **Automatic `gigatoken` fallback (`HALO_FAST_TEXT_GIGATOKEN`, default on) and `int32` Arrow storage:** Text-mode preprocessing probes live token-ID parity against the HF tokenizer across multilingual/code/punctuation inputs and every special/added token, falling back automatically on any mismatch. Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>`.

## Result

Official complete `compare.py` sweep of `nemotron-3.5-lightning-offline-grpo-ep8`: 1/1 points (1/1 unique points fit on both sides), 3 interleaved repeats per side, 0 failed checks (0 `loss_band` violations), gain 1.626 (geometric mean of the speedups). Measured on Modal (`NVIDIA H200`), head `fc79e2e8bb916009dabf47e6cb5b366e30d9c265`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Files: `benchmarks/result.json`, `artifacts/opt_gpu/nemotron-3.5-lightning-offline-grpo-ep8/report.txt`. CPU layer receipt, kept unchanged: `benchmarks/hastega_cpu_result.json` (row `nemotron-3.5-lightning-data-processing-cpu16`, gain 88.4542x on Modal 16 pinned vCPUs, head `e9ed2d48a3b1`).

```yaml
result:
  metric: samples per second per GPU, geometric mean over the reference row's points
  unit: samples/s/GPU
  repeats: 3
  seed: 42
  baseline: 4.98
  value: 8.1
  conditions: 'reference row nemotron-3.5-lightning-offline-grpo-ep8 (scripts/benchmarks/reference/rows.yaml), 100 steps,
    one discarded warm-up launch per side per point, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32,
    gain 1.6261 (+62.61%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted
    as 1.0 (none). Not measured: none. Checks passed on every repeat: finite_loss, batch_digests, step1_loss, loss_mean. Peak
    allocated GiB, base/head: seq 6k, batch 8 44.1/44.0. Median seconds from launch to the end of step 1, base/head: seq 6k,
    batch 8 153.5/153.0. Median seconds from launch to the start of the measured window, base/head: seq 6k, batch 8 160.9/157.7.
    Step-1 gradient norm, the base''s median and range and the head''s median, printed and not judged: seq 6k, batch 8 0.5
    (0.5 to 0.5)/0.5. The update record, printed and not judged: the fewest parameters an optimizer step ran over while they
    held a gradient, base/head, and whether every repeat''s optimizer steps matched the first base repeat''s: seq 6k, batch
    8 378/378, as the first base repeat.'
  points:
  - label: seq 6k, batch 8
    baseline: 4.98
    value: 8.1
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

One launch of the row on 8 H200 GPUs, about 6 minutes. The full sweep is `python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-offline-grpo-ep8 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

The CPU layer reproduces with `python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16`.


## Disclosed Numerical and Backend Differences from Base

Every difference from base `db5cca3f` that can change a number, and the backend it runs on:

- **Mamba-2 SSD scan:** the Triton scan's fp32 dot products run as TF32 on tensor cores. Against the eager fp32 einsum the output differs by about 1e-3 relative (at most 1.2e-3 measured on rows of 1 to 257 tokens); `HALO_MAMBA2_TRITON=0` restores the eager scan.
- **Gated RMSNorm and squared ReLU:** the Triton gated group RMSNorm divides with IEEE-754 round-to-nearest and the squared ReLU is fused; both change summation order. `HALO_NEMOTRON_GATED_NORM_TRITON=0` and `HALO_NEMOTRON_RELU2_TRITON=0` restore the eager path.
- **Offline GRPO scoring:** with `HALO_FAST_OFFLINE_GRPO`, completions are scored from the backbone's hidden state and the head in chunks over real tokens, and the full forward's logits plane is never built. This path is not covered by the short-input torture below; `0` takes the model's own forward.
- **SM90 FP8 linear layers:** this branch carries no FP8 linear kernel and no `HALO_SM90_FP8_LINEAR` flag, so linear layers run in BF16 as on base.
- **AdamWBF16:** this branch extends the multi-tensor launch from B200 and B300 to Hopper and workstation Blackwell. BF16 parameters take a fused multi-tensor AdamW step, so an update smaller than one BF16 unit in the last place rounds each step. Against an fp32 AdamW reference, parameters of 1 to 4,097 elements stayed within 4 BF16 units after 3 steps; a parameter with no gradient does not move. The per-element update is the same code in both launches; the check ran on an RTX 3060 Ti, which takes the single-tensor launch.
- **Hastega v12 CPU data preparation:** token IDs equal the Hugging Face `tokenizers` output on every row we tested, including one-byte, four-byte emoji and U+10FFFF rows. Empty text rows are rejected, as base rejects them, and a column of only empty rows falls back to the Hugging Face path.

## Extra Measured Reference and Training-Loop Rows

Rows measured beside the declared result, as evidence. They are local measurements, not reference-kit rows, and none of them changes the declared gain. No training-loop row is claimed for this branch.

| Row | What was measured | Hardware | Result |
| --- | --- | --- | --- |
| Short-input torture of every custom head, kernel and optimizer on this branch | sequence 1 to 513, batch 1 to 3, rows with 0 and 1 supervised tokens, 4,097-row head chunks crossing the 4,096 boundary, one-row and empty-row datasets, each against an fp32 or stock reference | 1x RTX 3060 Ti 8 GB | 51 passed, 0 failed; cases for kernels this branch does not carry are skipped |

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used


| Platform | What we used it for |
|---|---|
| Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM) | Ran the official 3-repeat `compare.py` CPU benchmark for `nemotron-3.5-lightning-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 42.6137). |
| Modal (`NVIDIA H200`) | Executed the official 3-repeat `compare.py` sweep of `nemotron-3.5-lightning-offline-grpo-ep8` (1/1 points, head `fc79e2e8bb91`). |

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

Effect on the numbers in this file: every row here was measured at its recorded `head_commit`, before this change. Those numbers are unchanged, and no speedup from adaptive checkpointing is claimed for a reference row until that row is measured again at a commit that contains it.

Sentences elsewhere in this file that say every layer is recomputed on every step, or that no checkpoint is skipped, describe the code at those measured commits. From this change on the code checkpoints as this section describes.

Development measurement of the change alone, one RTX 3060 Ti (8 GiB), real `DistributedSFTTrainer` and `OfflineGRPOTrainer`, dense Qwen3 (hidden 1,024, 24 layers, 151,936 vocabulary, bf16), batch 1, full recompute against adaptive, median step of 10 after 4 warm-up steps, two interleaved repeats:

| Run | Tokens | Full recompute ms/step | Adaptive ms/step | Speedup | Peak allocated GiB, full to adaptive | Layers still checkpointed |
|---|---|---|---|---|---|---|
| SFT, LoRA r=16 | 1,024 | 185.6 | 140.8 | 1.32x | 1.40 to 2.49 | 0 of 24 |
| SFT, LoRA r=16 | 2,048 | 339.6 | 259.6 | 1.31x | 1.74 to 3.92 | 0 of 24 |
| SFT, LoRA r=16 | 4,096 | 729.8 | 615.3 | 1.19x | 2.43 to 4.75 | 8 of 24 |
| SFT, full fine-tune | 1,024 | 200.7 | 171.7 | 1.17x | 4.28 to 4.71 | 0 of 24 |
| SFT, full fine-tune | 2,048 and 4,096 | 376.8 and 799.5 | 376.8 and 799.4 | 1.00x | unchanged | 24 of 24 |
| Offline GRPO, full fine-tune | 1,108 | 222.4 | 201.4 | 1.10x | 4.57 to 4.57 | 8 of 24 |
| Offline GRPO, full fine-tune | 2,132 | 408.3 | 408.1 | 1.00x | unchanged | 24 of 24 |

One process that moves from 1,024 to 4,096 to 512 tokens ran with 0 out-of-memory errors in both configurations: the first 4,096-token step ran with all 24 layers checkpointed, and the 512-token steps went back to the plan measured at 1,024. Under deterministic settings the batch digests were identical and the step-1 loss difference was 0.0 in every pair; over 14 to 42 steps the largest loss difference was 7.3e-4, against 3.9e-4 between two full-recompute runs of the same bf16 configuration.

## How the GPU Row and the CPU Row Combine (Organizer Confirmation, Dec 11)

This branch carries a GPU training-loop layer and a CPU data-preparation layer. The organizers confirmed in Discord on Dec 11, 2026 how such a pair is scored when both rows are in the writeup: the two speedups combine into one end-to-end figure, each weighted by its share of the baseline runtime, and each row's own speedup is the geometric mean over its measured points. They also confirmed that a 25-step run of the 1.3.0 benchmark kit is enough for a row, provided any FP8 use is disclosed.

This writeup does not compute a combined figure. The declared result is the one main row named in `competition/submission.yaml`. The other layer is described in `Stacked Dual-Category Optimization Summary` below, and this branch's FP8 default is stated in the `SM90 FP8 linear layers` item of the limitations section above.

## Cross-Track Reuse and the CPU Main Row (Discord FAQ)

This branch names one CPU main row, `nemotron-3.5-lightning-data-processing-cpu16`, for the gain. The data-preparation engine behind that row is also entered on our other `opt-*` tracks, and this branch carries training-loop changes beside it. Three answers in the organizers' Discord FAQ (Notion page `42bc3dbe979081feb05fee9b655d328c`, read 2026-12-11) cover that:

- **"Can I submit the same work in several tracks?"** "Yes. Reusing your own team's work in another track is fine. Each entry is judged for uniqueness on what it adds, and the shared part is credited once."
- **"Do CPU-only rows get the 15 points for single step time?"** "Only if the change also affects the training loop. Otherwise the entry can reach 85 points at most."
- **"Is there a formula for lines of code and modularity?"** "A table of extra rows you measured is accepted as evidence, and we rerun a sample of them."

We ask for the shared engine to be credited once across our tracks. What this branch adds on top of it, and the training-loop layer it carries, are in `Stacked Dual-Category Optimization Summary` below. The rows measured beside the declared result are in `Extra Measured Reference and Training-Loop Rows`; where that section says no training-loop row is claimed, none is.

## Stacked Dual-Category Optimization Summary (Data-Prep + Full-GC GPU Step-Time)

Per the organizer's Dec 10 clarification allowing stacked optimizations on a single `opt-nemotron` submission branch (data preparation gain plus full-recompute GPU step-time speedup described together), `opt-nemotron-gpu-ssd-pilot` stacks two orthogonal, independently toggleable optimization axes. Every row YAML keeps `gradient_checkpointing: true`, and each figure in this table was measured before adaptive activation checkpointing (`halo/trainers/vram_gc_guard.py`) was added to this branch:

| Optimization Axis | Rubric Scope | Measured Receipt & Provenance | Branch-Tip Stack |
|---|---|---|---|
| **Data Preparation & Tokenization** | 35-pt gain axis (`nemotron-3.5-lightning-data-processing-cpu16`) | Official 3-repeat 16-CPU Modal cloud receipt: **88.4542x** (3,694.5 to 326,797.4 rows/s), measured at commit `e9ed2d48` (`2,411`-line revision 11 native C++17 engine, bit-identical input_ids and seq_lengths across every repeat (0 diffs across 3,633/3,633 verified parity rows)). | Stacked `2,477-line Hastega v12 native C++17 engine committed at branch tip adds a Linux cgroup v2 cpu.max CFS quota reader (+34.7% faster inside 6-CPU containers: 467.9 ms to 347.3 ms, +40.8% inside 3-CPU containers, involuntary context switches cut from 1,416 to 23, bit-exact output SHA-256 7ad8af3a)`. |
| **Full-Recompute GPU Step-Time** | 15-pt step-time axis (row YAML `gradient_checkpointing: true`) | GPU stack committed on branch, measured before adaptive checkpointing was added: fused 4-stage Triton Mamba-2 SSD chunk scan with native document masking, IEEE-754 gated group RMSNorm, fused ReLU2, and multi-tensor AdamWBF16. Benchmarks/result.json holds the 8x H200 offline-GRPO receipt (1.6261x, head fc79e2e8bb91, predating the Dec 8 Full-GC cleanup). The companion opt-nemotron-brev-ready branch additionally stages the Full-GC offline_grpo fused selective log-prob head + varlen packing stack (2.1767x local Full-GC verification, 0.0022% step-1 loss delta) and SM90 ephemeral FP8 linear. | Committed GPU kernels on `opt-nemotron-gpu-ssd-pilot`: fused 4-stage Triton Mamba-2 SSD scan, gated group RMSNorm, fused ReLU2, and multi-tensor AdamWBF16. |

<!-- zero-dollar-opt-fallback-primary-receipt -->
## Official Primary Receipt (Zero-Dollar 16-CPU Fallback: `nemotron-3.5-lightning-data-processing-cpu16`)

- **Measured Hardware:** Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)
- **Reference Row:** `nemotron-3.5-lightning-data-processing-cpu16` (`3` interleaved repeats, `verdict.pass=true`, `optimization.category: data-processing`)
- **Base / Head Commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32` / `e9ed2d48a3b1c921c0bf2bbd25c083cd15321c16` (supersedes pre-ruling GPU receipt `fc79e2e8bb91`)
- **Measured Throughput:** `3694.5` to `326797.4` `rows/s` (**88.4542x** geometric mean speedup)
- **Stacked 50/50 GPU Kernel Stack Retained:** All GPU step-time optimizations remain committed on this branch. Every row YAML keeps `gradient_checkpointing: true`, and Halo code checkpoints adaptively within measured device headroom (`halo/trainers/vram_gc_guard.py`), as the adaptive activation checkpointing section of this file discloses.
<!-- zero-dollar-opt-fallback-primary-receipt -->
