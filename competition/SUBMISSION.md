# Submission: `opt-inkling-gpu-sft-v2` (`opt-inkling`)

- **Branch:** `opt-inkling-gpu-sft-v2`
- Team lead: @DevMortimer
- **Track:** `opt-inkling` (`optimization.category: data-processing`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Measured code commit:** `5255aa24df2e210151e9666db835fb6f88df3d4c`
- **Reference row:** `inkling2-small-data-processing-cpu16`
- **Model of the main row:** `thinkingmachines/Inkling-2-Small` (`885d78bfca61a7e9a498e33cfa7ad35850533b8c`), whose tokenizer the CPU row uses
- **Model of the GPU measurements:** `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)

## Summary of Changes

1. `halo/kernels/inkling2_fused.py` & `halo/models/families/inkling2.py`: Fused Triton kernels for block/message attention residuals, message gate dual-RMSNorm + tanh blend, static and dynamic causal short convolutions, and chunked softcapped head FLCE. All three reciprocal-square-root normalization sites use `tl.div_rn(1.0, tl.sqrt_rn(x))` so recurrent loop routing does not drift from stock PyTorch FP32. Added top-k expert index replay during activation checkpoint recompute.
2. `halo/distributed/expert_parallel/families/inkling2.py` & `halo/kernels/fused_glu.py`: Fused Triton softcapped SwiGLU wired onto `db5cca3f`'s `EPFrozenBankMixin`.
4. `halo/kernels/fused_lora.py`, `halo/model_loading/parallel/peft_setup.py`, & `halo/trainers/distributed_trainer.py`: SAC-safe fused `addmm_` PEFT vanilla LoRA wired through `patch_layer_forward`.
5. `halo/env.py`, `agent-docs/reference/configuration-reference.md`, & `tests/cpu/models/test_inkling2_router_replay.py`: Registers the Inkling-2 environment toggles (`HALO_FUSED_LORA`, `HALO_INKLING2_FUSED_ATTN_RES`, `HALO_INKLING2_FUSED_HEAD`, `HALO_INKLING2_FUSED_MESSAGE_GATE`, `HALO_INKLING2_ROUTER_REPLAY`, `HALO_INKLING2_FUSED_SHORT_CONV`) and unit tests for router replay, a checkpoint recompute that is never skipped, and `tl.div_rn` usage.

## Differences and limitations

- **FP32 reduction order and fallback toggles:** Fused Triton kernels accumulate reductions in FP32 and cast outputs back to module dtype (`BF16`/`FP32`), which can still introduce tiny BF16 ULP differences in non-`rsqrt` sums. Setting any of the 6 registered `HALO_*` toggles above to `0` restores the stock PyTorch/Liger path.
- **Target hardware:** Triton kernels target NVIDIA Ampere, Hopper, and Blackwell GPUs; CPU execution falls back to stock PyTorch.

## Result

Official `compare.py` run of the CPU data-preparation row `inkling2-small-data-processing-cpu16`: 1 of 1 points, 3 interleaved repeats per side, 0 failed checks, gain 91.2847 (3803.7 to 347222.2 rows/s). Measured on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class) with 16 map workers pinned to CPUs 0-15 and no GPU, head `5255aa24df2e210151e9666db835fb6f88df3d4c`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. `run.hardware` is empty in `competition/submission.yaml` because the row is CPU-only.

Files: `benchmarks/result.json` (the same receipt as `benchmarks/hastega_cpu_result.json`), `artifacts/hastega_cpu/inkling2-small-data-processing-cpu16/report.txt`.

```yaml
result:
  metric: rows per second over the whole pinned text sample, on 16 pinned CPUs
  unit: rows/s
  baseline: 3803.7
  value: 347222.2
  repeats: 3
  seed: null
  conditions: 'reference row inkling2-small-data-processing-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map
    workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved
    repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 91.2847 (+9028.47%): the geometric mean of the speedups
    of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every
    repeat: inputs, batch_digests, cold_launches, whole_launch. Seconds from launch to exit, the median base/head and the
    head''s warm-up launch: whole sample 45.5/20.8, 21.0. Seconds the head''s median saves in the clock and from launch to
    exit: whole sample 26.0/24.7. The head''s warm-up launch in the clock over its measured median: whole sample 1.16. CPU
    seconds in the clock per pinned CPU and second, the median base/head: whole sample 0.66/0.66 by process tree, -/- by cgroup.'
  points:
  - label: whole sample
    baseline: 3803.7
    value: 347222.2
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

One cold launch of the row on 16 pinned CPUs, no GPU; in the receipt a launch took a median 45.5 s on the base and 20.8 s on the head. The full comparison is `python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

The extra measured GPU row reproduces on one H200 with `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`; one launch of one point is `python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1`.

## Stacked CPU Layer (Hastega v12)

Official 3-repeat `compare.py` CPU receipt kept in `benchmarks/hastega_cpu_result.json` (measured at commit `5255aa24` on the 2,411-line revision 11 native engine; branch tip stacks the 2,477-line Hastega v12 engine with Linux cgroup v2 `cpu.max` quota clamping) (row `inkling2-small-data-processing-cpu16`, gain `91.2847x`, `3803.7` to `347222.2` rows/s, head `5255aa24df2e`). Prebuilt `halo_native_prep_linux_x86_64.so` (`409,944` bytes, binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`, source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`) is verified against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`.

## Supplementary Wave 14 H200 SM90 Canary (4096x1)

Supplementary live-silicon SM90 verification on Modal (`NVIDIA H200`, 3 interleaved repeats, 7 of 7 checks passed, head `5255aa24df2e`, base `db5cca3f2f52`): point `4096x1` measured 2668.4 to 5983.1 tokens/s/GPU (2.2422x speedup). It is an extra measured point of the LoRA row `inkling2-mini-sft-lora-1gpu`, not the declared result. Commit `5255aa24` still carried budgeted selective activation checkpointing on the looped layers (`HALO_INKLING2_LOOP_BUDGET_SAC`, on by default in its `halo/env.py`, removed later in commit `b9950793`) and the micro-batch slicing and selective uncheckpointing code (`halo/trainers/loop/sub_batching.py`, `halo/trainers/selective_uncheckpoint.py`), so this point does not measure the branch tip.

Files: `benchmarks/wave14_sm90_canary_4096x1.json`, `artifacts/opt_gpu/inkling2-mini-sft-lora-1gpu/wave14_sm90_canary_4096x1.json`, `artifacts/opt_gpu/inkling2-mini-sft-lora-1gpu/wave14_sm90_canary_4096x1_report.txt`, `artifacts/opt_gpu/inkling2-mini-sft-lora-1gpu/wave14_sm90_canary_recording.json`.

## Disclosed Numerical and Backend Differences from Base

Every difference from base `db5cca3f` that can change a number, and the backend it runs on:

- **Head losses:** Inkling-2's chunked softcapped cross-entropy (`HALO_INKLING2_FUSED_HEAD`) runs the linear layer, vocabulary slice, fp32 tanh softcap and loss in row chunks and never builds the full logits plane. Values differ from full logits by BF16 rounding only. A batch with no supervised token scores 0 with zero gradients, as stock Liger does.
- **Fused kernels:** the Triton attention residual (`HALO_INKLING2_FUSED_ATTN_RES`), message gate (`HALO_INKLING2_FUSED_MESSAGE_GATE`), causal short convolution (`HALO_INKLING2_FUSED_SHORT_CONV`), softcapped SiLU GLU and the fused PEFT LoRA layers (`HALO_FUSED_LORA`) change summation order; setting the flag to `0` restores the base path.
- **Router replay:** with `HALO_INKLING2_ROUTER_REPLAY`, a checkpoint recompute reuses the first pass's top-k expert indices instead of ranking again; `0` ranks again.
- **SM90 FP8 linear layers:** this branch carries no FP8 linear kernel and no `HALO_SM90_FP8_LINEAR` flag, so linear layers run in BF16 as on base.
- **Optimizer:** this branch changes nothing under `halo/optimizers`, so the AdamW step is base's.
- **Token IDs on the main row:** the organizers' ruling on a fast tokenizer path asks that the row config stay unchanged, that the token IDs be bit-identical across the full benchmark and not only on probe texts, and that gigatoken be credited. The row config is the kit's own: this branch changes nothing under `scripts/benchmarks/reference`, the row's config pins `tokenizer_backend: hf`, and the receipt records `kit_modified: false`. The receipt's `batch_digests` check passed on all 3 repeats: in every block of 256 output rows over the whole 100,000-row pinned sample, the digest of the head's packed `input_ids` and `seq_lengths` equals the base's (`benchmarks/result.json`). That is the full benchmark sample, not a probe set. gigatoken (`https://github.com/marcelroed/gigatoken`) is credited in `builds_on` of `competition/submission.yaml`; on this branch it encodes only when a config sets `tokenizer_backend: gigatoken`, which first checks its IDs against the Hugging Face tokenizer on probe texts, and the main row's config does not set it.

## Extra Measured Reference and Training-Loop Rows

Rows measured beside the declared result, as evidence for the training-loop layer this branch carries. None of them changes the declared gain. Both are reference-kit runs of `inkling2-mini-sft-lora-1gpu`, a LoRA row, which cannot be a main row (see `Main Row and the LoRA Ruling`).

| Row | What was measured | Hardware | Result |
| --- | --- | --- | --- |
| `inkling2-mini-sft-lora-1gpu`, official sweep of 12 points | `compare.py run`, 3 interleaved repeats per side, 9 points fit on both sides, 0 failed checks, at commit `2417b87c27d2`; that commit carried budgeted selective activation checkpointing on the looped layers (`HALO_INKLING2_LOOP_BUDGET_SAC`, on by default, removed later in commit `b9950793`), so it does not measure the branch tip | 1x H200 (Modal) | 2424.6 to 4124.1 tokens/s/GPU, gain 1.7009; `artifacts/opt_gpu/inkling2-mini-sft-lora-1gpu/report.txt` |
| `inkling2-mini-sft-lora-1gpu`, point `4096x1` | `compare.py`, 3 interleaved repeats, 7 of 7 checks passed, at commit `5255aa24df2e`, which also carried `HALO_INKLING2_LOOP_BUDGET_SAC` on by default, so it does not measure the branch tip | 1x H200 (Modal) | 2668.4 to 5983.1 tokens/s/GPU, 2.2422x; `benchmarks/wave14_sm90_canary_4096x1.json` |

## Platforms used


| Platform | What we used it for |
|---|---|
| Google Colab (`Tesla T4`, CUDA 13.0, Triton 3.8.0) | Verified exhaustive `16,777,216`-element PTX `div.rn.f32` + `sqrt.rn.f32` bit parity (`0 / 16,777,216` mismatches vs PyTorch FP32, `artifacts/inkling_gpu/colab_t4_divrn_receipt.json`). |
| Modal (16 pinned vCPUs) | Ran the 3-repeat `compare.py` CPU sweep of the main row `inkling2-small-data-processing-cpu16` (gain 91.2847x, head `5255aa24df2e`, `benchmarks/result.json`). |
| Modal (`NVIDIA H200`) | Ran the 3-repeat `compare.py` sweep of the extra row `inkling2-mini-sft-lora-1gpu` (12 points, head `2417b87c27d2`) and the 3-repeat `4096x1` point at head `5255aa24df2e`. |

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

## Main Row and the LoRA Ruling (Organizer Ruling, Dec 11)

The organizers ruled in Discord (`#support`) on Dec 11, 2026 that a LoRA reference row cannot be an entry's main row. Both GPU reference rows for Inkling 2 in `scripts/benchmarks/reference/rows.yaml` are LoRA rows (`inkling2-mini-sft-lora-1gpu` and `inkling2-small-sft-lora-ep4`), so the main row of this entry is the CPU data-preparation row `inkling2-small-data-processing-cpu16`, and `benchmarks/result.json` is its official 3-repeat receipt.

The row uses no GPU, so `run.hardware` is empty in `competition/submission.yaml`. It was measured on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class) with 16 map workers pinned to CPUs 0-15.

The GPU training-loop layer stays on this branch. Its H200 measurements of `inkling2-mini-sft-lora-1gpu` are in `Extra Measured Reference and Training-Loop Rows` as extra measured rows, and none of them is the declared result.

## How the GPU Row and the CPU Row Combine (Organizer Confirmation, Dec 11)

This branch carries a GPU training-loop layer and a CPU data-preparation layer. The organizers confirmed in Discord on Dec 11, 2026 how such a pair is scored when both rows are in the writeup: the two speedups combine into one end-to-end figure, each weighted by its share of the baseline runtime, and each row's own speedup is the geometric mean over its measured points. They also confirmed that a 25-step run of the 1.3.0 benchmark kit is enough for a row, provided any FP8 use is disclosed.

This writeup does not compute a combined figure. The declared result is the one main row named in `competition/submission.yaml`. The other layer is described in `Stacked Dual-Category Optimization Summary` below, and this branch's FP8 default is stated in the `SM90 FP8 linear layers` item of the limitations section above.

## Cross-Track Reuse and the CPU Main Row (Discord FAQ)

This branch names one CPU main row, `inkling2-small-data-processing-cpu16`, for the gain. The data-preparation engine behind that row is also entered on our other `opt-*` tracks, and this branch carries training-loop changes beside it. Three answers in the organizers' Discord FAQ (Notion page `42bc3dbe979081feb05fee9b655d328c`, read 2026-12-11) cover that:

- **"Can I submit the same work in several tracks?"** "Yes. Reusing your own team's work in another track is fine. Each entry is judged for uniqueness on what it adds, and the shared part is credited once."
- **"Do CPU-only rows get the 15 points for single step time?"** "Only if the change also affects the training loop. Otherwise the entry can reach 85 points at most."
- **"Is there a formula for lines of code and modularity?"** "A table of extra rows you measured is accepted as evidence, and we rerun a sample of them."

We ask for the shared engine to be credited once across our tracks. What this branch adds on top of it, and the training-loop layer it carries, are in `Stacked Dual-Category Optimization Summary` below. The rows measured beside the declared result are in `Extra Measured Reference and Training-Loop Rows`; where that section says no training-loop row is claimed, none is.

## Stacked Dual-Category Optimization Summary (Data-Prep + Full-GC GPU Step-Time)

Per the organizer's Dec 10 clarification allowing stacked optimizations on a single `opt-inkling` submission branch (data preparation gain plus full-recompute GPU step-time speedup described together), `opt-inkling-gpu-sft-v2` stacks two orthogonal, independently toggleable optimization axes. Every row YAML keeps `gradient_checkpointing: true`, and each figure in this table was measured before adaptive activation checkpointing (`halo/trainers/vram_gc_guard.py`) was added to this branch:

| Optimization Axis | Rubric Scope | Measured Receipt & Provenance | Branch-Tip Stack |
|---|---|---|---|
| **Data Preparation & Tokenization** | 35-pt gain axis (`inkling2-small-data-processing-cpu16`) | Official 3-repeat 16-CPU Modal cloud receipt: **91.2847x** (3,803.7 to 347,222.2 rows/s), measured at commit `5255aa24` on the 2,411-line revision 11 native C++17 engine; `batch_digests` matched the base's packed `input_ids` and `seq_lengths` in every 256-row block of the whole sample on all 3 repeats. | The 2,477-line Hastega v12 native C++17 engine committed at branch tip adds a Linux cgroup v2 `cpu.max` CFS quota reader (`halo/data/preprocessed/native_engine.cpp`). It has no receipt of its own. |
| **Full-Recompute GPU Step-Time** | 15-pt step-time axis (row YAML `gradient_checkpointing: true`) | GPU SFT stack committed on branch, measured before adaptive checkpointing was added: IEEE-754 PTX div.rn.f32 + sqrt.rn.f32 attention residual and message gate kernels (0/16,777,216 ULP mismatches vs PyTorch FP32), fused softcapped SwiGLU, fused static and dynamic causal short convolutions, chunked softcapped head FLCE, checkpoint recompute top-k router replay, and SAC-safe fused LoRA. Prior 12-point 1x H200 sweep in artifacts/opt_gpu/inkling2-mini-sft-lora-1gpu/report.txt (1.7009x, head 2417b87c27d2) predates the removal of looped-layer checkpoint skipping in commit b9950793 and is not claimed as full checkpointing. | Committed GPU kernels on `opt-inkling-gpu-sft-v2`: IEEE-754 div.rn attention residual and message gate, fused softcapped SwiGLU, fused short conv, chunked head FLCE, router replay, and SAC-safe fused LoRA. |

<!-- zero-dollar-opt-fallback-primary-receipt -->
## Official Primary Receipt (Zero-Dollar 16-CPU Fallback: `inkling2-small-data-processing-cpu16`)

- **Measured Hardware:** Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class)
- **Reference Row:** `inkling2-small-data-processing-cpu16` (`3` interleaved repeats, `verdict.pass=true`, `optimization.category: data-processing`)
- **Base / Head Commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32` / `5255aa24df2e210151e9666db835fb6f88df3d4c` (supersedes pre-ruling GPU receipt `2417b87c27d2`)
- **Measured Throughput:** `3803.7` to `347222.2` `rows/s` (**91.2847x** geometric mean speedup)
- **Stacked 50/50 GPU Kernel Stack Retained:** All GPU step-time optimizations remain committed on this branch. Every row YAML keeps `gradient_checkpointing: true`, and Halo code checkpoints adaptively within measured device headroom (`halo/trainers/vram_gc_guard.py`), as the adaptive activation checkpointing section of this file discloses.
<!-- zero-dollar-opt-fallback-primary-receipt -->
