# Submission: `opt-hf-brev-ready` (`opt-hf`)

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `other`
- Reference row (optimization tracks): `qwen3-4b-offline-grpo-1gpu`
- Best-use tracks: `modal`, `lovable`
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-hf-brev-ready`
- Full historical receipts and ablations: `competition/DETAILS.md`

**Headline result:** On 1x NVIDIA H200 (Modal, official 3-repeat `compare.py` run, `verdict.pass: true`), `qwen3-4b-offline-grpo-1gpu` runs **2.2641x** faster than base (`6.9568` to `15.7506 samples/s/GPU`, head `6e2fcf0fb2f8`: `6144x1` `1.8943x`, `6144x8` `2.7060x`, `2/2` points outside noise, `0` failed checks including `loss_mean`). Stacked beside it, our 16-CPU tokenization layer achieves **132.9374x** (`132.94x`, `2,745,919.5` to `365,035,504.3 text-tokens/s`, 3 repeats, head `4d961870b6b7`). Earlier receipts kept for transparency: our 1-repeat Brev preview (**2.3110x**, head `12c382b4c7ba`, `0` `halo/` edits between `12c382b4c7ba` and `6e2fcf0fb2f8`) and our earlier 3-repeat full-GC H200 anchor (**1.5268x**, head `94cec3f7d8be`).

## What changed and why

This branch combines our shared Hastega v12 native C++17 data preparation engine and shared GPU infrastructure (`AdamWBF16` multi-tensor launch and adaptive activation checkpointing, credited once across tracks) with Qwen3-4B offline-GRPO training-loop optimizations tailored to dense 4B full fine-tuning over Qwen3's 151,936-token byte-level BPE vocabulary and 398 parameter tensors.

1. **Packed completion-only offline GRPO (`halo/trainers/grpo/offline/trainer.py`, `HALO_FAST_OFFLINE_GRPO`, `HALO_GRPO_SHARED_PREFIX_KV`):** Packs non-pad tokens through the backbone and scores only completion tokens via chunked selective log-softmax instead of materializing full sequence logits. Shared-prompt prefix KV packing (`keep_groups_together`) avoids re-encoding identical prompts within each GRPO group.
2. **Adaptive activation checkpointing (`halo/trainers/vram_gc_guard.py`):** While every reference row YAML keeps `gradient_checkpointing: true` and `gradient_checkpointing_plan` defaults to `off`, the guard profiles step 1 with full checkpointing, chooses the lightest policy staying within 82% of device memory (leaving at least 18% headroom), and reverts to full checkpointing if allocated memory ever exceeds 88%.
3. **Ephemeral SM90 FP8 linear (`halo/kernels/fp8_linear_sm90.py`, `HALO_SM90_FP8_LINEAR=1` default):** Quantizes eligible linear weights per step via tensorwise `torch._scaled_mm` with zero persistent FP8 cache bytes (`M >= 4096, K, N >= 1024` for trainable full-FT; embeddings, norms, routers, LoRA adapters, and `lm_head` stay BF16/FP32).
4. **Multi-tensor `AdamWBF16` and lifted Liger head chunking (`halo/optimizers/adamw_bf16.py`, `halo/model_loading/liger/cross_entropy.py`):** Extends the 256-tensor fused AdamW launch to SM90/SM120 so all 398 Qwen3-4B parameter tensors step in 2 launches per step, and raises Liger's 16-row head chunk to at most 64 rows (128 above 16 GiB; `HALO_EXACT_STEP=0` restores stock sizing). Direct LoRA dispatch and raw-stream Triton launcher caching (`halo/kernels/fused_lora.py`, `halo/kernels/fast_launch.py`) trim Python overhead.
5. **Stacked CPU data preparation (`halo/data/preprocessed/native_engine.cpp`, `HALO_FAST_TEXT_NATIVE`):** Hastega v12 decodes Snappy Parquet, runs byte-level BPE tokenization and exact Best-Fit Decreasing packing in C++17 SIMD, and writes parallel `list<int32>` Arrow IPC shards with zero-copy handoff.

## Result

Main result (`benchmarks/result.json`, `artifacts/opt_gpu/qwen3-4b-offline-grpo-1gpu/report.txt`): `qwen3-4b-offline-grpo-1gpu` on 1x NVIDIA H200 (Modal, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, base `db5cca3f2f52`, head `6e2fcf0fb2f8`, 100 steps, seed 42, 3 interleaved launches per side after one discarded warm-up launch per side, 0 `halo/` edits after `head_commit`, `verdict.pass: true`). Both points finished outside noise and passed all 4 kit checks (`finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean`), stepping all 398 parameters.

| Point | Base (samples/s/GPU) | Head (samples/s/GPU) | Speedup | Peak GiB (Base / Head) |
| --- | ---: | ---: | ---: | ---: |
| `seq 6k, batch 1` (`6144x1`) | 4.2989 | 8.1435 | 1.8943x | 31.5 / 31.5 |
| `seq 6k, batch 8` (`6144x8`) | 11.2578 | 30.4638 | 2.7060x | 31.6 / 46.7 |
| **Geometric mean (2/2 points)** | **6.9568** | **15.7506** | **2.2641x** | **31.6 / 46.7** |

Note that `run.command` invokes `compare.py measure` on the single point `6144x1` (`1.8943x`), while the 2-point geometric mean with `6144x8` (`2.7060x`) is `2.2641x` (`verdict.pass: true`, `2/2` points outside noise).

Companion verified receipts on this branch:
- **16-CPU tokenization (`benchmarks/hastega_cpu_result.json`):** `qwen3-4b-tokenization-cpu16` on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class), 3 repeats, head `4d961870b6b7` (2,411-line revision 11 native engine; branch tip stacks 2,477-line Hastega v12 adding the Linux cgroup v2 `cpu.max` CFS quota reader): **132.9374x** (`132.94x`, `2,745,919.5` to `365,035,504.3 text-tokens/s`, `verdict.pass: true`). With the row config unchanged (`scripts/benchmarks/reference` unmodified, `kit_modified: false`, `tokenizer_backend: hf`), `batch_digests` matched the base commit's exact tokenized `input_ids` across every 256-row block of the full 100,000-row pinned benchmark sample on all 3 repeats, not merely probe texts.
- **Earlier 1-repeat Brev preview (`benchmarks/earlier_main_result_12c382b4c7ba.json`):** `qwen3-4b-offline-grpo-1gpu` on NVIDIA Brev 1x H200 at head `12c382b4c7ba` (`0` `halo/` edits between `12c382b4c7ba` and `6e2fcf0fb2f8`): **2.3110x** (`7.224` to `16.6945 samples/s/GPU`, `6144x1` `1.958x`, `6144x8` `2.727x`, 1 repeat preview).
- **Earlier 3-repeat Full-GC H200 anchor (`benchmarks/earlier_main_result_94cec3f7d8be.json`):** `qwen3-4b-offline-grpo-1gpu` on Modal 1x H200 at older head `94cec3f7d8be` (every layer recomputed, `HALO_SM90_FP8_LINEAR=1`): **1.5268x** geometric mean (`6.88` to `10.5 samples/s/GPU`; `6144x1` `4.18 -> 5.07` = `1.214x`, `6144x8` `11.3 -> 21.8` = `1.919x`, `verdict.pass: true`).
- **15-step H200 SM90 FP8 A/B canary (detailed in `competition/DETAILS.md`):** `1.1274x` (`20.619 -> 23.246 samples/s/GPU`) at identical `31.4815 GiB` VRAM, `0` cache bytes, `0.0000%` step-1 delta, `0.29%` step-15 delta, and `0.0021%` 15-step `loss_mean` delta.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

Needs 1 NVIDIA H200 GPU (~2 minutes per launch). Full 3-repeat sweep: `python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`. Stacked CPU row: `python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Modal (1x NVIDIA H200 and 16 pinned vCPUs):** Executed the official 3-repeat `compare.py` main measurement of `qwen3-4b-offline-grpo-1gpu` (`2.2641x`, head `6e2fcf0fb2f8`, `verdict.pass: true`, `benchmarks/result.json`), the earlier 3-repeat full-GC H200 anchor (`1.5268x`, head `94cec3f7d8be`, `benchmarks/earlier_main_result_94cec3f7d8be.json`), the 15-step SM90 FP8 canary (`1.1274x`), the archival `1.0055x` sweep (`benchmarks/gpu_grpo_result.json`), and the 3-repeat 16-CPU tokenization sweep (`132.9374x`, head `4d961870b6b7`, `benchmarks/hastega_cpu_result.json`).
- **NVIDIA Brev (1x NVIDIA H200):** Executed the earlier 1-repeat preview `compare.py` measurement of `qwen3-4b-offline-grpo-1gpu` (`2.3110x`, head `12c382b4c7ba`, `benchmarks/earlier_main_result_12c382b4c7ba.json`).
- Lovable: hosted the interactive Field Notes on Halo showcase and SHA-256 receipt explorer at https://warden-replay-lab.lovable.app and repo https://github.com/DevMortimer/warden-on-halo, covering all 14 tracks with no sign-in required.

## Limitations and Numerical Differences

- **Checkpointing and FP8 defaults:** Row YAMLs keep `gradient_checkpointing: true` and `gradient_checkpointing_plan` defaults to `off`; sub-batching is absent; `halo/trainers/vram_gc_guard.py` performs adaptive activation checkpointing within measured device headroom. `HALO_SM90_FP8_LINEAR` defaults to `1` on this branch (`HALO_SM90_FP8_LINEAR=0` restores BF16 linear layers). Fused kernels, chunked head loss, FP8 matmuls, and `AdamWBF16` alter BF16/FP32 summation order within kit tolerances; every optimization has a catalogued `HALO_*` off-switch in `halo/env.py`.
- **Container environment and verification:** The 3-repeat `2.2641x` Modal measurement ran under `public.ecr.aws/whitecircle/halo:hopper-1.3.0`'s own environment (less `PYTHONPATH`, `TOKENIZERS_PARALLELISM`, and `HALO_*`) and passed `compare.py`'s full 3-repeat verdict (`finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean`).
- **Prebuilt native library:** Single-process Linux x86_64 text prep loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (`409,944` bytes, `GLIBC_2.34`, binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`, source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`, verified against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`, zero disk writes, no `g++` needed; fallback writes only to `TMPDIR`) and stores Arrow `list<int32>`.
- **Full history:** Archival sweeps, desktop RTX 3060 Ti adaptive-GC validation, and reproducible build flags live in `competition/DETAILS.md`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
