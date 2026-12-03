# Submission: `opt-meta-stacked` (`opt-meta`)

- Branch of the public fork that holds the final code: `opt-meta-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-meta` (`optimization.category: sft-step-time`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `muse-glimmer-30b-sft-lora-1gpu`
- **Model:** `meta-models/Muse-Glimmer-30B`

## Summary of Changes

This branch contains only the cohesive GPU SFT optimization modules that actively engage during `muse-glimmer-30b-sft-lora-1gpu`,
rebased cleanly onto `db5cca3f2f529557a50dc9c76d116469dfbbdb32` with zero dead CPU-tokenization, sparse weight-sync, shared-prefix GRPO, or unrelated
family code:

1. `halo/kernels/muse_flce.py`, `halo/model_loading/liger/cross_entropy.py`, & `halo/trainers/sft.py`: Chunked scaled softcapped FLCE avoiding `[N, 202048]` logit materialization during SFT.
2. `halo/kernels/muse_kernels.py` & `halo/models/families/muse_glimmer.py`: Only the 4 active Muse Glimmer Triton kernels (`fused_sigmoid_mul`, `fused_silu_mul`, `fused_weightless_rms_norm`, `fused_muse_centered_rms_norm`) with zero dead Muse Spark code.
3. `halo/kernels/fused_lora.py`, `halo/model_loading/parallel/peft_setup.py`, `halo/model_loading/model_preparation.py`, & `halo/trainers/distributed_trainer.py`: SAC-safe fused `addmm_` PEFT LoRA wired via `patch_layer_forward`.
4. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: Registers only the 3 Muse/LoRA toggle flags.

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

- **Measurement provenance:** the result below was measured on one H200 with head `5c7f45b14474805c0bd7231b0f5f42ebc0d0e29a` (the earlier unrebased version of this branch) against base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`. This branch is that work rebased onto `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and reduced to 12 files. The rebased tree passes ruff and the conventions tests but has not been re-measured on a GPU.

## Result

Geometric mean gain 1.1910x over the 9 points both sides fit, peak memory down by up to 45.6 GiB (seq 4k, largest batch 5: 125.3 to 79.7 GiB), and seq 32k, batch 1 fits only with this change (92.9 GiB). All 7 checks passed on every repeat. seq 1k, batch 1 is within noise.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One H200, one launch at seq 4k, batch 1, about 15 minutes.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- **Hugging Face Jobs (`cpu-xl`, 16 vCPU):** Verified `ruff 0.9.10`, `tests/cpu/conventions/`, and family unit tests
  inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **Hugging Face Jobs (`H200`):** Used for prior 12-point reference verification before rebasing onto `db5cca3f2f52`.

## Official `compare.py report` Output

```yaml
result:
  metric: tokens per second per GPU, geometric mean over the reference row's points
  unit: tokens/s/GPU
  repeats: 3
  seed: 42
  baseline: 2312.1
  value: 2753.7
  conditions: 'reference row muse-glimmer-30b-sft-lora-1gpu (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded
    warm-up launch per side, 3 interleaved repeats per side, base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2, gain 1.1910 (+19.10%):
    the geometric mean of the speedups of the 9 points both sides fit, a point within noise counted as 1.0 (seq 1k, batch
    1). Not measured: seq 32k, batch 1 does not fit on the base; seq 32k, largest batch that fits (1) does not fit on the
    base. Checks passed on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. Peak allocated
    GiB, base/head: seq 1k, batch 1 61.1/58.8; seq 1k, largest batch that fits (16) 111.8/75.3; seq 2k, batch 1 64.4/59.9;
    seq 2k, largest batch that fits (8) 111.8/75.3; seq 4k, batch 1 71.2/62.1; seq 4k, largest batch that fits (5) 125.3/79.7;
    seq 8k, batch 1 84.7/66.5; seq 8k, largest batch that fits (2) 111.8/75.3; seq 16k, batch 1 111.8/75.3; seq 16k, largest
    batch that fits (1) 111.8/75.3; seq 32k, batch 1 -/92.9; seq 32k, largest batch that fits (1) -/92.9. Median seconds from
    launch to the end of step 1, base/head: seq 1k, batch 1 36.7/37.9; seq 1k, largest batch that fits (16) 42.8/43.0; seq
    2k, batch 1 39.4/39.3; seq 2k, largest batch that fits (8) 43.9/43.5; seq 4k, batch 1 37.5/37.2; seq 4k, largest batch
    that fits (5) 44.4/42.8; seq 8k, batch 1 39.6/38.6; seq 8k, largest batch that fits (2) 43.2/41.4; seq 16k, batch 1 43.0/41.9;
    seq 16k, largest batch that fits (1) 43.0/41.9; seq 32k, batch 1 -/48.3; seq 32k, largest batch that fits (1) -/48.3.'
  points:
  - label: seq 1k, batch 1
    baseline: 1633.2
    value: 1691.0
  - label: seq 1k, largest batch that fits (16)
    baseline: 2541.3
    value: 3097.2
  - label: seq 2k, batch 1
    baseline: 2135.1
    value: 2622.2
  - label: seq 2k, largest batch that fits (8)
    baseline: 2513.6
    value: 3067.7
  - label: seq 4k, batch 1
    baseline: 2401.8
    value: 2909.8
  - label: seq 4k, largest batch that fits (5)
    baseline: 2479.1
    value: 3022.7
  - label: seq 8k, batch 1
    baseline: 2410.4
    value: 2921.1
  - label: seq 8k, largest batch that fits (2)
    baseline: 2444.1
    value: 2978.4
  - label: seq 16k, batch 1
    baseline: 2416.5
    value: 2924.2
  - label: seq 16k, largest batch that fits (1)
    baseline: 2416.5
    value: 2924.2
```
