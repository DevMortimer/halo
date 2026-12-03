# Submission: `opt-meta-stacked` (`opt-meta`)

- **Branch:** `opt-meta-stacked`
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

## Differences and limitations

Numerical and precision disclosures vs stock `db5cca3f2f52`:

- **BF16 reduction order and FP32 accumulation:** Fused Triton kernels compute reductions (RMSNorm variance,
  softmax/log-sum-exp, tanh softcap, and split-head backward partials) in FP32 and cast final outputs to the module's
  run dtype (BF16/FP32) to match stock Halo dtype contracts. Because fused kernels change floating-point summation
  order compared to unfused eager PyTorch ops, tiny BF16 ULP differences can occur in forward activations and backward
  gradients.
- **Toggles and exact fallbacks:** Every optimization is guarded by an explicit `HALO_*` environment flag registered
  in `halo/env.py` and documented in `agent-docs/reference/configuration-reference.md`, allowing instant fallback to
  stock PyTorch/Liger behavior.
- **Verification status:** Cleanly passes `ruff 0.9.10` (`ruff check` and `ruff format --check`) and
  `tests/cpu/conventions/` on `db5cca3f2f52` with zero modifications to `scripts/benchmarks/reference/` or
  `tests/common/`. Ready for final `db5cca3f2f52` `compare.py report` `result:` YAML paste prior to `final_review: true`.

## Platforms used

- **Hugging Face Jobs (`cpu-xl`, 16 vCPU):** Verified `ruff 0.9.10`, `tests/cpu/conventions/`, and family unit tests
  inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- **Hugging Face Jobs (`H200`):** Used for prior 12-point reference verification before rebasing onto `db5cca3f2f52`.
