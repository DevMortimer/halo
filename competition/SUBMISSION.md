# Submission: `opt-inkling-gpu-sft-v2` (`opt-inkling`)

- **Branch:** `opt-inkling-gpu-sft-v2`
- Team lead: @DevMortimer
- **Track:** `opt-inkling` (`optimization.category: sft-step-time`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Measured code commit:** `cf136064062df020ed60a437426160d1b6a233b1`
- **Reference row:** `inkling2-mini-sft-lora-1gpu`
- **Model:** `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)

## Verified H200 Result (`1024x1`, 3 interleaved repeats)

Measured via `compare.py run inkling2-mini-sft-lora-1gpu --points 1024x1 --repeats 3` on 1x `NVIDIA H200` (`kit_modified: false`, 25 steps, seed 42, 1 warm-up launch + 3 interleaved repeats per side, `benchmarks/result.json`):

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) | Speedup | Base Peak GiB | Head Peak GiB | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `seq 1k, batch 1` (`1024x1`) | `1266.4` | `2163.9` | `1.709x` (`+70.9%`) | `53.6` | `67.0` | `7/7` PASS (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) |

- **Base repeats:** `1266.39`, `1252.81`, `1305.67` tokens/s/GPU (step-1 loss `1.274361`, 25-step loss mean `0.796571`, step-1 grad norm `0.511843`).
- **Head repeats:** `2053.62`, `2163.90`, `2184.16` tokens/s/GPU (step-1 loss `1.274624`, inside `[1.261617, 1.287104]`; 25-step loss mean `0.796422`; step-1 grad norm `0.516171`; `240/240` stepped parameters).
- **IEEE-754 PTX `div.rn` proof (`artifacts/inkling_gpu/colab_t4_divrn_receipt.json`):** Tested on `16,777,216` FP32 inputs on CUDA (`Tesla T4`, Triton 3.8.0, CUDA 13.0):
  - `tl.rsqrt(x)` (`rsqrt.approx.ftz.f32`): `5,160,829 / 16,777,216` mismatches vs PyTorch FP32 (max 2 ULP).
  - `1.0 / tl.sqrt_rn(x)` (`div.full.f32` + `sqrt.rn.f32`): `2,157,301 / 16,777,216` mismatches vs PyTorch FP32 (max 1 ULP).
  - `tl.div_rn(1.0, tl.sqrt_rn(x))` (`div.rn.f32` + `sqrt.rn.f32`): `0 / 16,777,216` mismatches vs PyTorch FP32 (`max_ulp_vs_torch_fp32: 0`, bit-equal to PyTorch FP32).

## Summary of Changes

1. `halo/kernels/inkling2_fused.py` & `halo/models/families/inkling2.py`: Fused Triton kernels for block/message attention residuals, message gate dual-RMSNorm + tanh blend, static and dynamic causal short convolutions, and chunked softcapped head FLCE. All three reciprocal-square-root normalization sites use `tl.div_rn(1.0, tl.sqrt_rn(x))` so recurrent loop routing does not drift from stock PyTorch FP32. Added top-k expert index replay during activation checkpoint recompute.
2. `halo/distributed/expert_parallel/families/inkling2.py` & `halo/kernels/fused_glu.py`: Fused Triton softcapped SwiGLU wired onto `db5cca3f`'s `EPFrozenBankMixin`.
3. `halo/models/gradient_checkpointing.py`: Single-rank memory-budget activation checkpoint skipping when live GPU allocation stays below `min(total_gib - 32.0, HALO_LOOP_SAC_MAX_ALLOC_GIB)` (default `96.0` GiB), automatically disabled when `world_size > 1`.
4. `halo/kernels/fused_lora.py`, `halo/model_loading/parallel/peft_setup.py`, & `halo/trainers/distributed_trainer.py`: SAC-safe fused `addmm_` PEFT vanilla LoRA wired through `patch_layer_forward`.
5. `halo/env.py`, `agent-docs/reference/configuration-reference.md`, & `tests/cpu/models/test_inkling2_loop_budget_replay.py`: Registers all 8 environment toggles (`HALO_FUSED_LORA`, `HALO_INKLING2_FUSED_ATTN_RES`, `HALO_INKLING2_FUSED_HEAD`, `HALO_INKLING2_FUSED_MESSAGE_GATE`, `HALO_INKLING2_ROUTER_REPLAY`, `HALO_INKLING2_LOOP_BUDGET_SAC`, `HALO_LOOP_SAC_MAX_ALLOC_GIB`, `HALO_INKLING2_FUSED_SHORT_CONV`) and unit tests for router replay, budget SAC gating, and `tl.div_rn` usage.

## Differences and limitations

- **Single-point `measure` vs full 12-point `run` disclosure:** The official `benchmarks/result.json` on `cf136064` over `db5cca3f` measured point `1024x1` (`seq 1k, batch 1`, 3 interleaved repeats, `1.709x`, `7/7` checks PASS, `points_complete: false`). The remaining 11 points of `inkling2-mini-sft-lora-1gpu` (`1024xmax`, `2048x1`, `2048xmax`, `4096x1`, `4096xmax`, `8192x1`, `8192xmax`, `16384x1`, `16384xmax`, `32768x1`, `32768xmax`) were not finished on `cf136064` when cloud credits were exhausted. Accordingly, `run.command` is set to single-point `compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1` matching the verified receipt. (A prior pre-`div.rn` 12-point H200 sweep on `6fe2d75d` achieved `1.499x` geomean across 9 fitting points and fit `32k x 1` at `99.1 GiB` where base OOMed, failing only `1024x1` `step1_loss` prior to the `tl.div_rn` fix.)
- **Memory-vs-speed tradeoff on `1024x1`:** Single-rank budget SAC skipping trades spare H200 VRAM (`53.6 GiB` base -> `67.0 GiB` head at `1024x1`) to eliminate redundant looped-layer recompute while keeping allocation below `min(total_gib - 32.0, 96.0) GiB`. Multi-rank runs always disable budget skipping to prevent divergent collective recompute.
- **FP32 reduction order and fallback toggles:** Fused Triton kernels accumulate reductions in FP32 and cast outputs back to module dtype (`BF16`/`FP32`), which can still introduce tiny BF16 ULP differences in non-`rsqrt` sums while keeping all 7 `compare.py` loss and gradient checks inside tolerance. Disabling any of the 8 registered `HALO_*` environment variables restores exact stock PyTorch/Liger paths.
- **Target hardware:** Triton kernels target NVIDIA Ampere, Hopper, and Blackwell GPUs; CPU execution falls back to stock PyTorch.

## Platforms used

- **Modal (`NVIDIA H200`, `NVIDIA B200`):** Executed the official 3-repeat `compare.py` `1024x1` verification (`benchmarks/result.json`, `1266.4` -> `2163.9` tokens/s/GPU, `1.709x`, `7/7` PASS) and single-launch `B200` wall-time checks at `4096x1` and `16384x1`.
- **Google Colab (`Tesla T4`, CUDA 13.0, Triton 3.8.0):** Verified exhaustive `16,777,216`-element PTX `div.rn.f32` + `sqrt.rn.f32` bit parity (`0 / 16,777,216` mismatches vs PyTorch FP32, `artifacts/inkling_gpu/colab_t4_divrn_receipt.json`).
- **Hugging Face Jobs (`cpu-xl`, `H200`):** Verified Halo conventions, unit tests, and prior pre-rebase 12-point H200 sweep.
