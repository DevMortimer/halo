# Submission: `opt-mistral-stacked` (`opt-mistral`)

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-mistral-stacked`
- Full historical receipts and ablations: `competition/DETAILS.md`

**Headline result:** On 16 pinned CPUs, `mistral-small-4-data-processing-cpu16` achieves **79.0359x** (`79.04x`) over base (`2,836.9` to `224,215.2 rows/s`, 3 interleaved repeats, `verdict.pass: true`, head `181f163653b8`), cutting median cold launch-to-exit wall time from `66.8 s` to `31.9 s`. Stacked on the same branch is a dedicated GPU training-loop kernel suite built for Mistral Small 4's Multi-Head Latent Attention (MLA), Llama-4 query scaling, and MoE router.

## What changed and why

The CPU data-preparation engine (Hastega v12) and shared trainer utilities (`vram_gc_guard.py`, `AdamWBF16`, raw-stream Triton launcher caching) are shared across our speed tracks and credited once; what is specific to `opt-mistral` is Mistral-Small-4-119B's Tekken byte-level BPE tokenizer, its measured `224,215.2 rows/s` CPU rate, and four Mistral-4-specific GPU training-loop optimizations:

1. **Packed varlen multi-row offline-GRPO scoring (`halo/trainers/grpo/offline/trainer.py`, `HALO_OFFLINE_GRPO_PACK_MICROBATCH`):** Stock `OfflineGRPOTrainer` forces Mistral 4 (due to Llama-4 query scaling) through `_dense_last_hidden_state` one row at a time; packing the micro-batch through `_packed_logps` preserves exact per-row restarting `position_ids` and document isolation while collapsing `B` serial backbone passes into 1.
2. **Direct router linear + fused Triton softmax-top-k MoE router (`halo/distributed/expert_parallel/families/mistral4.py`, `halo/kernels/mistral4_fused.py`, `HALO_MISTRAL4_FUSED_ROUTER`):** Drops `EPMistral4MoELayer`'s discarded `Mistral4TopkRouter.forward` pass and fuses softmax, bias, top-k, and renorm into one Triton forward/backward kernel with zero `[T, E]` intermediate HBM saves.
3. **Fused Triton MLA interleaved RoPE + Llama-4 query scale + KV expansion (`halo/kernels/mistral4_fused.py`, `halo/model_loading/liger/fused_modules.py`, `HALO_MISTRAL4_FUSED_MLA_ROPE`):** Collapses `split`, interleaved rotary embedding, `cat`, query scaling, and KV expansion into one strided Triton launch supporting arbitrary non-power-of-two lengths and packed `position_ids`.
4. **Native `F.rms_norm` and adaptive checkpointing (`halo/model_loading/liger/family_specs.py`, `halo/trainers/vram_gc_guard.py`):** Routes `Mistral4RMSNorm` (including small `q_a_layernorm` / `kv_a_layernorm`) to native `F.rms_norm` in exact `llama` casting mode. Every row YAML keeps `gradient_checkpointing: true` and `gradient_checkpointing_plan` defaults to `off`, while `vram_gc_guard.py` performs adaptive activation checkpointing within measured headroom (82% target ceiling, 88% hard fallback, zero sub-batching).
5. **Hastega v12 native C++17 CPU data preparation (`halo/data/preprocessed/native_engine.cpp`, `HALO_FAST_TEXT_NATIVE`):** Parallel Snappy Parquet decode, Tekken BPE tokenization, exact Best-Fit Decreasing packing, Linux cgroup v2 `cpu.max` quota clamping, and zero-copy `list<int32>` Arrow IPC shards plus threaded lazy safetensors reads (`HALO_LAZY_LOAD_THREADS=4`).

## Result

Main result (`benchmarks/result.json`, identical to `benchmarks/hastega_cpu_result.json`): `mistral-small-4-data-processing-cpu16` on Modal 16 pinned vCPUs (x86_64 Intel Xeon/AMD EPYC class), 16 map workers pinned to CPUs 0-15, cold run of the full sample per launch, 3 interleaved repeats per side after one discarded warm-up per side, base `db5cca3f2f52`, head `181f163653b8` (2,411-line revision 11 native engine; branch tip stacks 2,477-line Hastega v12 adding the Linux cgroup v2 `cpu.max` CFS quota reader). All checks (`inputs`, `batch_digests`, `cold_launches`, `whole_launch`) passed on every repeat.

| Point | Base (rows/s) | Head (rows/s) | Speedup | Median Launch-to-Exit (Base / Head) |
| --- | ---: | ---: | ---: | ---: |
| Whole pinned sample (FineWeb-Edu) | 2,836.9 | 224,215.2 | **79.0359x** | 66.8 s / 31.9 s (-34.9 s) |

**Full-benchmark token-ID parity:** With `scripts/benchmarks/reference` unmodified (`kit_modified: false`, `tokenizer_backend: hf`), the kit's `batch_digests` check matched the base commit's exact packed `input_ids` and `seq_lengths` across every 256-row output block of the entire 100,000-row pinned FineWeb-Edu sample on all 3 repeats, not merely probe texts. Warm-up overhead was `1.50x` over median in the clock, median wall time dropped by `34.9 s` per cold launch (`66.8 s` to `31.9 s`), and process-tree CPU utilization dropped from `0.68` to `0.57` CPU-seconds per pinned core-second. `gigatoken` is credited in `What it builds on`, and CPU unit tests (`tests/cpu/data/test_native_prep_engine.py`, `tests/cpu/trainers/test_vram_gc_guard.py`, `tests/cpu/kernels/test_sm90_active_dispatch_gate.py`) verify tokenizer parity, adaptive checkpointing, and dispatch gates.

### Stacked Dual-Category Optimization Summary

Per the Discord FAQ (`42bc3dbe979081feb05fee9b655d328c`): "Reusing your own team's work in another track is fine" (shared prep engine credited once across tracks) and CPU-only rows earn single-step points "Only if the change also affects the training loop." This branch stacks both layers:

| Axis | Scope | Provenance |
| --- | --- | --- |
| Data Preparation (main row) | `mistral-small-4-data-processing-cpu16` | **79.0359x** (`2,836.9 -> 224,215.2 rows/s`, 3 repeats, head `181f163653b8`, tip adds Hastega v12 cgroup `cpu.max`) |
| GPU Step-Time (committed stack) | Mistral-Small-4 MLA + MoE training loop | Packed varlen offline-GRPO, fused MoE router, fused MLA RoPE + KV expand, native `F.rms_norm`. No GPU receipt is committed on this branch. |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Needs 16 pinned CPUs (no GPU; ~1 minute per cold launch, median `31.9 s` head vs `66.8 s` base). Full 3-repeat comparison: `python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- **Modal (16 pinned vCPUs, x86_64 Intel Xeon/AMD EPYC class):** Executed the official 3-repeat `compare.py` main sweep of `mistral-small-4-data-processing-cpu16` (`79.0359x`, head `181f163653b8`, `benchmarks/result.json`).
- **Local CPU workstation:** Unit, packed-GRPO parity, native RMSNorm parity, and convention checks via `pytest` and `ruff`.
- Lovable: hosted the interactive Field Notes on Halo showcase and SHA-256 receipt explorer at https://warden-replay-lab.lovable.app and repo https://github.com/DevMortimer/warden-on-halo, covering all 14 tracks with no sign-in required.

## Limitations and Numerical Differences

- **Checkpointing and FP8 defaults:** Row YAMLs keep `gradient_checkpointing: true`, `gradient_checkpointing_plan` defaults to `off`, and sub-batching is absent. `halo/trainers/vram_gc_guard.py` performs adaptive activation checkpointing within measured headroom. `HALO_SM90_FP8_LINEAR` defaults to `0` on this track, so linear layers run in BF16 as on base.
- **Numerical rounding and GPU receipt scope:** Fused Triton router and MLA RoPE kernels require CUDA, accumulate reductions in FP32, and cast back to BF16/FP32. Setting `HALO_OFFLINE_GRPO_PACK_MICROBATCH=0`, `HALO_MISTRAL4_FUSED_ROUTER=0`, or `HALO_MISTRAL4_FUSED_MLA_ROPE=0` restores the stock path. No GPU training-loop receipt is committed on this branch, so no GPU speedup is claimed.
- **Prebuilt native library:** Single-process Linux x86_64 text prep loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (`409,944` bytes, `GLIBC_2.34`, binary SHA-256 `4681f93f5d462eeb873327b7a752a83d70a498bee148a5291dc1707da7862360`, source SHA-256 `122f0b876a1af33f40007e29f2c8d654f087fb6a1c24b1cae178781530171d7d`, verified against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`, zero disk writes, no `g++` needed; fallback writes only to `TMPDIR`) and stores Arrow `list<int32>`. Full historical notes are in `competition/DETAILS.md`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
