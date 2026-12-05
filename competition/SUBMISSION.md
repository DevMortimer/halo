# Submission: `opt-inkling-gpu-sft-v2` (`opt-inkling`)

- **Branch:** `opt-inkling-gpu-sft-v2`
- Team lead: @DevMortimer
- **Track:** `opt-inkling` (`optimization.category: sft-step-time`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Measured code commit:** `2417b87c27d2bfcf5f6f85476b92e754fbb0f116`
- **Reference row:** `inkling2-mini-sft-lora-1gpu`
- **Model:** `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)

## Summary of Changes

Two stacked layers on `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. GPU: the cohesive SFT optimization modules that engage during `inkling2-mini-sft-lora-1gpu`. CPU: Hastega v8, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff, plus threaded lazy safetensors reads:

1. `halo/kernels/inkling2_fused.py` & `halo/models/families/inkling2.py`: Fused Triton kernels for block/message attention residuals, message gate dual-RMSNorm + tanh blend, static and dynamic causal short convolutions, and chunked softcapped head FLCE. All three reciprocal-square-root normalization sites use `tl.div_rn(1.0, tl.sqrt_rn(x))` so recurrent loop routing does not drift from stock PyTorch FP32. Added top-k expert index replay during activation checkpoint recompute.
2. `halo/distributed/expert_parallel/families/inkling2.py` & `halo/kernels/fused_glu.py`: Fused Triton softcapped SwiGLU wired onto `db5cca3f`'s `EPFrozenBankMixin`.
3. `halo/models/gradient_checkpointing.py`: Single-rank memory-budget activation checkpoint skipping when live GPU allocation stays below `min(total_gib - 32.0, HALO_LOOP_SAC_MAX_ALLOC_GIB)` (default `min(96.0, 0.78 x total_gib)` GiB), automatically disabled when `world_size > 1`.
4. `halo/kernels/fused_lora.py`, `halo/model_loading/parallel/peft_setup.py`, & `halo/trainers/distributed_trainer.py`: SAC-safe fused `addmm_` PEFT vanilla LoRA wired through `patch_layer_forward`.
5. `halo/env.py`, `agent-docs/reference/configuration-reference.md`, & `tests/cpu/models/test_inkling2_loop_budget_replay.py`: Registers all 8 environment toggles (`HALO_FUSED_LORA`, `HALO_INKLING2_FUSED_ATTN_RES`, `HALO_INKLING2_FUSED_HEAD`, `HALO_INKLING2_FUSED_MESSAGE_GATE`, `HALO_INKLING2_ROUTER_REPLAY`, `HALO_INKLING2_LOOP_BUDGET_SAC`, `HALO_LOOP_SAC_MAX_ALLOC_GIB`, `HALO_INKLING2_FUSED_SHORT_CONV`), `HALO_SUB_BATCH_RESCUE` and `HALO_LAZY_LOAD_THREADS`, and unit tests for router replay, budget SAC gating, and `tl.div_rn` usage.
6. **Sub-batch OOM rescue (`halo/trainers/loop/sub_batching.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/sft.py`):** In optimizer steps 0 to 2 a micro-batch that is predicted not to fit trains as `k` row slices
   whose losses, each over the step's `num_items_in_batch`, add up to the whole micro-batch's loss. Every rank agrees on `k` before the forward; a single process also catches an out-of-memory error and doubles `k`.
   On by default; `HALO_SUB_BATCH_RESCUE=0` trains every micro-batch whole.
7. **Optional FP8 linears (`halo/kernels/lowp/fp8_linear.py`):** `HALO_FP8_LINEAR=1` runs `nn.Linear` layers with both dimensions >= 2048 (not embeddings, `lm_head`, routers or gates) on `torch._scaled_mm` in the training forward. Off by default.
8. **Hastega v8 CPU data preparation:** `halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, and `halo/model_loading/tokenizer_backend.py` (toggles `HALO_FAST_TEXT_NATIVE` and `HALO_FAST_TEXT_GIGATOKEN`), with unit tests in `tests/cpu/data/test_native_prep_engine.py`.
9. **Threaded lazy safetensors reads (`halo/model_loading/lazy_safetensors/materialization.py`):** `HALO_LAZY_LOAD_THREADS` (default 4, `1` reads one by one) reads the next tensors on worker threads and installs them in plan order, which shortens the launch over the Inkling-2-Mini checkpoint.

## Differences and limitations

- **Memory-vs-speed tradeoff on `1024x1`:** Single-rank budget SAC skipping trades spare H200 VRAM (`53.6 GiB` base -> `67.0 GiB` head at `1024x1`) to eliminate redundant looped-layer recompute while keeping allocation below `min(total_gib - 32.0, 96.0) GiB`. Multi-rank runs always disable budget skipping to prevent divergent collective recompute.
- **FP32 reduction order and fallback toggles:** Fused Triton kernels accumulate reductions in FP32 and cast outputs back to module dtype (`BF16`/`FP32`), which can still introduce tiny BF16 ULP differences in non-`rsqrt` sums while keeping all 7 `compare.py` loss and gradient checks inside tolerance. Disabling any of the 8 registered `HALO_*` environment variables restores exact stock PyTorch/Liger paths.
- **Target hardware:** Triton kernels target NVIDIA Ampere, Hopper, and Blackwell GPUs; CPU execution falls back to stock PyTorch.
- **Sub-batch rescue and FP8 linears:** `HALO_SUB_BATCH_RESCUE` (default on) only changes a micro-batch that is predicted not to fit in the first three optimizer steps; `HALO_FP8_LINEAR` is off by default.
  The result block below is unrebased: it was measured before these layers and is replaced when a sweep of this branch is packaged.
- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `inkling2-small-data-processing-cpu16`, gain 42.6655, 2,741.3 to 116,959.1 rows/s, 16 pinned CPUs), measured on the first native engine (head `3689d8d205bd`) and not re-measured on v8. It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Hastega v8 output and parallel checkpoint reads:** the committed C++17 engine and `.so` are the Hastega v5 build, and v8 adds the sharded output: the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors on worker threads and installs them in plan order.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** Halo loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (356,696 bytes, under 1 MB, max symbol version `GLIBC_2.34`) after verifying source SHA-256 `3c9000bc53a803bfc3348fae50e01aac577e035b0f94d0b8159f97f343776ff9` and binary SHA-256 `78dba5ecba099bf5884a698ce3a8ddbaa7e85f995b14438e6540a7d761651ed8` against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json` (compiler `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`, build command `g++ -O2 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`). On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH`; fallback compilation writes only to `TMPDIR`, never `HF_HOME`.
- **Automatic `gigatoken` fallback (`HALO_FAST_TEXT_GIGATOKEN`, default on) and `int32` Arrow storage:** Text-mode preprocessing probes live token-ID parity against the HF tokenizer across multilingual/code/punctuation inputs and every special/added token, falling back automatically on any mismatch. Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>`.

## Result

Official complete `compare.py` sweep of `inkling2-mini-sft-lora-1gpu`: 12/12 points (9/10 unique points fit on both sides), 3 interleaved repeats per side, 0 failed checks (0 `loss_band` violations), gain 1.701 (geometric mean of the speedups). Measured on Modal (`NVIDIA H200`), head `2417b87c27d2bfcf5f6f85476b92e754fbb0f116`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Files: `benchmarks/result.json`, `artifacts/opt_gpu/inkling2-mini-sft-lora-1gpu/report.txt`. CPU layer receipt, kept unchanged: `benchmarks/hastega_cpu_result.json` (row `inkling2-small-data-processing-cpu16`, gain 42.6655).

```yaml
result:
  metric: tokens per second per GPU, geometric mean over the reference row's points
  unit: tokens/s/GPU
  repeats: 3
  seed: 42
  baseline: 2424.6
  value: 4124.1
  conditions: 'reference row inkling2-mini-sft-lora-1gpu (scripts/benchmarks/reference/rows.yaml), 25 steps, one discarded
    warm-up launch per side, 3 interleaved repeats per side, base db5cca3f2f529557a50dc9c76d116469dfbbdb32, gain 1.7009 (+70.09%):
    the geometric mean of the speedups of the 9 points both sides fit, a point within noise counted as 1.0 (none). Not measured:
    seq 32k, batch 1 does not fit on the base and head; seq 32k, largest batch that fits (1) does not fit on the base and
    head. Checks passed on every repeat: finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean. Peak allocated
    GiB, base/head: seq 1k, batch 1 53.6/67.0; seq 1k, largest batch that fits (16) 119.2/122.1; seq 2k, batch 1 58.0/84.5;
    seq 2k, largest batch that fits (8) 119.2/122.1; seq 4k, batch 1 66.7/100.0; seq 4k, largest batch that fits (5) 136.6/128.3;
    seq 8k, batch 1 84.2/108.5; seq 8k, largest batch that fits (2) 119.2/122.1; seq 16k, batch 1 119.2/122.1; seq 16k, largest
    batch that fits (1) 119.2/122.1; seq 32k, batch 1 -/-; seq 32k, largest batch that fits (1) -/-. Median seconds from launch
    to the end of step 1, base/head: seq 1k, batch 1 55.5/51.3; seq 1k, largest batch that fits (16) 66.9/57.8; seq 2k, batch
    1 57.2/52.8; seq 2k, largest batch that fits (8) 61.5/58.4; seq 4k, batch 1 54.1/53.4; seq 4k, largest batch that fits
    (5) 67.1/60.9; seq 8k, batch 1 55.5/53.8; seq 8k, largest batch that fits (2) 64.1/60.4; seq 16k, batch 1 63.5/59.5; seq
    16k, largest batch that fits (1) 63.5/59.5; seq 32k, batch 1 -/-; seq 32k, largest batch that fits (1) -/-. Median seconds
    from launch to the start of the measured window, base/head: seq 1k, batch 1 59.2/53.5; seq 1k, largest batch that fits
    (16) 91.1/72.8; seq 2k, batch 1 61.1/55.0; seq 2k, largest batch that fits (8) 84.3/71.6; seq 4k, batch 1 60.2/56.6; seq
    4k, largest batch that fits (5) 99.0/77.3; seq 8k, batch 1 67.4/60.4; seq 8k, largest batch that fits (2) 87.3/74.0; seq
    16k, batch 1 88.5/74.9; seq 16k, largest batch that fits (1) 88.5/74.9; seq 32k, batch 1 -/-; seq 32k, largest batch that
    fits (1) -/-. Step-1 gradient norm, the base''s median and range and the head''s median, printed and not judged: seq 1k,
    batch 1 0.5 (0.5 to 0.5)/0.5; seq 1k, largest batch that fits (16) 0.3 (0.3 to 0.3)/0.3; seq 2k, batch 1 0.4 (0.4 to 0.4)/0.4;
    seq 2k, largest batch that fits (8) 0.2 (0.2 to 0.2)/0.2; seq 4k, batch 1 0.3 (0.3 to 0.3)/0.3; seq 4k, largest batch
    that fits (5) 0.2 (0.2 to 0.2)/0.2; seq 8k, batch 1 0.2 (0.2 to 0.2)/0.2; seq 8k, largest batch that fits (2) 0.2 (0.2
    to 0.2)/0.2; seq 16k, batch 1 0.2 (0.2 to 0.2)/0.2; seq 16k, largest batch that fits (1) 0.2 (0.2 to 0.2)/0.2; seq 32k,
    batch 1 - (- to -)/-; seq 32k, largest batch that fits (1) - (- to -)/-. The update record, printed and not judged: the
    fewest parameters an optimizer step ran over while they held a gradient, base/head, and whether every repeat''s optimizer
    steps matched the first base repeat''s: seq 1k, batch 1 240/240, as the first base repeat; seq 1k, largest batch that
    fits (16) 240/240, as the first base repeat; seq 2k, batch 1 240/240, as the first base repeat; seq 2k, largest batch
    that fits (8) 240/240, as the first base repeat; seq 4k, batch 1 240/240, as the first base repeat; seq 4k, largest batch
    that fits (5) 240/240, as the first base repeat; seq 8k, batch 1 240/240, as the first base repeat; seq 8k, largest batch
    that fits (2) 240/240, as the first base repeat; seq 16k, batch 1 240/240, as the first base repeat; seq 16k, largest
    batch that fits (1) 240/240, as the first base repeat.'
  points:
  - label: seq 1k, batch 1
    baseline: 1100.4
    value: 1779.5
  - label: seq 1k, largest batch that fits (16)
    baseline: 2708.6
    value: 4387.6
  - label: seq 2k, batch 1
    baseline: 2123.5
    value: 3566.9
  - label: seq 2k, largest batch that fits (8)
    baseline: 2877.6
    value: 4942.5
  - label: seq 4k, batch 1
    baseline: 2689.9
    value: 4921.2
  - label: seq 4k, largest batch that fits (5)
    baseline: 2909.3
    value: 5005.8
  - label: seq 8k, batch 1
    baseline: 2752.0
    value: 4957.8
  - label: seq 8k, largest batch that fits (2)
    baseline: 2821.6
    value: 4819.7
  - label: seq 16k, batch 1
    baseline: 2616.5
    value: 4259.4
  - label: seq 16k, largest batch that fits (1)
    baseline: 2616.5
    value: 4259.4
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

One launch of the row on one H200 GPU, about 3 minutes. The full sweep is `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

The CPU layer reproduces with `python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16`.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used


| Platform | What we used it for |
|---|---|
| Google Colab (`Tesla T4`, CUDA 13.0, Triton 3.8.0) | Verified exhaustive `16,777,216`-element PTX `div.rn.f32` + `sqrt.rn.f32` bit parity (`0 / 16,777,216` mismatches vs PyTorch FP32, `artifacts/inkling_gpu/colab_t4_divrn_receipt.json`). |
| Hugging Face Jobs (`cpu-xl`, `H200`) | Verified Halo conventions, unit tests, and prior pre-rebase 12-point H200 sweep. |
| Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM) | Ran the official 3-repeat `compare.py` CPU benchmark for `inkling2-small-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 42.6655). |
| Modal (`NVIDIA H200`) | Executed the official 3-repeat `compare.py` sweep of `inkling2-mini-sft-lora-1gpu` (12/12 points, head `2417b87c27d2`). |
