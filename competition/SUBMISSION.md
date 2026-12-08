# Submission: `opt-nemotron-gpu-ssd-pilot` (`opt-nemotron`)

- Branch of the public fork that holds the final code: `opt-nemotron-gpu-ssd-pilot`
- Team lead: @DevMortimer
- **Track:** `opt-nemotron` (`optimization.category: other`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `nemotron-3.5-lightning-offline-grpo-ep8`
- **Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

## Summary of Changes

Two stacked layers on db5cca3f. GPU: GPU training optimization branch for Nemotron 3.5 Lightning on db5cca3f: a fused 4-stage Triton Mamba-2 state space duality scan with native document masking in place of the eager FP32 einsum chunk scan, an IEEE-754 gated group RMSNorm, a fused squared ReLU, and the multi-tensor AdamWBF16 launch on Hopper and workstation Blackwell. Rescue: a micro-batch that will not fit trains as row slices, chosen before the forward on every rank, on by default. CPU: Hastega v8, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff written as parallel Arrow IPC streams, plus threaded lazy safetensors reads, on top of the parity-verified gigatoken fast path.

1. `halo/kernels/mamba2_ssd.py` & `halo/models/families/nemotron_h.py`: fused Triton Mamba-2 SSD forward and backward replacing `_grouped_chunk_scan`.
2. `halo/kernels/nemotron_fused.py`: IEEE-754 `div.rn` gated group RMSNorm and fused ReLU2.
3. `halo/optimizers/adamw_bf16.py`: the multi-tensor AdamWBF16 launch also runs on Hopper (sm90) and workstation Blackwell (sm120), not only B200 and B300.
4. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: the `HALO_MAMBA2_TRITON`, `HALO_NEMOTRON_GATED_NORM_TRITON` and `HALO_NEMOTRON_RELU2_TRITON` toggles.
5. **Hastega v8 CPU data preparation:** `halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, and `halo/model_loading/tokenizer_backend.py` (toggles `HALO_FAST_TEXT_NATIVE` and `HALO_FAST_TEXT_GIGATOKEN`).
8. **Threaded lazy safetensors reads (`halo/model_loading/lazy_safetensors/materialization.py`):** `HALO_LAZY_LOAD_THREADS` (default 4, `1` reads one by one) reads the next tensors on worker threads and installs them in plan order, which shortens the launch of the 30B checkpoint.
6. **Sub-batch OOM rescue (`halo/trainers/loop/sub_batching.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/distributed_trainer.py`):** In optimizer steps 0 to 2 a micro-batch that is predicted not to fit trains as `k` row slices whose losses, each over the step's `num_items_in_batch`, add up to the whole micro-batch's loss. Every rank agrees on `k` in one all-reduce before the forward; only a single process also catches an out-of-memory error and doubles `k`. On by default; `HALO_SUB_BATCH_RESCUE=0` trains every micro-batch whole.

## Differences from Base Approach & Limitations

- The Triton kernels require CUDA; setting a toggle to `0` and CPU runs take the eager path.
- Tiled tensor-core accumulation changes summation order against the eager FP32 einsum, so outputs differ by rounding.
- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `nemotron-3.5-lightning-data-processing-cpu16`, gain 42.6137, 3031.9 to 129199.0 rows/s). It was measured on Hastega v3 and not re-measured on v8. It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Hastega v8 output and parallel checkpoint reads:** the committed C++17 engine and `.so` are the Hastega v5 build, and v8 adds the sharded output: the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors on worker threads and installs them in plan order.
- **Sub-batch rescue:** `HALO_SUB_BATCH_RESCUE` (default on) only changes a micro-batch that is predicted not to fit in the first three optimizer steps; every other step trains whole micro-batches as before. The result block below is unrebased: it was measured before these layers and is replaced when a sweep of this branch is packaged.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** Halo loads `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (405,808 bytes, under 1 MB, max symbol version `GLIBC_2.34`) after verifying source SHA-256 `fd84877376d775bf9aa540cb1d31134d20dcd7f1ca3dd71e24e55b0a914b8baa` and binary SHA-256 `5d91546610994ab4c59954a444ca600727749016d185af7a8b4a8837ffecc1ec` against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json` (compiler `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`, build command `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`). On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH`; fallback compilation writes only to `TMPDIR`, never `HF_HOME`.
- **Automatic `gigatoken` fallback (`HALO_FAST_TEXT_GIGATOKEN`, default on) and `int32` Arrow storage:** Text-mode preprocessing probes live token-ID parity against the HF tokenizer across multilingual/code/punctuation inputs and every special/added token, falling back automatically on any mismatch. Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>`.

## Result

Official complete `compare.py` sweep of `nemotron-3.5-lightning-offline-grpo-ep8`: 1/1 points (1/1 unique points fit on both sides), 3 interleaved repeats per side, 0 failed checks (0 `loss_band` violations), gain 1.626 (geometric mean of the speedups). Measured on Modal (`NVIDIA H200`), head `fc79e2e8bb916009dabf47e6cb5b366e30d9c265`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

Files: `benchmarks/result.json`, `artifacts/opt_gpu/nemotron-3.5-lightning-offline-grpo-ep8/report.txt`. CPU layer receipt, kept unchanged: `benchmarks/hastega_cpu_result.json` (row `nemotron-3.5-lightning-data-processing-cpu16`, gain 42.6137).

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


## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used


| Platform | What we used it for |
|---|---|
| Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM) | Ran the official 3-repeat `compare.py` CPU benchmark for `nemotron-3.5-lightning-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 42.6137). |
| Modal (`NVIDIA H200`) | Executed the official 3-repeat `compare.py` sweep of `nemotron-3.5-lightning-offline-grpo-ep8` (1/1 points, head `fc79e2e8bb91`). |

## Raw-Stream Triton Launch, Cached-Offset Grouped GEMM, and Zero-Sync Active Plan

- `halo/kernels/fast_launch.py` caches compiled Triton launchers on raw CUDA streams across all 12 Mamba-2 SSD chunk-scan kernels, gated group RMSNorm, fused relu2, fused GLU, and MoE permute/route-sort.
- `halo/kernels/grouped_mm.py` caches per-expert offset slices on pre-Hopper GPUs while leaving SM90+ on native CUTLASS `F.grouped_mm`.
- `halo/kernels/active_token_flce.py` carries `mask_all_ones` and `mask_shape` on CPU before H2D transfer.
- Pilot 6-pair AB/BA on RTX 3060 Ti (15-step deterministic max loss diff `0.00000000`, `0/128` router flips): `nemotron_hybrid_ep_sft` `1.7684x` vs `db5cca3f` (`1.0603x` over prior GPU stack, 6/6 wins).
