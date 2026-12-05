# Submission: `opt-gpt-oss-stacked` (`opt-gpt-oss`)

- Branch of the public fork that holds the final code: `opt-gpt-oss-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-gpt-oss` (`optimization.category: other`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `gpt-oss-20b-offline-grpo-ep8`
- **Model:** `unsloth/gpt-oss-20b-BF16`

## Summary of Changes

Two stacked layers on db5cca3f. GPU: a deterministic fused Triton forward and backward for the trainable attention-sink rescale, a byte-budget chunked linear cross-entropy for the 201,088-token vocabulary, and the multi-tensor AdamWBF16 launch on Hopper and workstation Blackwell. Rescue: a micro-batch that will not fit trains as row slices, chosen before the forward on every rank, on by default; optional FP8 linears on torch._scaled_mm. CPU: Hastega v8, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff.

### GPU layer

1. `halo/kernels/gpt_oss_sink_rescale.py` & `halo/models/attention/gpt_oss_sinks.py`: fused deterministic Triton sink rescale, forward and backward.
2. `halo/kernels/gpt_oss_flce.py`, `halo/model_loading/liger/applier.py` & `halo/model_loading/liger/family_specs.py`: byte-budget chunked FLCE replacing the small-chunk Liger loop for the GptOss head.
3. `halo/kernels/gpt_oss_flce.py`, `halo/trainers/grpo/logprob_scoring.py` & `halo/trainers/full_logits_memory.py`: fused selective log-softmax for offline-GRPO scoring, and head checkpointing skipped when the logits fit.
4. `halo/optimizers/adamw_bf16.py`: the multi-tensor AdamWBF16 launch also runs on Hopper (sm90) and workstation Blackwell (sm120), not only B200 and B300.
5. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: the `HALO_GPT_OSS_FUSED_SINK_RESCALE` and `HALO_GPT_OSS_FLCE` toggles.

### Sub-batch rescue and FP8 linears

6. **Sub-batch OOM rescue (`halo/trainers/loop/sub_batching.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/distributed_trainer.py`):**
   In optimizer steps 0 to 2 a micro-batch that is predicted not to fit trains as `k` row slices whose losses, each over the step's `num_items_in_batch`, add up to the whole micro-batch's loss. Every rank agrees on `k` in one all-reduce before the forward; only a single process also catches an out-of-memory error and doubles `k`. On by default; `HALO_SUB_BATCH_RESCUE=0` trains every micro-batch whole.
7. **Optional FP8 linears (`halo/kernels/lowp/fp8_linear.py`):** `HALO_FP8_LINEAR=1` retypes `nn.Linear` layers with both dimensions >= 2048 (not embeddings, `lm_head`, routers or gates) to run their training forward on `torch._scaled_mm`; the backward stays bf16. Off by default. On an L4 (SM89) it matched bf16 loss within 0.01% at step 1 but gave no step-time gain (0.996x), so it stays off.

### CPU layer, data preparation (Hastega v8)

8. **Hastega v8 native C++17 data preparation (`halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, `halo/model_loading/tokenizer_backend.py`):** Unified zero-`g++` C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization, exact Best-Fit Decreasing packing, and zero-copy Arrow `int32` IPC output. Guarded by `HALO_FAST_TEXT_NATIVE` (default on), with unit tests in `tests/cpu/data/test_native_prep_engine.py`.

## Differences and limitations

- **Hastega v8 output and parallel checkpoint reads:** the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors (default 4, `1` reads one by one) on worker threads and installs them in plan order (`halo/model_loading/lazy_safetensors/materialization.py`).
- Both fused kernels require CUDA; setting either toggle to `0` and CPU runs take the stock path.
- Reductions run in FP32 and outputs return to the run dtype, so summation order differs from the stock path by BF16 rounding.
- Every optimization is controlled by an explicit `HALO_*` flag in `halo/env.py` and `agent-docs/reference/configuration-reference.md` for instant fallback to stock behavior.
- Pre-cloud pilot: verified on CPU PyTorch and `ruff 0.9.10` (0 errors). CUDA kernel execution and the 8-GPU `compare.py run gpt-oss-20b-offline-grpo-ep8` benchmark capture are queued prior to setting `final_review: true`.
- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `gpt-oss-20b-data-processing-cpu16`, gain 46.9158, 2849.6 to 133689.8 rows/s), measured on Hastega v3 and not re-measured on v8. It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (352,600 bytes, under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`). Fallback compilation writes only to `TMPDIR` (never `HF_HOME`).
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `dce6b92ef1acdd72ae32e2b3dddcfc184a4388b6c9c22a563b5b99c34527af04`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `b31265eaf8e9235acfae4255f25e7917c4d8300bc5459d55f95cb05128f0d688`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Reproducible build command: `g++ -O2 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`
- **`int32` Arrow storage:** Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>` and read as bit-exact `torch.long` tensors by downstream collators.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- Local CPU workstation (PyTorch, `pytest`, `ruff 0.9.10`) for unit and Halo convention verification at `$0.00` cloud spend.
- **Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM):** Ran the official 3-repeat `compare.py` CPU benchmark for `gpt-oss-20b-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 46.9158).
