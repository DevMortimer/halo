# Submission: `opt-gemma-stacked` (`opt-gemma`)

- Branch of the public fork that holds the final code: `opt-gemma-stacked`
- Team lead: @DevMortimer
- **Track:** `opt-gemma` (`optimization.category: other`)
- **Base commit:** `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- **Reference row:** `gemma4-26b-a4b-offline-grpo-ep8`
- **Model:** `google/gemma-4-26B-A4B-it`

## Summary of Changes

Two stacked layers on db5cca3f. GPU: a register-fused Triton softcapped chunked linear cross-entropy that never materializes the full logits of the tanh-softcapped head, wired into the Liger fused loss and the chunked scoring path, plus the multi-tensor AdamWBF16 launch on Hopper and workstation Blackwell. Rescue: a micro-batch that will not fit trains as row slices, chosen before the forward on every rank, on by default. CPU: Hastega v8, a zero-g++ C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization and Best-Fit Decreasing packing with zero-copy Arrow handoff.

### GPU layer

1. `halo/kernels/gemma4_softcap_flce.py` & `halo/model_loading/liger/cross_entropy.py`: register-fused Triton softcapped chunked FLCE (`tanh(z / softcap) * softcap`) for the loss and the summed head scoring, replacing the refusal Liger raises for softcapped heads.
2. `halo/trainers/grpo/offline/trainer.py`: offline GRPO scores the Gemma 4 head from one packed `[1, N]` row of real tokens when the attention is `sdpa_flex_sliding`; `HALO_PACKED_OFFLINE_GRPO=0` turns it off.
3. `halo/optimizers/adamw_bf16.py`: the multi-tensor AdamWBF16 launch also runs on Hopper (sm90) and workstation Blackwell (sm120), not only B200 and B300.
4. `halo/env.py` & `agent-docs/reference/configuration-reference.md`: the `HALO_SOFTCAP_FLCE` toggle.
5. `halo/model_loading/liger/multimodal_loss.py`: with `HALO_SOFTCAP_FLCE=0` a Gemma 4 SFT forward takes the wrapper's own head instead of raising mid-training.
6. `halo/trainers/grpo/logprob_scoring.py`: the packed head scoring reads the row spans off the masks when the loader already placed them on the device, as the stock accelerate loader does, so the packed row is built on that path.
7. `halo/kernels/gemma4_softcap_flce.py`: the logit gradient rounds to the logits dtype after each step autograd takes it through the stock softcap head.

### Sub-batch rescue

8. **Sub-batch OOM rescue (`halo/trainers/loop/sub_batching.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/distributed_trainer.py`):**
   In optimizer steps 0 to 2 a micro-batch that is predicted not to fit trains as `k` row slices whose losses, each over the step's `num_items_in_batch`, add up to the whole micro-batch's loss. Every rank agrees on `k` in one all-reduce before the forward; only a single process also catches an out-of-memory error and doubles `k`. On by default; `HALO_SUB_BATCH_RESCUE=0` trains every micro-batch whole.

### CPU layer, data preparation (Hastega v8)

9. **Hastega v8 native C++17 data preparation (`halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, `halo/model_loading/tokenizer_backend.py`):** Unified zero-`g++` C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization, exact Best-Fit Decreasing packing, and zero-copy Arrow `int32` IPC output. Guarded by `HALO_FAST_TEXT_NATIVE` (default on), with unit tests in `tests/cpu/data/test_native_prep_engine.py`.

## Differences and limitations

- **Hastega v8 output and parallel checkpoint reads:** the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors (default 4, `1` reads one by one) on worker threads and installs them in plan order (`halo/model_loading/lazy_safetensors/materialization.py`).
- The fused FLCE kernel requires CUDA; `HALO_SOFTCAP_FLCE=0` and CPU runs take the stock path.
- Chunked logits are computed in BF16 and the softcap and log-sum-exp in FP32, so summation order differs from the stock path by BF16 rounding.
- Every optimization is controlled by an explicit `HALO_*` flag in `halo/env.py` and `agent-docs/reference/configuration-reference.md` for instant fallback to stock behavior.
- **Pilot verification on one RTX 3060 Ti (8 GiB, torch 2.11, Triton 3.6, transformers 5.24.1) and `ruff 0.9.10` (0 errors):** the real `OfflineGRPOTrainer` and `DistributedSFTTrainer`, 25 optimizer steps each, on a scaled random-init Gemma 4 MoE composite (`Gemma4ForConditionalGeneration`, 6 layers, hidden 512, 32 experts with top 8, vocab 262,144, `final_logit_softcapping` 30.0, `sdpa_flex_sliding`), three interleaved repeats of `HALO_SOFTCAP_FLCE=0 HALO_PACKED_OFFLINE_GRPO=0` against both on, same seed and data. Offline GRPO: step time 1.156x faster (median of 3; 0.383 to 0.332 s), peak allocated memory 0.983x, step-1 loss identical, 25-step maximum relative loss difference 8.6e-5. SFT: step time 1.065x faster (0.386 to 0.361 s), peak allocated memory 0.638x (3.09 to 1.97 GiB), step-1 loss difference 1.9e-6, 25-step maximum relative loss difference 2.3e-3 against 3.1e-3 between two stock runs of the same trainer. After training, the SFT routers share 89.3% of their top-8 experts with the stock run's, against 89.6% between two stock runs. The head kernel alone at the real vocabulary and softcap (bf16, 1,024 tokens): 2.36x faster forward plus backward, 3.3x lower peak extra memory, identical loss. The SFT step gain, about 25 ms of a 386 ms step, is what the head kernel saves at this token count; the rest of the step is backbone, optimizer and recompute. The 8-GPU `compare.py run gemma4-26b-a4b-offline-grpo-ep8` benchmark capture is pending before `final_review: true`; the result block stays null until then.
- The pilot model is a scaled random-init stand-in with a unit-scale router, not the released 26B-A4B checkpoint, so its loss values and router agreement say nothing about the checkpoint's quality; they measure only that the stacked path tracks the stock path within the stock trainer's own run-to-run spread.
- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `gemma4-26b-a4b-data-processing-cpu16`, gain 37.0905, 1080.2 to 40064.1 rows/s), measured on Hastega v3 and not re-measured on v8. It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (356,696 bytes, under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`). Fallback compilation writes only to `TMPDIR` (never `HF_HOME`).
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `3c9000bc53a803bfc3348fae50e01aac577e035b0f94d0b8159f97f343776ff9`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `78dba5ecba099bf5884a698ce3a8ddbaa7e85f995b14438e6540a7d761651ed8`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Reproducible build command: `g++ -O2 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`
- **`int32` Arrow storage:** Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>` and read as bit-exact `torch.long` tensors by downstream collators.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- Local CPU workstation (PyTorch, `pytest`, `ruff 0.9.10`) for unit and Halo convention verification at `$0.00` cloud spend.
- **Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM):** Ran the official 3-repeat `compare.py` CPU benchmark for `gemma4-26b-a4b-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 37.0905).
- Lovable: hosted the interactive Field Notes on Halo showcase and SHA-256 receipt explorer (https://lovable.dev/projects/4db7056a-1655-44a2-9f39-45bdbbdbdda6, repo https://github.com/DevMortimer/warden-on-halo) covering all 14 tracks with no sign-in required.

