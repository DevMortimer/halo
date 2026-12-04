# opt-mistral-gpu-pilot: Mistral-Small-4 GPU Training & Offline-GRPO Optimization

Team lead: @DevMortimer

## Summary

Surgical (< 400 LoC) GPU optimization branch for `mistralai/Mistral-Small-4-119B-2603` on base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, targeting both `mistral-small-4-offline-grpo-ep8` and `mistral-small-4-sft-ep8`:

1. **Packed varlen multi-row offline-GRPO chunked scoring (`halo/trainers/grpo/offline/trainer.py`):**
   Stock `OfflineGRPOTrainer` forces Mistral 4 (`llama_4_scaling_beta = 0.1`) into `_dense_last_hidden_state`, running `B=8` serial `B=1` 119B-parameter backbone passes per microbatch (8x DeepEP all-to-alls, 8x FSDP2 parameter unshards, 1/8th grouped-GEMM saturation). Packing the microbatch through `_packed_logps` preserves exact per-row restarting `position_ids` (exact `get_llama_4_attn_scale` and document isolation) while collapsing `B` serial passes into 1. Guarded by `HALO_OFFLINE_GRPO_PACK_MICROBATCH`.
2. **Direct router linear + fused Triton softmax-top-k MoE router (`halo/distributed/expert_parallel/families/mistral4.py`, `halo/kernels/mistral4_fused.py`):**
   Eliminates `EPMistral4MoELayer`'s discarded `Mistral4TopkRouter.forward` softmax + group-top-k + scatter pass on all 36 MoE layers, and replaces eager softmax + bias + top-k + renorm with a single-launch Triton forward/backward autograd kernel with zero `[T, E]` intermediate HBM saves. Guarded by `HALO_MISTRAL4_FUSED_ROUTER`.
3. **Fused Triton MLA interleaved RoPE + Llama-4 query scale (`halo/kernels/mistral4_fused.py`, `halo/model_loading/liger/fused_modules.py`):**
   Replaces `split` + `apply_rotary_pos_emb_interleave` + `cat` + `get_llama_4_attn_scale` query multiply with a single strided Triton forward/backward kernel supporting arbitrary non-power-of-two sequence lengths and packed `position_ids`. Guarded by `HALO_MISTRAL4_FUSED_MLA_ROPE`.
4. **Native `F.rms_norm` for `Mistral4RMSNorm` (`halo/model_loading/liger/family_specs.py`):**
   Switches Mistral 4's 4 RMSNorms per layer (144 per forward, including small `q_a_layernorm` and `kv_a_layernorm`) from Liger Triton RMSNorm to PyTorch's native fused `F.rms_norm` under exact `llama` casting mode.


### CPU layer, data preparation (Hastega v3)

5. **Hastega v3 native C++17 data preparation (`halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, `halo/model_loading/tokenizer_backend.py`):** Unified 7-family zero-`g++` C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization (with parity-verified `gigatoken` fallback via `HALO_FAST_TEXT_GIGATOKEN`), exact Best-Fit Decreasing packing, and zero-copy Arrow `int32` IPC output. Guarded by `HALO_FAST_TEXT_NATIVE` (default on) and `HALO_FAST_TEXT_GIGATOKEN` (default on), with unit tests in `tests/cpu/data/test_native_prep_engine.py` and `tests/cpu/model_loading/test_gigatoken_backend.py`.

## Differences and limitations

- Fused Triton kernels accumulate softmax, normalization, and rotary reductions in FP32 and cast outputs back to the run dtype (BF16/FP32), supporting arbitrary non-power-of-two sequence lengths and packed `position_ids`.
- Every optimization is controlled by an explicit `HALO_*` flag in `halo/env.py` and `agent-docs/reference/configuration-reference.md` for instant fallback to stock behavior.
- Pre-cloud pilot: verified on CPU PyTorch (78 passed tests, 1,039 Halo convention subtests, `Mistral4ForCausalLM` packed vs serial offline-GRPO gradient `cos > 0.99999` and relative loss diff `< 1e-5`, `EPMistral4MoELayer` direct router parity `< 1e-6`, `Mistral4RMSNorm` native `F.rms_norm` parity, `ruff 0.9.10` 0 errors). CUDA Triton kernel execution and 8-GPU `compare.py run mistral-small-4-offline-grpo-ep8` benchmark capture are queued prior to setting `final_review: true`.

- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `mistral-small-4-data-processing-cpu16`, gain 45.7409, 2646.8 to 121065.4 rows/s). It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (381,224 bytes, under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`). Fallback compilation writes only to `TMPDIR` (never `HF_HOME`).
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `b45c145285ede16c3ee8d6b922dde476318035b380be1373136cdb22f66d82e8`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `b13210ca752f37ae8130dc10a508052304d0918b6fb1327e7dc800ee5ca69c6d`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Reproducible build command: `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`
- **Automatic `gigatoken` fallback (`HALO_FAST_TEXT_GIGATOKEN`, default on) and `int32` Arrow storage:** Text-mode runs probe live token-ID parity against the HF tokenizer across multilingual/code/punctuation inputs and every special/added token; any mismatch falls back to the stock HF Rust tokenizer. Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>` and read as bit-exact `torch.long` tensors by downstream collators.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- Local CPU workstation (PyTorch, `pytest`, `ruff 0.9.10`) for unit, packed-offline-GRPO parity, native RMSNorm parity, and Halo convention verification at `$0.00` cloud spend.
- **Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM):** Ran the official 3-repeat `compare.py` CPU benchmark for `mistral-small-4-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 45.7409).
