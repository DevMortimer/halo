# Submission: `opt-mistral-stacked` (`opt-mistral`)

- Branch of the public fork that holds the final code: `opt-mistral-stacked`
- Team lead: @DevMortimer

## Summary

GPU optimization branch for `mistralai/Mistral-Small-4-119B-2603` on base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, targeting both `mistral-small-4-offline-grpo-ep8` and `mistral-small-4-sft-ep8`:

1. **Packed varlen multi-row offline-GRPO chunked scoring (`halo/trainers/grpo/offline/trainer.py`):**
   Stock `OfflineGRPOTrainer` forces Mistral 4 (`llama_4_scaling_beta = 0.1`) into `_dense_last_hidden_state`, running `B=8` serial `B=1` 119B-parameter backbone passes per microbatch (8x DeepEP all-to-alls, 8x FSDP2 parameter unshards, 1/8th grouped-GEMM saturation). Packing the microbatch through `_packed_logps` preserves exact per-row restarting `position_ids` (exact `get_llama_4_attn_scale` and document isolation) while collapsing `B` serial passes into 1. Guarded by `HALO_OFFLINE_GRPO_PACK_MICROBATCH`.
2. **Direct router linear + fused Triton softmax-top-k MoE router (`halo/distributed/expert_parallel/families/mistral4.py`, `halo/kernels/mistral4_fused.py`):**
   Eliminates `EPMistral4MoELayer`'s discarded `Mistral4TopkRouter.forward` softmax + group-top-k + scatter pass on all 36 MoE layers, and replaces eager softmax + bias + top-k + renorm with a single-launch Triton forward/backward autograd kernel with zero `[T, E]` intermediate HBM saves. Guarded by `HALO_MISTRAL4_FUSED_ROUTER`.
3. **Fused Triton MLA interleaved RoPE + Llama-4 query scale (`halo/kernels/mistral4_fused.py`, `halo/model_loading/liger/fused_modules.py`):**
   Replaces `split` + `apply_rotary_pos_emb_interleave` + `cat` + `get_llama_4_attn_scale` query multiply with a single strided Triton forward/backward kernel supporting arbitrary non-power-of-two sequence lengths and packed `position_ids`. Guarded by `HALO_MISTRAL4_FUSED_MLA_ROPE`.
4. **Native `F.rms_norm` for `Mistral4RMSNorm` (`halo/model_loading/liger/family_specs.py`):**
   Switches Mistral 4's 4 RMSNorms per layer (144 per forward, including small `q_a_layernorm` and `kv_a_layernorm`) from Liger Triton RMSNorm to PyTorch's native fused `F.rms_norm` under exact `llama` casting mode.


### Sub-batch rescue

5. **Sub-batch OOM rescue (`halo/trainers/loop/sub_batching.py`, `halo/trainers/vram_gc_guard.py`, `halo/trainers/distributed_trainer.py`):**
   In optimizer steps 0 to 2 a micro-batch that is predicted not to fit trains as `k` row slices whose losses, each over the step's `num_items_in_batch`, add up to the whole micro-batch's loss. Every rank agrees on `k` in one all-reduce before the forward; only a single process also catches an out-of-memory error and doubles `k`. On by default; `HALO_SUB_BATCH_RESCUE=0` trains every micro-batch whole.

### CPU layer, data preparation (Hastega v11)

7. **Hastega v11 native C++17 data preparation (`halo/data/preprocessed/native_engine.cpp`, `halo_native_prep_linux_x86_64.so`, `NATIVE_BUILD_MANIFEST.json`, `native_engine.py`, `tokenization.py`, `prepare_dataset_tool.py`, `preparation.py`, `halo/data/pipeline/coordinated_map.py`, `halo/data/sources/loading.py`, `halo/model_loading/tokenizer_backend.py`):** Unified zero-`g++` C++17 SIMD engine for parallel Snappy Parquet decode, byte-level BPE tokenization, exact Best-Fit Decreasing packing, and zero-copy Arrow `int32` IPC output. Guarded by `HALO_FAST_TEXT_NATIVE` (default on), with unit tests in `tests/cpu/data/test_native_prep_engine.py`.

## Differences and limitations

- **Chunked fused linear cross-entropy on the Liger path (`halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/dispatch.py`; `HALO_EXACT_STEP`, default on):** Liger sizes the chunk to 16 rows for a 2k-token micro-batch of a 200k-vocabulary model, so every chunk re-reads the head weight from HBM. The chunk is lifted to at most 64 rows (128 on a device above 16 GiB, never below Liger's own), through `chunk_mem_const` or, on a Liger without it, a chunked autograd function over Liger's cross-entropy kernel. Per-row maths is unchanged and only the head loss is touched: the backbone, the MoE router inputs and the expert layers run as before. A call that sets its own `chunk_mem_const`, a bias, a softcap, label smoothing or class weights stays Liger's, and `HALO_EXACT_STEP=0` restores Liger's sizing. Mistral 4 scores through Halo's own fused head loss, which takes the lift. Mistral-Small-4 itself was not run (119B parameters, EP=8). Measured on one RTX 3060 Ti (8 GiB) through the real `DistributedSFTTrainer` LoRA step, 24 steps, 3 interleaved repeats per side, head shapes at hidden 1,024, step-1 loss difference 0.0 on every shape: a Qwen3 shape with a 202,048 vocabulary on the same Liger path runs 721.5 to 536.2 ms (1.35x) at 28 layers with a peak 16.5 MiB higher (1.0040x), and 457.8 to 273.5 ms (1.67x) at 12 layers with 1.0081x. The extra peak is one 64-row logits slab, a fixed cost that is above 1.002x on an 8 GiB card.
- **Hastega v11 output and parallel checkpoint reads:** the native engine writes the baked split as parallel Arrow IPC streams, one per 64 MiB and at most 8, keeping row order (`data-0000N-of-0000M.arrow`, `halo/data/preprocessed/native_engine.py`); the lazy safetensors loader reads the next `HALO_LAZY_LOAD_THREADS` tensors (default 4, `1` reads one by one) on worker threads and installs them in plan order (`halo/model_loading/lazy_safetensors/materialization.py`).
- Fused Triton kernels accumulate softmax, normalization, and rotary reductions in FP32 and cast outputs back to the run dtype (BF16/FP32), supporting arbitrary non-power-of-two sequence lengths and packed `position_ids`.
- Every optimization is controlled by an explicit `HALO_*` flag in `halo/env.py` and `agent-docs/reference/configuration-reference.md` for instant fallback to stock behavior.
- Pre-cloud pilot: verified on CPU PyTorch (78 passed tests, 1,039 Halo convention subtests, `Mistral4ForCausalLM` packed vs serial offline-GRPO gradient `cos > 0.99999` and relative loss diff `< 1e-5`, `EPMistral4MoELayer` direct router parity `< 1e-6`, `Mistral4RMSNorm` native `F.rms_norm` parity, `ruff 0.9.10` 0 errors). CUDA Triton kernel execution and 8-GPU `compare.py run mistral-small-4-offline-grpo-ep8` benchmark capture are queued prior to setting `final_review: true`.

- **CPU layer receipt kept beside the GPU result:** `benchmarks/hastega_cpu_result.json` is the official `compare.py` result of the CPU layer (row `mistral-small-4-data-processing-cpu16`, gain 45.7409, 2646.8 to 121065.4 rows/s), measured on Hastega v11 and not re-measured on v8. It stays in the tree when `benchmarks/result.json` records the GPU row.
- **Native C++17 text preparation engine (`HALO_FAST_TEXT_NATIVE`, default on) and prebuilt Linux x86_64 `.so`:** In single-process text-mode preprocessing (`mode="text"`, `train_on_completions_only=False`), Halo loads the committed portable Linux `x86_64` shared library `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (405,808 bytes, under 1 MB, max symbol version `GLIBC_2.34`, statically linked against `libstdc++` and `libgcc`) after verifying both source and binary SHA-256 digests against `halo/data/preprocessed/NATIVE_BUILD_MANIFEST.json`. On Linux `x86_64`, loading requires zero disk writes and no `g++` on `PATH` (works with read-only checkout and read-only `HF_HOME`). Fallback compilation writes only to `TMPDIR` (never `HF_HOME`).
  - Full C++17 source: `halo/data/preprocessed/native_engine.cpp` (SHA-256: `fd84877376d775bf9aa540cb1d31134d20dcd7f1ca3dd71e24e55b0a914b8baa`)
  - Prebuilt Linux x86_64 binary: `halo/data/preprocessed/halo_native_prep_linux_x86_64.so` (SHA-256: `5d91546610994ab4c59954a444ca600727749016d185af7a8b4a8837ffecc1ec`)
  - Compiler: `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0`
  - Reproducible build command: `g++ -O3 -std=c++17 -shared -fPIC -pthread -mavx2 -mfma -mbmi2 -static-libstdc++ -static-libgcc -s halo/data/preprocessed/native_engine.cpp -o halo/data/preprocessed/halo_native_prep_linux_x86_64.so`
- **`int32` Arrow storage:** Tokenized `input_ids` and packed `seq_lengths` are stored as Arrow `list<int32>` and read as bit-exact `torch.long` tensors by downstream collators.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://github.com/marcelroed/gigatoken`

## Platforms used

- Local CPU workstation (PyTorch, `pytest`, `ruff 0.9.10`) for unit, packed-offline-GRPO parity, native RMSNorm parity, and Halo convention verification at `$0.00` cloud spend.
- **Hugging Face Jobs (`cpu-xl`, 16 vCPU, 124 GB RAM):** Ran the official 3-repeat `compare.py` CPU benchmark for `mistral-small-4-data-processing-cpu16` (`benchmarks/hastega_cpu_result.json`, gain 45.7409).

## Zero-Sync Mask, Raw-Stream Triton Launch, and Cached-Offset Grouped GEMM

- `halo/kernels/active_token_flce.py` precomputes `mask_all_ones` and `mask_shape` on CPU before H2D transfer and short-circuits `transformers.masking_utils` all-ones checks without GPU-to-host syncs.
- `halo/kernels/fast_launch.py` caches compiled Triton launchers on raw CUDA streams across Mistral 4 MLA RoPE, expand-KV, fused router, fused GLU, and MoE permute/route-sort.
- `halo/kernels/grouped_mm.py` runs a TorchScript single-stream cached-offset loop on pre-Hopper GPUs across all local experts while leaving SM90+ on native CUTLASS `F.grouped_mm`.
- `halo/kernels/mistral4_fused.py` fuses Mistral 4 MLA interleaved RoPE, Llama-4 query scaling, and KV expansion into one Triton launch (`_FusedMistral4MLARopeExpandKV`) with prebuilt `_fast_launch` cache keys across MLA, fused router, fused GLU, MoE permute, and static-layout `AdamWBF16`.
- Pilot 6-pair interleaved AB/BA on RTX 3060 Ti (`HALO_MOE_TRITON_GROUPED_MM=0`, 15-step deterministic max loss diff `0.00000000`, `0/121` router flips, 2/8-rank Gloo and SM90 `< 4.0x` cold-launch gate passed): `mistral4_mla_moe_sft` `2.1167x` vs `db5cca3f` (`100.605 -> 47.529 ms`, `CI95=[1.9983, 2.1661]`, `6/6` wins; `1.1590x` over prior GPU stack, `55.763 -> 48.115 ms`, `6/6` wins).