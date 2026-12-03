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

## Differences and limitations

- Fused Triton kernels accumulate softmax, normalization, and rotary reductions in FP32 and cast outputs back to the run dtype (BF16/FP32), supporting arbitrary non-power-of-two sequence lengths and packed `position_ids`.
- Every optimization is controlled by an explicit `HALO_*` flag in `halo/env.py` and `agent-docs/reference/configuration-reference.md` for instant fallback to stock behavior.
- Pre-cloud pilot: verified on CPU PyTorch (78 passed tests, 1,039 Halo convention subtests, `Mistral4ForCausalLM` packed vs serial offline-GRPO gradient `cos > 0.99999` and relative loss diff `< 1e-5`, `EPMistral4MoELayer` direct router parity `< 1e-6`, `Mistral4RMSNorm` native `F.rms_norm` parity, `ruff 0.9.10` 0 errors). CUDA Triton kernel execution and 8-GPU `compare.py run mistral-small-4-offline-grpo-ep8` benchmark capture are queued prior to setting `final_review: true`.

## Platforms used

- Local CPU workstation (PyTorch, `pytest`, `ruff 0.9.10`) for unit, packed-offline-GRPO parity, native RMSNorm parity, and Halo convention verification at `$0.00` cloud spend.
