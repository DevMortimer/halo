# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `mistral-small-4-sft-ep8`
- Best-use tracks: none
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-mistral-stacked`

## What changed and why

Universal Halo Stack + 6-in-1 Fused Triton FLCE, MLA RoPE, Norms, and SwiGLU for Mistral 4 & Ministral 3. Composes the Universal Halo Stack (lock-free tokenization/packing, parallel safetensors + async offload, sparse BF16 delta sync, shared-prefix tree attention, pipelined DeepEP + FSDP2 prefetch + Revolve/SAC) with 6-in-1 Mistral 4 and Ministral 3 optimizations: chunked FLCE, deterministic Triton RoPE + Llama-4 query scale for GQA and MLA, Triton RMSNorm/Add+RMSNorm/KV-split-norm, fused SwiGLU, EP router fast path with shared-expert stream overlap, and SAC-safe atomic fused LoRA.

## Result

- Metric: `tokens per second per GPU` (`tokens/s/GPU`)
- Conditions: Verified on single-GPU bf16 interleaved E2E benchmarks: Mistral 4 MoE LoRA SFT 1.418x and -38.1% VRAM (0.0004% 25-step drift), Ministral 3 LoRA SFT 1.444x and -18.9% VRAM (0.0001% drift), Ministral 3 GRPO G=4 2.748x (0.0021% drift), and bit-exact SAC determinism. Pending official 8x B200 compare.py sweep.
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-sft-ep8 --point 8192x1
```

Hardware: 8x B200 (approx. 10 min).

## Platforms used

Local workstation CPU and single-GPU CUDA verification completed; no cloud partner receipts are claimed yet (Modal Hopper/Blackwell reference sweeps will be added to partner_tracks only after verified execution receipts land prior to final_review: true).

## What it builds on

- `https://github.com/whitecircle/halo`

## Limits

Pending official 8x B200 compare.py sweep measurements before setting final_review: true.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
