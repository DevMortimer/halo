# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `qwen3-4b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-hf-qwen3-stacked`

## What changed and why

Universal Halo Stack + Chunked FLCE v2 and Atomic Fused LoRA for Qwen3 / Qwen3.5. Composes the zero-conflict Universal Halo Stack (lock-free Arrow tokenization and BFD packing, parallel safetensors loading and async pinned boundary offload, register-fused sparse BF16 delta weight sync in AdamWBF16, shared-prefix tree packing with online-LSE attention for GRPO/DPO/SMPO, modulo-pipelined DeepEP + FSDP2 prefetch + bit-exact Revolve/SAC checkpointing, active-patch registry, and per-rank Triton cache isolation) with Universal Chunked FLCE v2 and SAC-safe atomic custom_op fused LoRA linear for Qwen3 and Qwen3.5.

## Result

- Metric: `tokens per second per GPU` (`tokens/s/GPU`)
- Conditions: Verified on single-GPU bf16 interleaved E2E benchmarks: Qwen3 LoRA SFT 1.454x speedup and -17.4% VRAM (0.0003% 25-step drift), GRPO G=4 2.428x (0.0050% drift), GRPO G=8 3.081x (0.0022% drift), 0 host syncs, and bit-exact SAC determinism. Pending official B200/H200 compare.py sweep.
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 8192x1
```

Hardware: 1x B200 (approx. 10 min).

## Platforms used

Local workstation CPU and single-GPU CUDA verification completed; no cloud partner receipts are claimed yet (Modal Hopper/Blackwell reference sweeps will be added to partner_tracks only after verified execution receipts land prior to final_review: true).

## What it builds on

- `https://github.com/whitecircle/halo`

## Limits

Pending official Hopper/Blackwell compare.py sweep measurements before setting final_review: true.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
