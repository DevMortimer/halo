# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-meta-stacked`

## What changed and why

Universal Halo Stack + Chunked Muse FLCE, Fused Triton Kernels, and Shard-Grouped EP Loader for Meta Muse. Composes the Universal Halo Stack (lock-free tokenization/packing, parallel expert fuser + async offload, sparse BF16 delta sync, shared-prefix tree attention, pipelined DeepEP + FSDP2 prefetch + Revolve/SAC) with Meta Muse Glimmer 30B and Muse Spark Open (816B-A42B) optimizations: 256 MiB chunked MuseHeadTransform FLCE (2.37x, -2.90 GiB VRAM), shard-grouped sequential safetensors EP loader, deterministic Triton norms and gates (up to 15.96x), and SAC-safe atomic fused LoRA.

## Result

- Metric: `tokens per second per GPU` (`tokens/s/GPU`)
- Conditions: Verified on single-GPU bf16 interleaved E2E benchmarks: Muse Glimmer LoRA SFT 1.697x and -34.9% VRAM (0.0006% 25-step drift), Muse Spark MoE LoRA SFT 1.312x and -42.7% VRAM (0.0022% drift), and bit-exact SAC determinism. Pending official B200 compare.py sweep.
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 8192x1
```

Hardware: 1x B200 (approx. 10 min).

## Platforms used

Local workstation CPU and single-GPU CUDA verification completed; no cloud partner receipts are claimed yet (Modal Hopper/Blackwell reference sweeps will be added to partner_tracks only after verified execution receipts land prior to final_review: true).

## What it builds on

- `https://github.com/whitecircle/halo`

## Limits

Pending official 1x B200 (Muse Glimmer) and 8x B300 (Muse Spark) compare.py sweeps before final_review: true.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
