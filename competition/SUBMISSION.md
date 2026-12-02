# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gemma4-26b-a4b-sft-ep2`
- Best-use tracks: none
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-gemma-stacked`

## What changed and why

Universal Halo Stack + Custom Chunked Softcapped FLCE and Fused Router/Attention for Gemma 4 26B-A4B. Composes the Universal Halo Stack (lock-free tokenization/packing, parallel safetensors + async offload, sparse BF16 delta sync, shared-prefix tree attention, pipelined DeepEP + FSDP2 prefetch + Revolve/SAC) with custom 256 MiB chunked softcapped linear cross-entropy for Gemma 4's 262k vocab (1.59x vs eager, 5.50x vs stock Liger, -76.5% VRAM), Triton MoE router, split-D global head_dim=512 attention fast path, and SAC-safe atomic fused LoRA.

## Result

- Metric: `tokens per second per GPU` (`tokens/s/GPU`)
- Conditions: Verified on single-GPU bf16 interleaved E2E benchmarks on 6fe2d75d: Gemma 4 MoE LoRA SFT 1.599x vs stock (1.186x vs single patch) and -48.5% VRAM (0.0087% 25-step drift), plus standalone chunked softcapped FLCE 1.59x vs eager and 5.50x vs stock Liger (-76.5% VRAM; V=262k S=4096 fits in 1,846 MB). Pending official 2x B200 compare.py sweep.
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 8192x1
```

Hardware: 2x B200 (approx. 8 min).

## Platforms used

Local workstation CPU and single-GPU CUDA verification completed; no cloud partner receipts are claimed yet (Modal Hopper/Blackwell reference sweeps will be added to partner_tracks only after verified execution receipts land prior to final_review: true).

## What it builds on

- `https://github.com/whitecircle/halo`

## Limits

Applies to causal-LM training paths where labels/shift_labels are provided and return_logits is false.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
