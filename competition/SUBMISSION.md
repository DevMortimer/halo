# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gpt-oss-20b-sft-ep8`
- Best-use tracks: none
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `opt-gpt-oss-stacked`

## What changed and why

Universal Halo Stack + Fused MoE Gate/Up Bias, Sink Flash Attention, and FLCE for gpt-oss-20b. Composes the Universal Halo Stack (lock-free Arrow tokenization/packing, parallel safetensors + async boundary offload, register-fused sparse BF16 delta weight sync, shared-prefix tree attention, and modulo-pipelined DeepEP + FSDP2 prefetch + bit-exact Revolve/SAC) with gpt-oss-20b fused contiguous gate_up grouped GEMM, fused Triton expert bias and unpermute kernels, sink-carrying Flash attention, and chunked FLCE.

## Result

- Metric: `tokens per second per GPU` (`tokens/s/GPU`)
- Conditions: Verified on single-GPU bf16 interleaved E2E benchmarks on 6fe2d75d: gpt-oss MoE LoRA SFT 1.476x vs stock (1.165x vs single patch) and -39.1% VRAM (0.0021% 25-step drift), bit-exact sparse BF16 delta sync (39x to 303x smaller RL sync payloads), and zero file conflicts. Pending official 8x B200 compare.py sweep.
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 8192x1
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
