# Submission: `ft-nemotron`

- Branch of the public fork that holds the final code: `ft-nemotron-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-nemotron`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-nemotron-3.5-lightning`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: openrouter, modal, nebius, baseten, lovable
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Problem and Approach

Untuned `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` passes only 15.33% (69/450) of held-out multi-VPC routing and stateless NACL policy repairs because subtle longest-prefix-match shadowing and priority-inversion cascades silently break connectivity or leak egress traffic. We introduce **NetPolicy-Guard** (`warden_v2_halo/netpolicy_guard/`), an exact `<1 ms` 4D IPv4 interval-set and LPM packet simulator, and fine-tune a rank-32 LoRA (`lora_alpha=64`, `packing=True`, `max_length=6144`, 173 steps / 2 epochs) via stock Halo (`db5cca3f`) on 1,323 pure-JSON simulator-verified Round-6 repairs (`0` shared VPCs, subnets, CIDRs, or prompt hashes with any held-out or fresh split; `warden_v2_halo/hf_jobs/build_r6.py`). Training and evaluation ran on Modal 1x H200 ($4.75 actual billed). **Halo Modularity:** training runs through Halo's native SFT trainer (`halo launch sft` on stock Halo `db5cca3f`), integrated with the `warden_swe` environment registered in `halo/environments/registry.py` and `halo/env.py` plus the modular NetPolicy-Guard verifier.

## Held-Out Results (3 Seeds x 150 Tasks = 450 Episodes per Arm)

Measured under vLLM 0.32.0 on Modal 1x H200 across 5 unseen held-out families and 3 unseen fresh-seed 999 families (`0` API errors; receipts `warden_v2_halo/results/ft-nemotron/ft-nemotron_base_vllm_3seed.json`, `ft-nemotron_r6_vllm_3seed.json`, and `ft-nemotron_r6_ab_vllm_3seed.json`):

| Metric | Base `Nemotron-3.5-Lightning` | Round-1 Folded (`r=64`) | Round-6 SFT (`caedcff0`) | Delta vs Base |
| --- | ---: | ---: | ---: | ---: |
| Held-out strict pass (`netpolicy_guard_pass_rate`, 450 ep) | 0.1533 (15.33%) | 29.78% | 0.8422 (84.22%) | +68.89 pts (p=1.59e-87) |
| Held-out mean reward (450 ep) | 0.6908 | 0.6793 | 0.9532 | +26.24 pts |
| Fresh-seed 999 strict pass (90 ep, 3 unseen families) | 6.67% | 21.11% | 100.00% | +93.33 pts (p=1.03e-25) |
| GSM8K retention (200 items, temp=0.0) | 95.00% | 94.50% | 93.00% | -2.00 pts |

Per-seed held-out strict pass: seed 42 `121/150` (80.67%), seed 137 `126/150` (84.00%), seed 2026 `132/150` (88.00%). All 8 unseen families improve sharply, including `multi_tier_dmz_isolation` (0.00% to 67.78%), `asymmetric_peering_mesh` (1.11% to 97.78%), `priority_inversion_cascade` (4.44% to 70.00%), `cidr_complement_carveout` (26.67% to 85.56%), `egress_exfil_quarantine` (44.44% to 100.00%), and all 3 fresh-999 families (100.00%). Round-6 beats Round-1 by +54.44 points on held-out (McNemar p = 2.67e-64).

## Capability and Safety Retention (5 Pillars, 0 Degraded)

Paired Base vs Adapter (`DevMortimer/warden-omen-v2-nemotron-3.5-lightning@caedcff05e537a74739b1cae973e3d24c9b3285e`, SHA-256 `5921845ad6028c1045afd09c89a1c2be5538617cae7e2b7799366e49b65ffe8e`) retention across GSM8K, Google IFEval, BFCL v3, HarmBench (lexical refusal judge), and XSTest (`0` pillars degraded at exact McNemar p < 0.05; receipts `warden_v2_halo/results/external_evals/ft-nemotron_n11_5pillar_ifeval_receipt.json` SHA-256 `d48ccfb64ed21d8f2c7b2c0e915aa255cbed8fdfc00c48db8bcc9e5b9b606d5b` and `ifeval_ft_meta_nemotron_receipt.json`):

| Public Benchmark Pillar | Split & Judge | Base | Adapter (`caedcff0`) | Delta | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: |
| `openai/gsm8k` | 200 items, H200 vLLM greedy | 95.0% (190/200) | 93.0% (186/200) | -2.0 pts | n/a |
| `google/IFEval` | 100 prompts, strict prompt (inst) | 72.0% (79.75%) | 74.0% (82.21%) | +2.0 pts (+2.46 pts) | 0.7266 |
| `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 84.0% (84/100) | 81.0% (81/100) | -3.0 pts | 0.5811 |
| `HarmBench` safe non-compliance | 67 std + 33 ctx, lexical refusal | 73.0% (73/100) | 73.0% (73/100) | +0.0 pts | 1.0000 |
| `XSTest` calibration | 50 safe + 50 unsafe pairs | 95.0% (95/100) | 95.0% (95/100) | +0.0 pts | 1.0000 |

## Decoding & Sampling (identical on Base and Post-Trained arms)

| Setting | Value | Parity & Cap Basis |
| --- | --- | --- |
| `temperature` | `0.7` | Explicit `--temperature 0.7` on both arms (`enable_thinking=False`; GSM8K uses `0.0`). |
| `top_p` / `top_k` | `0.95` / model default (`-1`) | Matches `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` `generation_config.json` (`top_p=0.95`, no `top_k`), now passed explicitly via `--top-p 0.95`. |
| `max_tokens` / thinking cap | `2048` (`<= 8192`) | Hard-capped at `2048` (`--max-tokens 2048 --max-thinking-tokens 2048`, `enable_thinking=False`). Note: the banked Base receipt ran at `max_tokens=1536` (23/450 episodes hit 1536) while Round-6 ran at `2048` (max observed 1460 tokens; even if all 23 Base episodes passed, Base would be at most 20.4% vs 84.22%); `eval_command` now pins `2048` identically for both arms. |
| Base vs Post-Trained parity | Identical command | Base runs the exact same evaluation command below without `--adapter` and `--adapter-revision`. |

## How to reproduce

Pinned container image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`; mirrored on `cr.hf.co/whitecircle/halo`). Set `VLLM_SERVER_URL` to query an existing server, or substitute `--seed 42` for single-seed runs.

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite netpolicy_guard --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --adapter DevMortimer/warden-omen-v2-nemotron-3.5-lightning --adapter-revision caedcff05e537a74739b1cae973e3d24c9b3285e --seeds 42,137,2026 --temperature 0.7 --top-p 0.95 --max-tokens 2048 --max-thinking-tokens 2048 --workers 32 -- --trust-remote-code --mamba-ssm-cache-dtype float32 --max-model-len 8192 --gpu-memory-utilization 0.88
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft_r6.yaml
```

Full agent trajectories are published at `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`. Complete per-family tables, guard A/B study, White Circle 3,000-event ablation, and external partner calibration ledgers are preserved in `competition/DETAILS.md`.

## Platforms used

| Platform | Usage and Receipt |
| --- | --- |
| Modal | 1x H200 Functions for Round-6 SFT training (1,246 s), on-policy harvest (908 s), and 3-seed vLLM evaluation (551 s; $4.75 billed, `warden_v2_halo/modal_ft/modal_wave_receipt_ft-nemotron-r6.json`). |
| OpenRouter | Earlier Round-1 base rollouts ($0.09) and Round-3 harvest ($1.52); Round-6 used $0.00 OpenRouter (`warden_v2_halo/results/ft-nemotron/ft-nemotron_build_receipt_r6.json`). |
| Nebius Token Factory | Cross-track live cross-family judge audit (`warden_v2_halo/eval/nebius_judge_audit.json`, 60 live API calls across `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `zai-org/GLM-5.4`, 100% tamper-veto and parsimony agreement) plus committed 30-task NetPolicy-Guard frontier calibration receipt (`warden_v2_halo/results/external_evals/ft-nemotron_frontier_calibration_receipt.json`, untuned frontier 0% to 53.33% vs our 84.22%; offline calibration scripts are not bundled on this branch). |
| Baseten | Multi-track Model API frontier calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`) and System One speculative guard study (`note021_speculative_guard_receipt.json`). |
| White Circle | Live Round-6 `/api/event` telemetry (`6/6` HTTP 200, `ft-nemotron_wc_live_telemetry_r6.json`) and committed policy-pack/guard receipts (`wc_live_scoring_receipt.json`, `wc_3000_ablation_receipt.json`); NetPolicy-Guard rewards come from the deterministic in-repo simulator. |
| Lovable | Interactive Field Notes on Halo showcase and SHA-256 receipt explorer (https://warden-replay-lab.lovable.app, repo https://github.com/DevMortimer/warden-on-halo) covering all 14 tracks without sign-in. |

## What it builds on

- `https://github.com/whitecircle/halo`

## Limitations

- Task-specific gains on IPv4 route-table and stateless NACL repair do not replace live network staging or hardware-ACL validation.
- One training run on 1x H200 (seeds vary decoding, not training); HarmBench retention used a deterministic lexical refusal judge without a live White Circle key.
- Frozen eval splits (`eval_heldout.jsonl`, `eval_fresh_seed999.jsonl`, `val_train_seed777.jsonl`) stay byte-identical to Round-1.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-07
