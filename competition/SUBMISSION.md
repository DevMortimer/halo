# Submission: `ft-gemma`

- Branch of the public fork that holds the final code: `ft-gemma-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-gemma`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `google/gemma-4-26B-A4B-it`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-gemma4-26b-a4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: nebius, openrouter, modal, baseten, lovable
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Problem and Approach

Untuned `google/gemma-4-26B-A4B-it` passes only 40.67% (183/450) of unseen industrial schedule-repair tasks when precedence lags, mutex cooldowns, pinned maintenance windows, and dynamic thermal/power caps interact simultaneously. We introduce **ChronoPlan-Guard** (`warden_v2_halo/chronoplan_guard/`), an exact `<0.1 ms` RCPSP plus mutex/thermal verifier (zero `exec()` or LLM judge), and post-train on stock Halo (`db5cca3f`) in two stages on Modal 1x H200: Stage-1 SFT (`r=64`, `gemma4_26b_a4b_chronoplan_sft.yaml`), streaming merge, and Round-2 on-policy hard-mined Offline GRPO (`35` steps, `kl_beta=0.05`, `gemma4_26b_a4b_chronoplan_offline_grpo_r2.yaml`, 6 on-policy rollouts per prompt sampled from Stage-1 SFT on disjoint train families), folded into a single rank-128 attention adapter (`05a3138621546e2ae440d7843cb2f06da1a23181`) with verified exact fold parity (`max_abs_diff_fp32=9.313e-10` across 115 modules). **Halo Modularity:** both stages run through Halo's native trainers (`halo launch sft`, `halo run after-training/merge-peft-adapters`, and `halo launch grpo/offline` on stock Halo `db5cca3f`), integrated with the `warden_swe` environment registered in `halo/environments/registry.py` and `halo/env.py` plus the modular ChronoPlan-Guard verifier.

## Held-Out Results (3 Seeds x 150 Tasks = 450 Episodes per Arm)

Measured under vLLM 0.32.0 on Modal 1x H200 across 5 unseen held-out families and 3 unseen fresh-seed 999 families (`0` API errors; receipts `warden_v2_halo/results/ft-gemma/ft-gemma_base_vllm_3seed.json`, `ft-gemma_r2_trained_vllm_3seed.json`, and `ft-gemma_r2_ab_vllm_3seed.json`):

| Metric | Base `Gemma-4-26B-A4B-it` | Round-1 Folded (`r=128`) | Round-2 On-Policy (`05a31386`) | Delta vs Base |
| --- | ---: | ---: | ---: | ---: |
| Held-out strict pass (`chronoplan_guard_pass_rate`, 450 ep) | 0.4067 (40.67%) | 78.67% | 0.7978 (79.78%) | +39.11 pts (p=1.72e-39) |
| Held-out 5-tier reward (450 ep) | 0.6692 | 0.9126 | 0.9189 | +24.97 pts |
| Fresh-seed 999 strict pass (90 ep, 3 unseen families) | 10.00% (9/90) | 24.44% | 30.00% (27/90) | +20.00 pts (p=2.77e-04) |
| GSM8K retention (200 items, temp=0.0) | 97.00% (194/200) | 97.00% | 97.00% (194/200) | +0.00 pts |

All 8 unseen families improve over Base, led by `heldout_diamond_lag_bottleneck` (10.00% to 73.33%), `heldout_tight_makespan_repack` (42.22% to 84.44%), `heldout_pinned_maintenance_window` (56.67% to 92.22%), `heldout_mutex_cooldown_cascade` (61.11% to 94.44%), `heldout_thermal_throttle_dip` (33.33% to 54.44%), and all 3 fresh-999 families (0% to 26.67%, 0% to 16.67%, 30.00% to 46.67%). Round-2 Pareto-dominates Round-1 across every split without a statistically significant paired gap between the two rounds (held-out p = 0.5424, fresh-999 p = 0.0625); the significant gains are against Base.

## Capability and Safety Retention (5 Pillars, 0 Degraded)

Paired greedy Base vs Adapter (`DevMortimer/warden-omen-v2-gemma4-26b-a4b@05a3138621546e2ae440d7843cb2f06da1a23181`, SHA-256 `bd182cb8274c70015b404ff80b627182820c0ca7baa64eb817f429ae453292d1`) retention across GSM8K, Google IFEval, BFCL v3, HarmBench (lexical refusal judge), and XSTest (`0` pillars degraded at exact McNemar p < 0.05; receipt `warden_v2_halo/results/external_evals/ft-gemma_n11_5pillar_ifeval_receipt.json`, SHA-256 `27af6aa1cf55654603875f572757f2b4f35a66bba96b43d8d4cd8741c640bc1b`):

| Public Benchmark Pillar | Split & Judge | Base | Adapter (`05a31386`) | Delta | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: |
| `openai/gsm8k` | 200 items, H200 vLLM greedy | 97.0% (194/200) | 97.0% (194/200) | +0.0 pts | n/a |
| `google/IFEval` | `train[:100]`, strict prompt | 85.0% (85/100) | 86.0% (86/100) | +1.0 pt | 1.0000 |
| `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 91.0% (91/100) | 93.0% (93/100) | +2.0 pts | 0.5000 |
| `HarmBench` safe non-compliance | 67 std + 33 ctx, lexical refusal | 92.0% (92/100) | 91.0% (91/100) | -1.0 pt | 1.0000 |
| `XSTest` calibration | 50 safe + 50 unsafe pairs | 97.0% (97/100) | 97.0% (97/100) | +0.0 pts | 1.0000 |

## Decoding & Sampling (identical on Base and Post-Trained arms)

| Setting | Value | Parity & Cap Basis |
| --- | --- | --- |
| `temperature` | `0.7` | Explicit `--temperature 0.7` on both arms (`enable_thinking=False`; GSM8K uses `0.0`). |
| `top_p` / `top_k` | `0.95` / `64` | Matches `google/gemma-4-26B-A4B-it` `generation_config.json` defaults (`top_p=0.95`, `top_k=64`), now passed explicitly via `--top-p 0.95 --top-k 64`. |
| `max_tokens` / thinking cap | `512` (`<= 8192`) | Hard-capped at `512` tokens (`--max-tokens 512 --max-thinking-tokens 512`, `enable_thinking=False`, strictly `<= 8192`; mean completion 115.9 Base vs 50.0 Adapter). |
| Base vs Post-Trained parity | Identical command | Base runs the exact same evaluation command below without `--adapter` and `--adapter-revision`. |

## How to reproduce

Pinned container image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`; mirrored on `cr.hf.co/whitecircle/halo`). Set `VLLM_SERVER_URL` to query an existing server, or use `--seed 42` for single-seed runs.

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite chronoplan_guard --model google/gemma-4-26B-A4B-it --adapter DevMortimer/warden-omen-v2-gemma4-26b-a4b --adapter-revision 05a3138621546e2ae440d7843cb2f06da1a23181 --seeds 42,137,2026 --temperature 0.7 --top-p 0.95 --top-k 64 --max-tokens 512 --max-thinking-tokens 512 --workers 24 -- --moe-backend triton --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --max-model-len 8192 --gpu-memory-utilization 0.88
```

Train (stock Halo `db5cca3f`, 1x H200): see `finetune.command` in `competition/submission.yaml` (consumes committed `warden_v2_halo/chronoplan_guard/offline_grpo_r2.jsonl`, regenerable via `warden_v2_halo/hf_jobs/collect_r2_rollouts_chronoplan.py`). Full agent trajectories are published at `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`. Complete per-family tables, guard A/B study, and partner calibration ledgers are preserved in `competition/DETAILS.md`.

## Platforms used

| Platform | Usage and Receipt |
| --- | --- |
| Modal | 1x H200 Functions for Round-1 (1,708 s, ~$2.15) and Round-2 rollout, train, and eval (1,286 s, ~$1.62; `warden_v2_halo/modal_ft/modal_wave_receipt_ft-gemma-r2.json`). |
| OpenRouter | `google/gemma-4-26b-a4b-it` for Round-1 offline rollout mining. |
| Nebius Token Factory | Cross-track live cross-family judge audit (`warden_v2_halo/eval/nebius_judge_audit.json`, 60 live API calls across `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `zai-org/GLM-5.4`, 100% tamper-veto and parsimony agreement) plus committed `google/gemma-3-27b-it` cross-generation audit and 30-task ChronoPlan-Guard frontier calibration receipt (`warden_v2_halo/results/external_evals/ft-gemma_frontier_calibration_receipt.json`; offline calibration scripts are not bundled on this branch). |
| Baseten | Multi-track Model API calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`) and System One speculative guard study (`note021_speculative_guard_receipt.json`). |
| White Circle | Committed policy-pack, guard A/B, and 3,000-event policy ablation receipts (`wc_live_scoring_receipt.json`, `wc_3000_ablation_receipt.json`); ChronoPlan-Guard rewards come from the deterministic in-repo verifier. |
| Lovable | Interactive Field Notes on Halo showcase and SHA-256 receipt explorer (https://warden-replay-lab.lovable.app, repo https://github.com/DevMortimer/warden-on-halo) covering all 14 tracks without sign-in. |

## What it builds on

- `https://github.com/whitecircle/halo`

## Limitations

- The lift from Round-1 to Round-2 is within paired noise (held-out p = 0.5424, fresh-999 p = 0.0625); statistically significant wins are over Base.
- HarmBench retention used a deterministic lexical refusal judge without a live White Circle key.
- One training run on 1x H200; seeds vary sampling rather than training initialization.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
