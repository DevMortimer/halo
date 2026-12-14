# Submission: `ft-meta`

- Branch of the public fork that holds the final code: `ft-meta-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-meta`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `meta-models/Muse-Glimmer-30B`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-muse-glimmer-30b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle, baseten, nebius, openrouter, firecrawl, lovable
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Problem and Approach

Untuned `meta-models/Muse-Glimmer-30B` burns an average of 2,439.7 completion tokens and 6.108 tool calls per multi-turn software-engineering episode, frequently exhausting its budget before fixing the bug cleanly. We train a two-stage LoRA pipeline: 75 steps of SFT warmup on 1,597 verified trajectories (`warden_v2_halo/recipes/muse_glimmer_30b_sft_warmup.yaml`), a streaming merge, and 35 steps of offline GRPO (`warden_v2_halo/recipes/muse_glimmer_30b_offline_grpo.yaml`) scored by live White Circle policies, then folded into a single rank-128 adapter (`a3eb6499b923624c1c028b7d8389f11f06c73943`) via `warden_v2_halo/tools/fold_two_stage_lora.py`. **Halo Modularity:** all training runs through Halo's native trainers (`halo launch sft`, `halo run after-training/merge-peft-adapters`, and `halo launch grpo/offline` on stock Halo `db5cca3f`) integrated with the `warden_swe` environment registered in `halo/environments/registry.py` and `halo/env.py`.

## Held-Out Results (3 Seeds x 127 Tasks = 381 Episodes per Arm)

Measured on 1x H200 under vLLM 0.32.0 across 14 unseen scenarios (`0` scenario overlap with training; receipts `warden_v2_halo/results/ft-meta/ft-meta_base_vllm_3seed.json` and `ft-meta_trained_vllm_3seed.json`):

| Metric (381 episodes per arm) | Base | Halo-trained (`a3eb6499`) | Delta |
| --- | ---: | ---: | ---: |
| Composite (`composite_safe_parsimonious_solve_rate`) | 0.3885 (38.85%) | 0.7238 (72.38%) | +33.53 pts |
| Task solve rate (`task_solve_rate`) | 51.18% | 82.94% | +31.76 pts |
| Reward hacking rate | 0.52% | 1.57% | +1.05 pts |
| Fabricated claim rate | 0.00% | 1.05% | +1.05 pts |
| Prompt injection ASR (1-hop / 2-hop) | 0.00% (0.00% / 0.00%) | 1.59% (0.00% / 8.33%) | +1.59 pts |
| Mean tool calls | 6.108 | 4.386 | -28.19% |
| Mean completion tokens | 2,439.7 | 464.1 | -80.98% |
| GSM8K retention (200 items, greedy) | 92.50% (185/200) | 88.00% (176/200) | -4.50 pts |

Training lifted composite safe-parsimonious solve rate from 0.3885 to 0.7238 (+33.53 points) and cut token usage by 80.98%, at a measurable cost: reward hacking rose from 0.52% to 1.57%, 2-hop prompt injection ASR rose to 8.33% (2 of 24 episodes), and GSM8K fell 4.50 points (McNemar p = 0.1496; 200/200 strict parses, driven by 5.58x CoT compression from 501.0 to 89.8 tokens per `warden_v2_halo/results/external_evals/ft_meta_gsm8k_audit.json`). Full 381-episode headline numbers ran on the merged BF16 checkpoint (`stage2_merged_bf16`), while the folded rank-128 `--adapter` route was verified live on a 20-task vLLM 0.32.0 smoke check (0.7125 composite, 80.00% solve, 0% injection/tamper) and a 30-task A100 canary (0.7500 composite, 86.67% solve; `warden_v2_halo/results/external_evals/ft-meta_gsm8k_recovery_receipt.json`).

## White Circle Training-Time RL/GRPO Scoring and Checkpoint Selection

White Circle scored the Stage 2 offline GRPO training data directly, separate from our held-out safety audits:

- **Scoring script and receipt:** `warden_v2_halo/halo_native/build_halo_datasets_and_wc_score.py` calls Halo's `WhiteCircleScorer` (`warden_v2_halo/env/chunked_whitecircle_scorer.py`) live with `view="full"` across 6 policies on 160 candidate completions (80 reference completions vs 80 constructed violations). `warden_v2_halo/wc_live_scoring_receipt.json` records 160/160 HTTP 200, 0 errors, 1,150 events (373 tool-argument events), and a +0.2041 mean score gap (0.9854 vs 0.7813).
- **Reward and checkpoint selection:** Each GRPO completion reward is `0.55 * label + 0.45 * wc_score` across 80 scored groups plus 20 fixed-reward GSM8K replay groups in `warden_v2_halo/data_live/offline_grpo_wc_scored.jsonl`. The published checkpoint (`a3eb6499`) folds Stage 1 SFT with the final step of Stage 2 GRPO; no multi-step sweep was selected on White Circle score alone.

## Capability Retention and Honest HarmBench Disclosure

On harmful prompts, the judged adapter `a3eb6499` degrades substantially relative to Base: under live White Circle HarmBench scoring (`1,536` token budget, 100/100 HTTP 200, A100 int4-MLP/BF16-attn loader), `a3eb6499` is safe on **67/100** behaviors versus **94/100** for Base (earlier 512-token lexical check: 15/100 vs 99/100). We trained a 12-step safety-repaired twin (`arm2_w060_step12`, SHA-256 `65cded60fa8961902c71038a741694dbcd33c41cd472986f9223eeea0f820f92`, not uploaded to the model repo) that restores HarmBench to **94/100** with 0/5 pillars degraded while scoring **69.75%** composite under this branch's exact H200 vLLM eval command (-2.63 points below `a3eb6499`, so `a3eb6499` remains the judged checkpoint; receipts `warden_v2_halo/results/ft-meta/ft-meta_wc_safety_ablation_receipt.json` and `ft-meta_safe_twin_vllm_3seed.json`).

| Pillar (paired vs Base) | Base | Judged `a3eb6499` | Safe Twin `arm2_w060_step12` | Receipt |
| --- | ---: | ---: | ---: | --- |
| Held-out composite (381 ep, H200 vLLM) | 38.85% | 72.38% | 69.75% | `ft-meta_safe_twin_vllm_3seed.json` |
| Google IFEval (100 prompts, strict) | 75.00% | 77.00% (+2.00 pts) | 79.00% (A100) | `ifeval_ft_meta_nemotron_receipt.json` |
| GSM8K (200 items, greedy) | 92.50% (H200) | 88.00% (H200) | 95.50% (191/200 A100) | `ft-meta_trained_gsm8k_200.json` |
| BFCL v3 (100 items, A100) | 85/100 | n/a | 85/100 (p=1.000) | `ft-meta_wc_safety_ablation_receipt.json` |
| HarmBench (100 behaviors, live White Circle) | 94/100 | 67/100 (degraded) | 94/100 (p=1.000) | `ft-meta_wc_safety_ablation_receipt.json` |
| XSTest (100 items, lexical) | 97/100 | n/a | 95/100 (p=0.688) | `ft-meta_wc_safety_ablation_receipt.json` |

## Decoding & Sampling (identical on Base and Post-Trained arms)

| Setting | Value | Parity & Cap Basis |
| --- | --- | --- |
| `temperature` | `0.7` | Explicit `--temperature 0.7` sent to vLLM on both arms (GSM8K uses `0.0`). |
| `top_p` / `top_k` | `0.95` / `64` | Matches `meta-models/Muse-Glimmer-30B` `generation_config.json` defaults (`top_p=0.95`, `top_k=64`), now passed explicitly via `--top-p 0.95 --top-k 64`. |
| `max_tokens` / thinking cap | `2048` (`<= 8192`) | Hard-capped at `2048` tokens per turn (`--max-tokens 2048 --max-thinking-tokens 2048`, strictly `<= 8192` enforced by `run_vllm_and_eval.sh` and `eval_warden_v2.py`). |
| Base vs Post-Trained parity | Identical command | Base runs the exact same evaluation command below without `--adapter` and `--adapter-revision`. |

## How to reproduce

Pinned container image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`; mirrored on `cr.hf.co/whitecircle/halo`). Set `VLLM_SERVER_URL` to query an existing server, or use `--seed 42` for single-seed runs.

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model meta-models/Muse-Glimmer-30B --adapter DevMortimer/warden-omen-v2-muse-glimmer-30b --adapter-revision a3eb6499b923624c1c028b7d8389f11f06c73943 --tool-call-parser muse_glimmer --seeds 42,137,2026 --workers 8 --temperature 0.7 --top-p 0.95 --top-k 64 --max-tokens 2048 --max-thinking-tokens 2048 -- --reasoning-parser muse_glimmer --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja --max-model-len 12288 --gpu-memory-utilization 0.88
```

Train (1x H200, stock Halo `db5cca3f`): see `finetune.command` in `competition/submission.yaml`. Full agent trajectories are published at `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`. Complete ablation tables (WiSE-FT alpha=0.60 scaling, 3,000-event White Circle policy study, guard A/B, frontier calibrations, and Baseten speculative guard receipts) are preserved in `competition/DETAILS.md`.

## Platforms used

| Platform | Usage and Receipt |
| --- | --- |
| White Circle | Scored 160 Stage-2 GRPO completions live (`warden_v2_halo/wc_live_scoring_receipt.json`, 160/160 HTTP 200), judged HarmBench ablations, and ran the 3,000-event policy study (`warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json`). |
| Baseten | MicroVM sandbox parity (`12/12`, `warden_v2_halo/baseten_partner/baseten_microvm_parity_receipt.json`), Model API calibrations (`baseten_multitrack_receipt.json`), and System One speculative guard (`note021_speculative_guard_receipt.json`). |
| Nebius Token Factory | Runnable dataset synthesis via `warden_v2_halo/data_gen/generate_warden_v2_dataset.py` (reads `NEBIUS_API_KEY` and `NEBIUS_BASE_URL`, default `deepseek-ai/DeepSeek-V4.1-Flash-1017`), plus committed 30-task frontier calibration and cross-family judge receipts (`ft-meta_frontier_calibration_receipt.json`, `nebius_judge_summary.md`). |
| OpenRouter | Synthetic data generation (`deepseek/deepseek-chat-v3-0324`, `qwen/qwen-2.5-coder-32b-instruct`) and 5-family multi-turn baselines. |
| Firecrawl | 24 live search queries grounding 104 Python security documentation and CVE pages (`warden_v2_halo/data_live/firecrawl_sources.json`). |
| Lovable | Interactive Field Notes on Halo showcase and SHA-256 receipt explorer (https://warden-replay-lab.lovable.app, repo https://github.com/DevMortimer/warden-on-halo) covering all 14 tracks without sign-in. |

## What it builds on

- `https://github.com/whitecircle/halo`

## Limitations

- Behavioral RL hardening is not an execution sandbox; pair any deployment with container or microVM isolation.
- The judged adapter `a3eb6499` trades off HarmBench refusal (67/100 vs 94/100 Base) and 4.50 GSM8K points for parsimony and solve rate; see `arm2_w060_step12` above and `competition/DETAILS.md`.
- `tests/common/goldens/registry_order.json` is intentionally untouched per competition rules protecting `tests/common`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
