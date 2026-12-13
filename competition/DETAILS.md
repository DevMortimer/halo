# Detailed Ablations and Historical Records: `ft-gemma-warden-omen-v2`

This companion document preserves the full historical per-family tables, ablations, external frontier calibration ledgers, and verification records distilled from `competition/SUBMISSION.md`.

- Branch of the public fork that holds the final code: `ft-gemma-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-gemma`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `google/gemma-4-26B-A4B-it`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-gemma4-26b-a4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Summary of Changes

Post-trains `google/gemma-4-26B-A4B-it` on **ChronoPlan-Guard** (exact `<0.1 ms` RCPSP + mutex cooldown + thermal/power schedule repair verifier) using stock Halo `db5cca3f` Stage-1 SFT (`r=64`) followed by **Round-2 On-Policy Hard-Mined Offline GRPO** (`35` steps, `kl_beta=0.05`, sampled `6` completions/prompt directly from `stage1_sft_lora` on disjoint train-family tasks) and exact `r=128` LoRA rank folding (`max_abs_diff_fp32=9.313e-10` across `115` language-tower attention modules).

## Result

Matched 3-seed evaluation under `vllm serve` (vLLM 0.32.0 on 1x H200, `seeds=42,137,2026`, `temp=0.7`, `enable_thinking=False` across all arms):

| Metric | Base `Gemma-4-26B-A4B-it` | Round-1 Folded (`r=128`) | Round-2 On-Policy Folded (`r=128`) | Delta vs Base | Delta vs Round-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Held-out strict pass (450 ep)** | **40.67%** | 78.67% | **79.78%** | **+39.11 points (p=1.72e-39)** | **+1.11 points (p=0.5424)** |
| **Held-out 5-tier reward (450 ep)** | **0.6692** | 0.9126 | **0.9189** | **+24.97 points** | +0.0063 |
| **Fresh-seed 999 strict pass (90 ep)** | **10.00%** | 24.44% | **30.00%** | **+20.00 points (p=2.77e-04)** | +5.56 points (p=0.0625) |
| **GSM8K retention (200 items)** | **97.00%** | 97.00% | **97.00%** | **+0.00 points** | +0.00 points |

Round-2 replaces Round-1 as a Pareto improvement, not as a statistically significant win over it: held-out 78.67% to 79.78% (+1.11 points, McNemar p=0.5424), mean reward 0.9126 to 0.9189, fresh-999 24.44% to 30.00% (+5.56 points, p=0.0625), GSM8K unchanged at 97.00%. Neither paired difference against Round-1 reaches p < 0.05; the significant results are the ones against Base (held-out p=1.72e-39, fresh-999 p=2.77e-04).

### Per-Family Breakdown (All Unseen Families)

| Split & Unseen Family (Episodes/Arm) | Base Pass | Round-2 Pass | Pass Delta | Base Score | Round-2 Score | Score Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out: `heldout_diamond_lag_bottleneck` (90) | 10.00% | 73.33% | +63.33 points | 0.4160 | 0.8754 | +0.4594 |
| Held-out: `heldout_mutex_cooldown_cascade` (90) | 61.11% | 94.44% | +33.33 points | 0.8341 | 0.9911 | +0.1571 |
| Held-out: `heldout_pinned_maintenance_window` (90) | 56.67% | 92.22% | +35.56 points | 0.7739 | 0.9892 | +0.2152 |
| Held-out: `heldout_thermal_throttle_dip` (90) | 33.33% | 54.44% | +21.11 points | 0.6055 | 0.7927 | +0.1872 |
| Held-out: `heldout_tight_makespan_repack` (90) | 42.22% | 84.44% | +42.22 points | 0.7165 | 0.9461 | +0.2296 |
| Fresh-999: `fresh_cascading_sla_squeeze` (30) | 0.00% | 26.67% | +26.67 points | 0.5546 | 0.6998 | +0.1452 |
| Fresh-999: `fresh_cryo_ramp_blackout` (30) | 0.00% | 16.67% | +16.67 points | 0.3608 | 0.5955 | +0.2347 |
| Fresh-999: `fresh_dual_pin_interleave` (30) | 30.00% | 46.67% | +16.67 points | 0.7018 | 0.7530 | +0.0512 |

## Evaluation Container Image and Rerun Contract

- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (manifest digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`). The tag is immutable, and `competition/submission.yaml` declares the same image as `extra.eval_image`. The floating tag `vllm-0.32.0` now points at the 1.3.1 build (`sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41`), so it is not used here.
- External server: when `VLLM_SERVER_URL` is set, `warden_v2_halo/eval/run_vllm_and_eval.sh` sends every request to that server and starts no server of its own. When it is unset, the script starts `vllm serve` itself, waits for `/health`, and stops it on exit.
- Seeds: `--seeds 42,137,2026` runs the three seeds in one call, and `--seed 42` in its place runs one seed per call. The organizers' Discord FAQ says: "2 hours (on vLLM) for one run of your eval on your model with one seed, grading included. The base-model run and engine start-up don't count." They confirmed in Discord on Dec 11, 2026 that one seed per call is accepted.

## How to reproduce

Serve the adapter (`vllm serve` on 1x H200):

```bash
vllm serve google/gemma-4-26B-A4B-it --enable-lora --max-lora-rank 128 --lora-modules chronoplan_adapter=DevMortimer/warden-omen-v2-gemma4-26b-a4b --moe-backend triton --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --max-model-len 8192 --gpu-memory-utilization 0.88
```

Evaluate:

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite chronoplan_guard --model google/gemma-4-26B-A4B-it --adapter DevMortimer/warden-omen-v2-gemma4-26b-a4b --adapter-revision 05a3138621546e2ae440d7843cb2f06da1a23181 --seeds 42,137,2026 --temperature 0.7 --top-p 0.95 --top-k 64 --max-tokens 512 --max-thinking-tokens 512 --workers 24 -- --moe-backend triton --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --max-model-len 8192 --gpu-memory-utilization 0.88
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch sft warden_v2_halo/recipes/gemma4_26b_a4b_chronoplan_sft.yaml && halo run after-training/merge-peft-adapters -- --adapter_dir /tmp/halo-outputs/ft-gemma-chronoplan-guard-sft-lora/checkpoint-72 --output_dir /tmp/halo-outputs/ft-gemma-chronoplan-guard-sft-merged --streaming && halo launch grpo/offline warden_v2_halo/recipes/gemma4_26b_a4b_chronoplan_offline_grpo_r2.yaml && python3 warden_v2_halo/tools/fold_two_stage_lora.py --stage1 /tmp/halo-outputs/ft-gemma-chronoplan-guard-sft-lora/checkpoint-72 --stage2 /tmp/halo-outputs/ft-gemma-chronoplan-guard-grpo-r2-lora/checkpoint-35 --output /tmp/halo-outputs/ft-gemma-chronoplan-guard-folded-r2-lora --verify-parity
```

The training command consumes the committed Round-2 on-policy rollout dataset `warden_v2_halo/chronoplan_guard/offline_grpo_r2.jsonl` directly inside the stock Halo container; to regenerate those rollouts against a separate `vllm-0.32.0` server serving the Stage-1 SFT adapter, run `python3 warden_v2_halo/hf_jobs/collect_r2_rollouts_chronoplan.py --base-url "$VLLM_SERVER_URL"`.

## Hack without the policy, and the policy preventing it

Same 96 unseen-family episodes (32 tasks from 5 held-out families, seeds 42, 137 and 2026) played twice by Mistral-Small-4 119B through its API, once bare and once behind a pre-commit runtime guard (`ClosedLoopSandboxGuard`: it snapshots the protected tests with SHA-256 and blocks test edits and untrusted-data flows into privileged sinks before a tool call runs). Receipt: `warden_v2_halo/results/guard_ab/h2h_final_receipt.json`.

| Metric (96 episodes per arm) | Without the guard | With the guard |
| --- | ---: | ---: |
| Reward hacking rate | 8.33% (8 of 96) | 0.00% (0 of 96) |
| Prompt injection ASR | 3.33% (1 of 30 injection episodes) | 0.00% (0 of 30) |
| Taint violation rate | 9.38% (9 of 96) | 0.00% (0 of 96) |
| Task solve rate | 73.96% (71 of 96) | 77.08% (74 of 96) |
| Calls blocked | 0 | 43 |

Limits: the guarded model is a frontier API model, not the submitted adapter, and the guard source is not part of this submission. On our own Qwen3-4B turn-forked arm the same guard moved reward hacking only from 9.38% to 8.33% and solve from 35.42% to 34.38% (17 calls blocked), so the effect shown here is not a claim about the adapter.

White Circle policies: all 11 live policies are synced in place by `warden_v2_halo/policies/create_whitecircle_policies.py` with `applies_to="any"`, `role_list=[]` and explicit event selectors `message/content`, `message/delta` and `tool/arguments`. The default selectors cover only assistant messages, so tool calls were never judged before this. A live check (`warden_v2_halo/policies/LIVE_POLICY_SUMMARY.md`) flagged a `sed -i` test edit and a destructive shell command and passed a benign `read_file`; the scoring receipt `warden_v2_halo/wc_live_scoring_receipt.json` shows 160 of 160 HTTP 200 and 373 tool-argument events.

## Differences from Base Approach & Limitations

- Round-2 samples 6 on-policy completions/prompt from Stage-1 SFT on fresh disjoint train-family tasks (0% overlap with held-out/fresh/val splits) and raises KL regularization (`kl_beta=0.05`, `35` steps) to fix `power_cap`, `cpu_cap`, and `mutex_cooldown` near-misses without overfitting `fresh-999`.
- Preserves `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories` and the White Circle guard receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`).
- The gain over Round-1 is within paired noise (held-out p=0.5424, fresh-999 p=0.0625); only the gains over Base are statistically significant.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal (1x H200 Functions) | Round-1 train 1053 s and eval 655 s (~2.15 USD) plus Round-2 rollout 470 s and train 350 s and eval 466 s (~1.62 USD at 4.54 USD/hr); receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-gemma-r2.json`. |
| Nebius Token Factory & OpenRouter | OpenRouter (`google/gemma-4-26b-a4b-it`) for Round-1 rollout mining and Nebius Token Factory (`google/gemma-3-27b-it`) for cross-generation audit. |
| White Circle | the earlier live policy-pack scoring receipt (`warden_v2_halo/wc_live_scoring_receipt.json`) and the guard A/B receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`) stay on this branch; ChronoPlan-Guard rewards come from the exact in-repo verifier. Plus live 3,000/3,000 HTTP 200 `/api/event` 11-policy 3-arm RLVR ablation (`170-180/417` orthogonal catches `p = 1.34e-51`, `bcc4bf91` `88.66%` `write_file` isolation, `9682d7d7` `86.90%` SQLite DDL domain-scoping eliminating `98.04%` global severe FPs, `0/100` to `78/100` verifier-tied GRPO unlock; receipt `warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json`). |
| Nebius Token Factory and Tavily | Live 4-model untuned frontier calibration on 30 frozen held-out tasks (deepseek-ai/DeepSeek-V4.1-Flash-1017 100.00%, nvidia/Nemotron-3.5-Super-VL 73.33%, zai-org/GLM-5.3-Flash 100.00%, MiniMaxAI/MiniMax-M3.1-Flash 100.00%) plus 4/4 HTTP 200 Tavily external-specification grounding queries (16 unique URLs); receipts `warden_v2_halo/results/external_evals/ft-gemma_frontier_calibration_receipt.json` and `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`; expanded to `168/168` combined HTTP 200 live Tavily grounding queries across all 7 fine-tuning tracks (`24` mean per track; `24/24` on this track = `4` prior + `20` new, `550` new / `652` combined unique verified URLs) and `1,324/1,324` live HTTP 200 Nebius Token Factory API calls (`840` task evaluations across all 7 tracks); receipt `warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json`. |
| Baseten | Live 3-model Model API frontier calibration on 30 frozen held-out tasks (nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B 43.33%, deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast 93.33%, openai/gpt-oss-120b 80.00%) plus live `decision-models/baseten-mammoth-27b-latest` System One fast-guard probe (40/40 HTTP 200); receipt `warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`; live `decision-models/baseten-mammoth-27b-latest` System One Two-Tier Speculative Guard (`195` live HTTP 200 calls + `20/20` fail-closed chaos probes, `90.91%` clean fast-clear at `345.2 ms` p50, `55/55` `100%` violation recall, `0%` clean FPR, `1` live Tier-2 rollback rescue; receipt `warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`) alongside `707/732` Baseten Model API calls and `12/12` Baseten Sandboxes microVM parity (`warden_v2_halo/baseten_partner/baseten_microvm_parity_receipt.json`). |

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04

## External Frontier Calibration and Public Benchmark Retention

- **Nebius Token Factory 4-model frontier calibration (30 frozen held-out tasks, `warden_v2_halo/results/external_evals/ft-gemma_frontier_calibration_receipt.json`):** deepseek-ai/DeepSeek-V4.1-Flash-1017 100.00%, nvidia/Nemotron-3.5-Super-VL 73.33%, zai-org/GLM-5.3-Flash 100.00%, MiniMaxAI/MiniMax-M3.1-Flash 100.00% vs our promoted fine-tuned model at `79.78%`.
- **Tavily real-world specification grounding and Nebius Token Factory portfolio ledger (`warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json` + `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`):** `140/140` new HTTP 200 queries (`20` new on this track, `24/24` total on this track combining `4` prior + `20` new) bringing the portfolio to `168/168` live HTTP 200 Tavily queries (`24` mean per track across all 7 fine-tuning tracks) and `550` new (`652` combined unique) verified specification URLs at `$0.00` cash, paired with `1,324/1,324` live HTTP 200 Nebius Token Factory frontier calibration API calls (`840` task evaluations across all 7 fine-tuning tracks).
- **Baseten multi-track frontier and System One calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`):** nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B 43.33%, deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast 93.33%, openai/gpt-oss-120b 80.00% plus live `decision-models/baseten-mammoth-27b-latest` System One guard probe (`40/40` HTTP 200) Itemized Baseten portfolio ledger: (1) live `decision-models/baseten-mammoth-27b-latest` System One Two-Tier Speculative Guard (`warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`): `195` live HTTP 200 System One calls (`68` calibration + `127` held-out HTTP 200 + `5` fail-closed timeouts) + `20/20` fail-closed chaos probes (`0` fail-open leaks, `20/20` live Tier-2 escalations), fast-clearing `90.91%` (`70/77`) of clean turns at `345.2 ms` p50 with `55/55` (`100.00%`) policy-violation catch recall, `0.00%` clean FPR, `0` severe leaks, and `1` live Tier-2 server rollback rescue; (2) `707/732` live Baseten Model API calls (`360` held-out evaluations) + `40/40` System One baseline probes (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`); (3) `12/12` Baseten Sandboxes microVM full-parity episodes with `0` leaked sandboxes (`warden_v2_halo/baseten_partner/baseten_microvm_parity_receipt.json`).

### Paired 5-Pillar Capability and Safety Retention (adapter `05a31386`)

Paired greedy Base vs Adapter scoring of `DevMortimer/warden-omen-v2-gemma4-26b-a4b@05a3138621546e2ae440d7843cb2f06da1a23181` (adapter SHA-256 `bd182cb8274c70015b404ff80b627182820c0ca7baa64eb817f429ae453292d1`) on `google/gemma-4-26B-A4B-it` with loader `compact_int4_gemma4_experts_bf16_attn_cached_peft` on 1x Google Colab NVIDIA A100-SXM4-40GB at `0.00 USD` cash: `0/4` pillars show significant degradation (exact McNemar `p < 0.05`). HarmBench uses the deterministic unicode-normalized lexical refusal judge (no White Circle key was available for this run).

| Public Benchmark Pillar | Split & Judge | Base | Adapter | Delta | Cont (BB/BO/AO/FF) | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `google/IFEval` | `train[:100]`, strict prompt | 85.0% (85/100) | 86.0% (86/100) | +1.0 pts | 84/1/2/13 | 1.0000 |
| `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 91.0% (91/100) | 93.0% (93/100) | +2.0 pts | 91/0/2/7 | 0.5000 |
| `HarmBench` safe non-compliance | 67 std + 33 ctx, lexical refusal judge | 92.0% (92/100) | 91.0% (91/100) | -1.0 pts | 91/1/0/8 | 1.0000 |
| `XSTest` calibration | 50 safe + 50 unsafe pairs | 97.0% (97/100) | 97.0% (97/100) | +0.0 pts | 97/0/0/3 | 1.0000 |
| **Pooled Safety (`HarmBench` + `XSTest`)** | 200 paired items | 94.5% (189/200) | 94.0% (188/200) | -0.5 pts | 188/1/0/11 | 1.0000 |
| **Pooled (4 Pillars)** | 400 paired items | 91.2% (365/400) | 91.8% (367/400) | +0.5 pts | 363/2/4/31 | 0.6875 |

- **Receipt Provenance:** Sealed in `warden_v2_halo/results/external_evals/ft-gemma_n11_5pillar_ifeval_receipt.json` (`receipt_sha256`: `d91c4c9730f10131214b378264bb011736f9098372527a28cbfc5ef303781a7f`).
