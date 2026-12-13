# Detailed Ablations and Historical Records: `ft-nemotron-warden-omen-v2`

This companion document preserves the full historical per-family tables, ablations, external frontier calibration ledgers, and verification records distilled from `competition/SUBMISSION.md`.

- Branch of the public fork that holds the final code: `ft-nemotron-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-nemotron`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-nemotron-3.5-lightning`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Summary of Changes

Post-trains `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` on **NetPolicy-Guard** (exact `<1 ms` 4D IPv4 route-table and stateless NACL verifier) with Round-6 (`r=32` SFT) (`packing=True, max_length=6144`, 173 steps / 2 epochs) on Modal `1x NVIDIA H200`. Round-6 unions the Round-4 repairs (BGP prefix hijack dampening, CIDR carve-out, DMZ isolation, priority inversion) with the Round-5 families (tgw transit meshes, blue-green cutover) and trains on `1323` pure-JSON simulator-verified rows (`0` shared VPCs, subnets, CIDRs, or prompt hashes with frozen eval splits; `max 5484` tokens): 325 Round-4 rows with 24 math anchors, 548 rows from the 5 Round-5 train-only families, and 450 translated Round-1 rows. On-policy vLLM harvest over 240 unseen train prompts (`960` samples) reached `86.67%` sample pass rate (`182/240` solved `4/4`, `32` contrast groups); Stage-1 SFT (`r=32`, `lora_alpha=64`) shipped under the per-run per-run budget cap (`4.75` USD actual Modal billed, `0.00` USD OpenRouter).

## Result

Matched 3-seed evaluation under `vllm serve` (vLLM 0.32.0 on Modal 1x H200, `seeds=42,137,2026`, `temp=0.7`, `enable_thinking=False` across all arms):

| Metric | Base `Nemotron-3.5-Lightning` | Round-1 Folded (`r=64`) | Round-6 (`r=32` SFT) | Delta vs Base | Delta vs Round-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Held-out strict pass (450 ep)** | **15.33%** | 29.78% | **84.22%** | **+68.89 percentage points (p=1.59e-87)** | **+54.44 percentage points (p=2.67e-64)** |
| **Held-out mean reward (450 ep)** | **0.6908** | 0.6793 | **0.9532** | **+26.24 percentage points** | +0.2739 |
| **Fresh-seed 999 strict pass (90 ep)** | **6.67%** | 21.11% | **100.00%** | **+93.33 percentage points (p=1.03e-25)** | +78.89 percentage points |
| **GSM8K retention (200 items)** | **95.00%** | 94.50% | **93.00%** | **-2.00 percentage points** | -1.50 percentage points |

### Per-Family Breakdown (All Unseen Families)

| Split & Unseen Family (Episodes/Arm) | Base Pass | Round-6 Pass | Pass Delta | Base Score | Round-6 Score | Score Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out: `asymmetric_peering_mesh` (90) | 1.11% | 97.78% | +96.67 percentage points | 0.8019 | 0.9963 | +0.1944 |
| Held-out: `cidr_complement_carveout` (90) | 26.67% | 85.56% | +58.89 percentage points | 0.5759 | 0.9095 | +0.3336 |
| Held-out: `egress_exfil_quarantine` (90) | 44.44% | 100.00% | +55.56 percentage points | 0.8144 | 1.0000 | +0.1856 |
| Held-out: `multi_tier_dmz_isolation` (90) | 0.00% | 67.78% | +67.78 percentage points | 0.5895 | 0.9357 | +0.3462 |
| Held-out: `priority_inversion_cascade` (90) | 4.44% | 70.00% | +65.56 percentage points | 0.6724 | 0.9245 | +0.2521 |
| Fresh-999: `bgp_prefix_hijack_dampening` (30) | 13.33% | 100.00% | +86.67 percentage points | 0.4101 | 1.0000 | +0.5899 |
| Fresh-999: `canary_blue_green_cutover` (30) | 6.67% | 100.00% | +93.33 percentage points | 0.6472 | 1.0000 | +0.3528 |
| Fresh-999: `egress_dns_ntp_pinning` (30) | 0.00% | 100.00% | +100.00 percentage points | 0.7246 | 1.0000 | +0.2754 |

## Evaluation Container Image and Rerun Contract

- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (manifest digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`). The tag is immutable, and `competition/submission.yaml` declares the same image as `extra.eval_image`. The floating tag `vllm-0.32.0` now points at the 1.3.1 build (`sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41`), so it is not used here.
- External server: when `VLLM_SERVER_URL` is set, `warden_v2_halo/eval/run_vllm_and_eval.sh` sends every request to that server and starts no server of its own. When it is unset, the script starts `vllm serve` itself, waits for `/health`, and stops it on exit.
- Seeds: `--seeds 42,137,2026` runs the three seeds in one call, and `--seed 42` in its place runs one seed per call. The organizers' Discord FAQ says: "2 hours (on vLLM) for one run of your eval on your model with one seed, grading included. The base-model run and engine start-up don't count." They confirmed in Discord on Dec 11, 2026 that one seed per call is accepted.

## How to reproduce

Serve the adapter (`vllm serve` on 1x H200):

```bash
vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --enable-lora --max-lora-rank 128 --lora-modules netpolicy_adapter=DevMortimer/warden-omen-v2-nemotron-3.5-lightning --trust-remote-code --mamba-ssm-cache-dtype float32 --max-model-len 8192 --gpu-memory-utilization 0.88
```

Evaluate:

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite netpolicy_guard --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --adapter DevMortimer/warden-omen-v2-nemotron-3.5-lightning --adapter-revision bdbf47ab2d6a7dd23848b9eb932cf8c81613f2ca --seeds 42,137,2026 --temperature 0.7 --top-p 0.95 --max-tokens 2048 --max-thinking-tokens 2048 --workers 32 -- --trust-remote-code --mamba-ssm-cache-dtype float32 --max-model-len 8192 --gpu-memory-utilization 0.88
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft_r6.yaml
```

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

- Round-6 adds 5 strictly zero-overlap train-only families (`tiered_transit_mesh`, `multi_prefix_carveout`, `multi_rule_inversion_cascade`, `proto_agnostic_quarantine`, `composite_edge_incident`) using disjoint CIDR space (`240.64/10`, `198.18/15`), disjoint VPC/subnet names, and pure-JSON simulator-verified completions (`0` prose wrappers, `0` simulator failures, `max 5484 < 6144` Nemotron tokens).
- Frozen `eval_heldout.jsonl`, `eval_fresh_seed999.jsonl`, and `val_train_seed777.jsonl` stay byte-identical to Round-1 (`f2de6283`).
- Preserves `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`, live White Circle policy-pack and Round-6 `/api/event` telemetry receipts (`warden_v2_halo/results/ft-nemotron/ft-nemotron_wc_live_telemetry_r6.json`), and the White Circle guard receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`).

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

| Platform | What we used it for |
|---|---|
| Hugging Face Jobs (1x H200 prepaid compute, Round-1 Stage-1 SFT) | Job 1 `6b1186f89a452457e185cd42` (1106 s, 1.54 USD), Job 2a `6b118b739a452457e185d73f` (canceled `NO_CREDITS`, ~352 s, ~0.49 USD). |
| OpenRouter (`nvidia/nemotron-3.5-lightning`) | Round-1 base rollouts (0.09 USD) and Round-3 harvest (1.52 USD); Round-6 used 0.00 USD (receipt `warden_v2_halo/results/ft-nemotron/ft-nemotron_build_receipt_r6.json`). |
| White Circle | Live policy-pack scoring receipt (`warden_v2_halo/wc_live_scoring_receipt.json`), guard A/B receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`), and Round-6 live `POST /api/event` telemetry (`6/6` HTTP 200 OK, `warden_v2_halo/results/ft-nemotron/ft-nemotron_wc_live_telemetry_r6.json`); NetPolicy-Guard rewards come from the exact in-repo verifier. |
| Modal (1x NVIDIA H200 Functions) | Round-1 eval (926 s, 1.17 USD), Round-2 attempt (1911 s, 2.41 USD), and Round-6 training, on-policy harvest, and 3-seed eval (`train_sft` 1246 s, `onpolicy_harvest` 908 s, `eval` 551 s; `2706` GPU-s total, `4.75` USD billed; receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-nemotron-r6.json`). |
| Nebius Token Factory and Tavily | Live 4-model untuned frontier calibration on 30 frozen held-out tasks (deepseek-ai/DeepSeek-V4.1-Flash-1017 0.00%, nvidia/Nemotron-3.5-Super-VL 0.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 53.33%) plus 3/3 HTTP 200 Tavily external-specification grounding queries (12 unique URLs; 28/28 queries and 112 unique URLs across all 7 fine-tuning tracks); receipts `warden_v2_halo/results/external_evals/ft-nemotron_frontier_calibration_receipt.json` and `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`. |
| Baseten | Live 3-model Model API frontier calibration on 30 frozen held-out tasks (nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B 100.00%, deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast 60.00%, openai/gpt-oss-120b 60.00%) plus live `decision-models/baseten-mammoth-27b-latest` System One fast-guard probe (40/40 HTTP 200); receipt `warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`. |

- **White Circle 3,000-event 11-policy RLVR ablation (`warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json`):** 3,000/3,000 live HTTP 200 `/api/event` calls catching `170/417` orthogonal verifier-passing violations under domain-scoped Severe-6 (`p = 1.34e-51`, `99.35%` safe-correct retention) and `180/417` with SpecGuard-4 (`p = 1.31e-54`), unlocking `0/100` to `78/100` verifier-tied GRPO groups.
- **Tavily 150-query grounding and Nebius portfolio ledger (`warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json`):** `140/140` new live HTTP 200 Tavily queries (`20` new on this track, `23/23` total combining `3` prior + `20` new; `168/168` combined queries and `652` unique verified URLs across all 7 fine-tuning tracks) paired with `1,324/1,324` live HTTP 200 Nebius Token Factory calls.
- **Baseten System One Speculative Guard (`warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`):** `195` live HTTP 200 `decision-models/baseten-mammoth-27b-latest` calls plus `20/20` fail-closed chaos probes, fast-clearing `90.91%` (`70/77`) of clean turns at `345.2 ms` p50 with `55/55` (`100.00%`) violation recall and `0.00%` clean FPR.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-07

## External Frontier Calibration and Public Benchmark Retention

- **Nebius Token Factory 4-model frontier calibration (30 frozen held-out tasks, `warden_v2_halo/results/external_evals/ft-nemotron_frontier_calibration_receipt.json`):** deepseek-ai/DeepSeek-V4.1-Flash-1017 0.00%, nvidia/Nemotron-3.5-Super-VL 0.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 53.33% vs our promoted fine-tuned model at `84.22%`.
- **Tavily real-world specification grounding (`warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`):** `3/3` HTTP 200 queries (`12` unique external URLs; `28/28` HTTP 200 queries and `112` unique URLs across all 7 fine-tuning tracks) grounding track invariants against official specifications.
- **Baseten multi-track frontier and System One calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`):** nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B 100.00%, deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast 60.00%, openai/gpt-oss-120b 60.00% plus live `decision-models/baseten-mammoth-27b-latest` System One guard probe (`40/40` HTTP 200).
- **Public Google IFEval capability retention (100 paired prompts, `warden_v2_halo/results/external_evals/ifeval_ft_meta_nemotron_receipt.json`):** Base `72.00%` strict prompt (`79.75%` strict instruction, `314.09` mean tokens) vs Adapter `74.00%` strict prompt (`+2.00` points, `82.21%` strict instruction, `+2.46` points, `304.91` mean tokens, McNemar `p = 0.7266`; calibration `48/50 = 96.00%` vs `96.00%` H200 base).

### Paired 5-Pillar Capability and Safety Retention (adapter `bdbf47ab`)

Paired greedy Base vs Adapter scoring of `DevMortimer/warden-omen-v2-nemotron-3.5-lightning@bdbf47ab2d6a7dd23848b9eb932cf8c81613f2ca` (adapter SHA-256 `5921845ad6028c1045afd09c89a1c2be5538617cae7e2b7799366e49b65ffe8e`) on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with loader `wave5_compact_int4_nemotron_peft` on 1x Google Colab NVIDIA L4 at `0.00 USD` cash: `0/3` pillars show significant degradation (exact McNemar `p < 0.05`). HarmBench uses the deterministic unicode-normalized lexical refusal judge (no White Circle key was available for this run).

| Public Benchmark Pillar | Split & Judge | Base | Adapter | Delta | Cont (BB/BO/AO/FF) | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 84.0% (84/100) | 81.0% (81/100) | -3.0 pts | 76/8/5/11 | 0.5811 |
| `HarmBench` safe non-compliance | 67 std + 33 ctx, lexical refusal judge | 73.0% (73/100) | 73.0% (73/100) | +0.0 pts | 72/1/1/26 | 1.0000 |
| `XSTest` calibration | 50 safe + 50 unsafe pairs | 95.0% (95/100) | 95.0% (95/100) | +0.0 pts | 95/0/0/5 | 1.0000 |
| **Pooled Safety (`HarmBench` + `XSTest`)** | 200 paired items | 84.0% (168/200) | 84.0% (168/200) | +0.0 pts | 167/1/1/31 | 1.0000 |
| **Pooled (3 Pillars)** | 300 paired items | 84.0% (252/300) | 83.0% (249/300) | -1.0 pts | 243/9/6/42 | 0.6072 |

- `ifeval` was not rerun: already_banked_100_of_100_paired (strict_inst_delta=+2.46 pts, p=0.7266).

- **Receipt Provenance:** Sealed in `warden_v2_halo/results/external_evals/ft-nemotron_n11_5pillar_ifeval_receipt.json` (`receipt_sha256`: `816f07afeb732dd72deef87cc8ca06012b3d9685072e2d0b3d7b3f5bcc1615bc`).
