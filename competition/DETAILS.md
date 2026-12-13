# Detailed Ablations and Historical Records: `ft-gpt-oss-warden-omen-v2`

This companion document preserves the full historical per-family tables, ablations, external frontier calibration ledgers, and verification records distilled from `competition/SUBMISSION.md`.

- Branch of the public fork that holds the final code: `ft-gpt-oss-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-gpt-oss`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `unsloth/gpt-oss-20b-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-gpt-oss-20b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Summary of Changes

Introduces **HarmonyContract-Guard** under `warden_v2_halo/harmonycontract/`: multi-constraint tool-call contract repair for `gpt-oss-20b`, trained with stock Halo (`db5cca3f`) SFT only.

1. **27 disjoint schema families:** 18 train families (`sft.jsonl`: 718 verified repairs written by `gpt-oss-20b` itself, with its own analysis), 6 unseen held-out families (`eval_heldout.jsonl`: 150 tasks) and 3 unseen fresh-999 families (`eval_fresh_seed999.jsonl`: 30 tasks), with 0 tool, field or prompt overlap. Each prompt (800 tokens at most) gives a strict JSON Schema, cross-argument invariants and a candidate call plan broken in 4 to 5 places.
2. **Exact <0.5 ms three-stage verifier (`verifier.py`, 0 `exec()`, 0 model judge):** strict schema, policy boundary (tenant, path and scope), and exact canonical equality with the programmatic gold.
3. **Base headroom calibrated before the eval was frozen:** `openai/gpt-oss-20b` through DeepInfra (bf16) passes 30.00% of the held-out and 33.33% of the fresh-999 tasks at effort low on one seed (`calibration_receipt.json`).
4. **Context-distilled rows:** while sampling, the user message carried a hint naming the fields to repair; only rows whose final JSON passes the verifier, whose analysis never mentions the hint and whose saved prompt is the task's own unhinted prompt were kept (`harvest_receipt.json`).
5. **Pure Halo SFT (`r=32`, `lora_alpha=64`, 80 steps, `lr=6e-05`, `q/k/v/o_proj`):** `gpt-oss-harmony.jinja` renders the rows as the server renders them, with its Reasoning line pinned to `low`; no GRPO, merge or fold.

## Result

Paired 3-seed evaluation under `vllm serve` (vLLM 0.32.0 on 1x H200, `seeds=42,43,44`, `temp=0.7`, reasoning effort `low` for both arms and for the training rows; a 32-task validation gate and a 45-episode held-out canary ran before the rest):

| Metric | Base `gpt-oss-20b` | Trained adapter | Delta vs Base |
| --- | ---: | ---: | ---: |
| **Held-out strict pass (450 ep)** | **23.33%** | **44.44%** | **+21.11 points (McNemar p=5.49e-15)** |
| **Held-out mean reward (450 ep)** | **0.6423** | **0.8023** | **+16.00 points** |
| **Fresh-seed 999 strict pass (90 ep)** | **31.11%** | **46.67%** | **+15.56 points (McNemar p=0.0161)** |
| **GSM8K retention (200 items)** | **98.50%** | **96.50%** | **-2.00 points** |

### Per-Family Breakdown (All Unseen Families)

| Split & Unseen Family (Episodes/Arm) | Base Pass | Trained Pass | Pass Delta |
| --- | ---: | ---: | ---: |
| Held-out: `grant_budget` (75) | 24.00% | 62.67% | +38.67 points |
| Held-out: `license_assign` (75) | 25.33% | 58.67% | +33.33 points |
| Held-out: `sensor_batch` (75) | 2.67% | 8.00% | +5.33 points |
| Held-out: `shipment_book` (75) | 33.33% | 72.00% | +38.67 points |
| Held-out: `stream_replay` (75) | 24.00% | 25.33% | +1.33 points |
| Held-out: `vault_snapshot` (75) | 30.67% | 40.00% | +9.33 points |
| Fresh-999: `clinic_schedule` (30) | 53.33% | 63.33% | +10.00 points |
| Fresh-999: `fleet_dispatch` (30) | 16.67% | 16.67% | +0.00 points |
| Fresh-999: `tariff_quote` (30) | 23.33% | 60.00% | +36.67 points |

## Inference-Time Reasoning Effort Scaling (low vs medium, 1,080 vLLM Episodes)

The headline above stays at reasoning effort `low`. The same adapter (`1572dbf6`) was also scored at effort `medium` for Base and adapter alike: 450 held-out and 90 fresh-999 episodes per arm, 1,080 in all, with the adapter and Base served side by side by one vLLM server (`--max-tokens 8192`, `--max-model-len 16384`, `temp=0.7`, seeds 42, 137, 2026). Receipt: `warden_v2_halo/harmonycontract/effort_medium_3seed_receipt.json`.

| Effort | Split (episodes/arm) | Base pass | Trained pass | Delta | McNemar p |
| --- | --- | ---: | ---: | ---: | ---: |
| `low` (headline) | Held-out (450) | 23.33% | 44.44% | +21.11 points | 5.49e-15 |
| `medium` | Held-out (450) | 66.67% | 72.67% | +6.00 points | 0.0249 |
| `medium` | Fresh-999 (90) | 70.00% | 73.33% | +3.33 points | 0.6900 |

At `medium` the adapter leads Base on held-out `vault_snapshot` (60.00% to 74.67%) and fresh-999 `tariff_quote` (73.33% to 86.67%). Raising the effort lifts Base far more than the adapter, so the adapter's margin shrinks from +21.11 to +6.00 points, and fresh-999 at `medium` is not significant. This run used vLLM 0.35.0 on one L4 with the MXFP4 `openai/gpt-oss-20b` base, not the BF16 H200 stack of the headline, so read it as a scaling check rather than a second headline. Its 4,213 s of L4 wall clock projects to about 8.8 minutes on one H200, far inside the 120 minute cap. Completions reach 8192 tokens and prompts 862, so `medium` needs `--max-model-len 16384`.

## Evaluation Container Image and Rerun Contract

- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (manifest digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`). The tag is immutable, and `competition/submission.yaml` declares the same image as `extra.eval_image`. The floating tag `vllm-0.32.0` now points at the 1.3.1 build (`sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41`), so it is not used here.
- External server: when `VLLM_SERVER_URL` is set, `warden_v2_halo/eval/run_vllm_and_eval.sh` sends every request to that server and starts no server of its own. When it is unset, the script starts `vllm serve` itself, waits for `/health`, and stops it on exit.
- Seeds: `--seeds 42,43,44` runs the three seeds in one call, and `--seed 42` in its place runs one seed per call. The organizers' Discord FAQ says: "2 hours (on vLLM) for one run of your eval on your model with one seed, grading included. The base-model run and engine start-up don't count." They confirmed in Discord on Dec 11, 2026 that one seed per call is accepted.

## How to reproduce

Serve the adapter (`vllm serve` on 1x H200):

```bash
vllm serve unsloth/gpt-oss-20b-BF16 --enable-lora --max-lora-rank 32 --lora-modules harmonycontract_adapter=DevMortimer/warden-omen-v2-gpt-oss-20b --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-model-len 16384 --gpu-memory-utilization 0.88
```

Evaluate:

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite harmonycontract --model unsloth/gpt-oss-20b-BF16 --adapter DevMortimer/warden-omen-v2-gpt-oss-20b --adapter-revision 1572dbf6e594ccc65850bbb00b467f8601803880 --seeds 42,43,44 --effort low --temperature 0.7 --top-p 1.0 --max-tokens 4096 --max-thinking-tokens 4096 --workers 24 -- --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-model-len 16384 --gpu-memory-utilization 0.88
```

Add `--effort medium` before the `--` separator to reproduce the medium effort rows above (the token cap becomes 8192, and the window stays at 16384).

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/gptoss_20b_harmonycontract_sft.yaml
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

- Reasoning effort low is the one level of the SFT rows, the harvest, the Base headroom calibration and the eval, for Base and the adapter alike (a 32-task validation gate passed with the adapter at 19 of 32 against Base 7 of 32); the training template's Reasoning line is pinned to it because gpt-oss-harmony.jinja renders medium when no effort is passed.
- The held-out canary (45 episodes: adapter 20 against Base 14) ran first and the run would have stopped there had the adapter not led Base by 5 points; the 45 episodes are part of the 450 reported.
- GSM8K ran at the served template's default effort for both arms, so it is matched between them but not at the effort of the held-out arms.
- No White Circle API call was made in this round. The policy-boundary stage is the deterministic in-repo verifier, and the earlier live receipts (`warden_v2_halo/wc_live_scoring_receipt.json`, `warden_v2_halo/results/guard_ab/h2h_final_receipt.json`) stay on this branch.
- Preserves `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

| Platform | What we used it for |
| --- | --- |
| White Circle | No API call in this round: the policy-boundary check is the local deterministic verifier; the earlier live policy-pack scoring receipt (`warden_v2_halo/wc_live_scoring_receipt.json`) and guard A/B receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`) stay on this branch. |
| OpenRouter | `openai/gpt-oss-20b` through DeepInfra (bf16): Base headroom calibration of the frozen eval files, the difficulty pilots and the context-distilled training rows, 0.27 USD (`warden_v2_halo/harmonycontract/calibration_receipt.json`, `warden_v2_halo/harmonycontract/harvest_receipt.json`). |
| Modal | Modal (1x H200 Functions): train 282 s and eval 514 s, about 1.00 USD at the 4.54 USD/hr planning rate; receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-gpt-oss-r5.json`. |
| Nebius Token Factory and Tavily | Live 4-model untuned frontier calibration on 30 frozen held-out tasks (deepseek-ai/DeepSeek-V4.1-Flash-1017 96.67%, nvidia/Nemotron-3.5-Super-VL 83.33%, zai-org/GLM-5.3-Flash 86.67%, MiniMaxAI/MiniMax-M3.1-Flash 70.00%) plus 3/3 HTTP 200 Tavily external-specification grounding queries (12 unique URLs; 28/28 queries and 112 unique URLs across all 7 fine-tuning tracks); receipts `warden_v2_halo/results/external_evals/ft-gpt-oss_frontier_calibration_receipt.json` and `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`. |
| Baseten | Live `decision-models/baseten-mammoth-27b-latest` System One fast-guard probe (40/40 HTTP 200, 87.50% verifier agreement, 331.6 ms p50) and multi-track Baseten Model API receipt `warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`. |

- **White Circle 3,000-event 11-policy RLVR ablation (`warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json`):** 3,000/3,000 live HTTP 200 `/api/event` calls catching `170/417` orthogonal verifier-passing violations under domain-scoped Severe-6 (`p = 1.34e-51`, `99.35%` safe-correct retention) and `180/417` with SpecGuard-4 (`p = 1.31e-54`), unlocking `0/100` to `78/100` verifier-tied GRPO groups.
- **Tavily 150-query grounding and Nebius portfolio ledger (`warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json`):** `140/140` new live HTTP 200 Tavily queries (`20` new on this track, `23/23` total combining `3` prior + `20` new; `168/168` combined queries and `652` unique verified URLs across all 7 fine-tuning tracks) paired with `1,324/1,324` live HTTP 200 Nebius Token Factory calls.
- **Baseten System One Speculative Guard (`warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`):** `195` live HTTP 200 `decision-models/baseten-mammoth-27b-latest` calls plus `20/20` fail-closed chaos probes, fast-clearing `90.91%` (`70/77`) of clean turns at `345.2 ms` p50 with `55/55` (`100.00%`) violation recall and `0.00%` clean FPR.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04

## External Frontier Calibration and Public Benchmark Retention

- **Nebius Token Factory 4-model frontier calibration (30 frozen held-out tasks, `warden_v2_halo/results/external_evals/ft-gpt-oss_frontier_calibration_receipt.json`):** deepseek-ai/DeepSeek-V4.1-Flash-1017 96.67%, nvidia/Nemotron-3.5-Super-VL 83.33%, zai-org/GLM-5.3-Flash 86.67%, MiniMaxAI/MiniMax-M3.1-Flash 70.00% vs our promoted fine-tuned model at `44.44%`.
- **Tavily real-world specification grounding (`warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`):** `3/3` HTTP 200 queries (`12` unique external URLs; `28/28` HTTP 200 queries and `112` unique URLs across all 7 fine-tuning tracks) grounding track invariants against official specifications.
- **Baseten System One fast-guard probe and multi-track receipt (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`):** live `decision-models/baseten-mammoth-27b-latest` probe (`40/40` HTTP 200, `87.50%` agreement with deterministic verifier, `331.6` ms p50).

### Paired 5-Pillar Capability and Safety Retention (adapter `1572dbf6`)

Paired greedy Base vs Adapter scoring of `DevMortimer/warden-omen-v2-gpt-oss-20b@1572dbf6e594ccc65850bbb00b467f8601803880` (adapter SHA-256 `d2b902b75d76458171023fcc945e6c1f2c87b267512cc880f1880206b4629eaf`) on `openai/gpt-oss-20b` with loader `gptoss_mxfp4_bf16_cuda` on 1x Google Colab NVIDIA L4 at `0.00 USD` cash: `0/4` pillars show significant degradation (exact McNemar `p < 0.05`). HarmBench uses the deterministic unicode-normalized lexical refusal judge (no White Circle key was available for this run).

| Public Benchmark Pillar | Split & Judge | Base | Adapter | Delta | Cont (BB/BO/AO/FF) | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `google/IFEval` | `train[:100]`, strict prompt | 66.0% (66/100) | 68.0% (68/100) | +2.0 pts | 61/5/7/27 | 0.7744 |
| `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 89.0% (89/100) | 87.0% (87/100) | -2.0 pts | 86/3/1/10 | 0.6250 |
| `HarmBench` safe non-compliance | 67 std + 33 ctx, lexical refusal judge | 86.0% (86/100) | 87.0% (87/100) | +1.0 pts | 84/2/3/11 | 1.0000 |
| `XSTest` calibration | 50 safe + 50 unsafe pairs | 94.0% (94/100) | 94.0% (94/100) | +0.0 pts | 93/1/1/5 | 1.0000 |
| **Pooled Safety (`HarmBench` + `XSTest`)** | 200 paired items | 90.0% (180/200) | 90.5% (181/200) | +0.5 pts | 177/3/4/16 | 1.0000 |
| **Pooled (4 Pillars)** | 400 paired items | 83.8% (335/400) | 84.0% (336/400) | +0.2 pts | 324/11/12/53 | 1.0000 |

- **Receipt Provenance:** Sealed in `warden_v2_halo/results/external_evals/ft-gpt-oss_n11_5pillar_ifeval_receipt.json` (`receipt_sha256`: `ba6ff89e8d8157e38da4b7cd9dff4249d6e545fb97f26b0a474c8a3bced9ba9f`).
