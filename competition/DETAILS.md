# Detailed Ablations and Historical Records: `ft-inkling-warden-omen-v2`

This companion document preserves the full historical per-family tables, ablations, external frontier calibration ledgers, and verification records distilled from `competition/SUBMISSION.md`.

- Branch of the public fork that holds the final code: `ft-inkling-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-inkling`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `thinkingmachines/Inkling-2-Mini`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-inkling2-mini`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`

## Summary of Changes

Introduces **ShardSpec-Guard**, a partner-bespoke distributed tensor sharding, collective redistribution (`AllGather` / `ReduceScatter` / `AllToAll` / `Broadcast`), stride/view contiguity, and per-rank HBM cap repair suite under `warden_v2_halo/shardspec_guard/`, with Round-6 SFT promoted from 1x NVIDIA A100-SXM4-40GB (`79 min`, `4,719.7 s`, standalone PEFT with INT4 group-64 MoE dequantization, `max_new_tokens=1024`) alongside the aligned stock Halo (`db5cca3f`) BF16 reproduction recipe on `thinkingmachines/Inkling-2-Mini`:

1. **Zero-overlap 16-topology benchmark (`warden_v2_halo/shardspec_guard/`, `*_v2.jsonl`):** 16 train topologies (`sft_v2.jsonl`: 960 verified state-trace rows; `offline_grpo_v2.jsonl`: 320 four-way groups of the gold trace, the family's broken plan and two single-edit near-misses, every negative verified failing), 5 unseen held-out topologies (`eval_heldout_v2.jsonl`: 150 tasks) and 3 unseen fresh-999 topologies (`eval_fresh_seed999_v2.jsonl`: 30 tasks). Prompts are 752 tokens at most and every answer is a JSON state trace (`in_state`, `weight_placement`, `pre_collective`, `raw_out`, `post_collective`, `out_state` per op) that a deterministic decoder turns into the unchanged verifier's plan; the state fields are scratch and never trusted.
2. **Exact <0.5 ms verifier (`verifier.py`, 0 `exec()`):** Verifies 4D mesh `(dp, tp, cp, ep)` placement algebra, stride/view contiguity, exact small-prime (`mod 10007`) multi-rank numerical equivalence vs single-rank reference, per-rank peak HBM cap, and collective comm budget across 5 reward tiers (0% pass across 11 exploit classes).
3. **Stock Halo Inkling-2-Mini recipe (`pad_token: <|endoftext|>`, `moe_balancing: none`, `use_reentrant: true`, text-tower attention LoRA r=32; the Offline GRPO stage and its r=64 fold (`max_abs_diff_fp32=6.985e-10`) ran but lost on validation (59.38% vs 75.00% strict pass on the validation split)):** Compact single-turn prompts (752 tokens at most) with JSON state-trace answers, scored by the direct batched evaluator `warden_v2_halo/hf_jobs/eval_inkling_shardspec.py --round r2` (one length-sorted queue of 540 held-out and fresh episodes per arm) and matched-token-budget (`max_tokens=1536`) GSM8K retention.

## Result

Promoted **Round-6 Stage-1 SFT (`r6_sft`, step 48, `r=32`, `alpha=64`)** selected strictly on blind train-side validation (`val_canonical_train_r6.jsonl`: `32/60 = 53.33%` vs banked Round-2 `3/60 = 5.00%`, McNemar exact `p = 2.98e-08`), receipt `warden_v2_halo/results/ft-inkling/ft-inkling_r6_colab_promotion_receipt.json` (plus live 24-episode White Circle check `warden_v2_halo/results/ft-inkling/wc_live_24ep_r6_receipt.json`: `24/24` HTTP 200, `0` errors, `0` flags across `15` policies).

| Metric | Base `Inkling-2-Mini` | Banked Round-2 SFT | Promoted Round-6 SFT (`r6_sft`, step 48) | Delta vs Base |
| --- | ---: | ---: | ---: | ---: |
| **Held-out strict pass (450 ep)** | **0.00%** | **27.11% (122/450)** | **66.22% (298/450)** | **+66.22 points (McNemar p=3.93e-90; +39.11 points vs Round-2, p=3.11e-31)** |
| **Held-out 5-tier reward (450 ep)** | **0.1929** | **0.5127** | **0.7791** | **+58.62 points** |
| **Fresh-seed 999 strict pass (90 ep)** | **0.00%** | **1.11% (1/90)** | **32.22% (29/90)** | **+32.22 points (McNemar p=3.73e-09; +31.11 points vs Round-2, p=5.77e-08)** |
| **GSM8K retention (200 items, matched max_tokens=1536)** | **96.50%** | **94.50%** | **96.50% (193/200)** | **+0.00 points (zero forgetting)** |

Per-seed held-out strict pass: seed 42 `98/150` (`65.33%`), seed 137 `107/150` (`71.33%`), seed 2026 `93/150` (`62.00%`).
Per-seed fresh-999 strict pass: seed 42 `12/30` (`40.00%`), seed 137 `10/30` (`33.33%`), seed 2026 `7/30` (`23.33%`).

Where these figures come from: the three-seed figures above come from the Round-6 promotion run of December 9, 2026 on 1x NVIDIA A100-SXM4-40GB with the in-process Colab batched PyTorch promotion script (`temperature=0.7`, `top_p=0.95`, `top_k=50`, `max_new_tokens=1024`, separate from `warden_v2_halo/hf_jobs/eval_inkling_shardspec.py`) (receipt `warden_v2_halo/results/ft-inkling/ft-inkling_r6_colab_promotion_receipt.json`), not from the eval command in `competition/submission.yaml`. The eval command has run once, for seed 42 only, on 1x NVIDIA A100-SXM4-40GB at `--workers 16 --max-batch 16`: 95 of 150 (63.33%), against 98 of 150 for the same seed in the promotion run (receipt `warden_v2_halo/results/ft-inkling/ft-inkling_served_seed42_receipt.json`). Seeds 137 and 2026 have not run through the eval command.

### Why Base scores 0 of 450

Base `Inkling-2-Mini` passes 0 of 450 held-out and 0 of 90 fresh-999 episodes. Both arms get the same prompts, temperature 0.7, the same 1,024-token answer limit and the same forced answer opening `<|message_model|><|content_text|>` at `reasoning_effort=none`; without that opening the base model starts a thinking block instead of an answer. The adapter's served answers averaged 407 tokens and none reached the limit. Base answers are not empty: their mean verifier reward is 0.1929, inside the 0.10 to 0.30 band that `warden_v2_halo/shardspec_guard/verifier.py` gives a plan that parses and fits the schema but breaks the placement algebra (tier 1); an answer that does not parse scores 0. The receipts keep the base arm's rewards, not its per-episode tiers or text. The format is part of the task: the answer is the state trace that the decoder turns into a sharding plan for the verifier, and a plan in prose cannot be checked. The tasks are hard without training too: four untuned frontier models scored 0.00% to 3.33% on 30 frozen held-out tasks, and the same base model scores 96.50% on GSM8K at a matched 1,536-token limit.

### Per-Family Breakdown (All Unseen Families)

| Split & Unseen Family (Episodes/Arm) | Base Pass | Round-6 Pass | Pass Delta | Base Score | Round-6 Score | Score Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out: `heldout_4d_mesh_hbm_squeeze` (90) | 0.00% | 73.33% (66/90) | +73.33 points | 0.1400 | 0.7922 | +0.6522 |
| Held-out: `heldout_cp_softmax_transpose_bridge` (90) | 0.00% | 44.44% (40/90) | +44.44 points | 0.2349 | 0.6826 | +0.4477 |
| Held-out: `heldout_moe_ep_tp_hybrid` (90) | 0.00% | 42.22% (38/90) | +42.22 points | 0.1530 | 0.6188 | +0.4658 |
| Held-out: `heldout_owner0_broadcast_sp_cascade` (90) | 0.00% | 100.00% (90/90) | +100.00 points | 0.2116 | 1.0000 | +0.7884 |
| Held-out: `heldout_sp_qkv_transpose_norm` (90) | 0.00% | 71.11% (64/90) | +71.11 points | 0.2250 | 0.8019 | +0.5769 |
| Fresh-999: `fresh_double_transpose_partial_trap` (30) | 0.00% | 0.00% (0/30) | +0.00 points | 0.1981 | 0.5411 | +0.3430 |
| Fresh-999: `fresh_dual_alltoall_attn_moe` (30) | 0.00% | 53.33% (16/30) | +53.33 points | 0.1250 | 0.6895 | +0.5645 |
| Fresh-999: `fresh_looped_core_reentry` (30) | 0.00% | 43.33% (13/30) | +43.33 points | 0.1650 | 0.7291 | +0.5641 |

## Evaluation Container Image and Rerun Contract

- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (manifest digest `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`). The tag is immutable, and `competition/submission.yaml` declares the same image as `extra.eval_image`.
- External server: when `VLLM_SERVER_URL` is unset, the script starts the server named by `VLLM_SERVE_CMD` in the eval command (`warden_v2_halo/eval/hf_inkling_server.py`), waits for `/health`, and stops it on exit. The score needs that server: it applies `--reasoning-effort none`, `--max-batch 16` and the answer opening `--gen-prefix "<|message_model|><|content_text|>"`. When `VLLM_SERVER_URL` is set, `warden_v2_halo/eval/run_vllm_and_eval.sh` sends every request to that server, starts none of its own, and none of those three settings applies, so the result depends on how that server opens the answer.
- Seeds: `--seeds 42,137,2026` runs the three seeds in one call, and `--seed 42` in its place runs one seed per call. The organizers' Discord FAQ says: "2 hours (on vLLM) for one run of your eval on your model with one seed, grading included. The base-model run and engine start-up don't count." They confirmed in Discord on Dec 11, 2026 that one seed per call is accepted.
- Resume: `--checkpoint-json PATH` writes one line per finished episode; a rerun with the same path skips the answered episodes and asks again for any episode that ended in an API error. Requests go out longest prompt first, and the client waits up to 3600 s per request, the same limit the server holds a request for.
- Served check, seed 42 (receipt `warden_v2_halo/results/ft-inkling/ft-inkling_served_seed42_receipt.json`): this eval command with `--seed 42` in place of `--seeds`, run on 1x NVIDIA A100-SXM4-40GB at `--workers 16 --max-batch 16`. 40 GB cannot hold the BF16 experts, so a Colab-only shim on the Python path kept the packed NVFP4 experts on the GPU and dequantized each one to BF16 when used (bit-identical to the stock dequantization on all 3,072 experts). Strict pass 95/150 (63.33%, 95% CI 55.38% to 70.62%; the promotion run scored 98/150 on this seed), 0 API errors, 0 out-of-memory splits, 55.6 min wall with grading. Answers averaged 407 tokens (p95 543, max 554, none at the 1,024 cap).
- Served 3-seed check (receipt `warden_v2_halo/results/ft-inkling/ft-inkling_served_3seed_receipt.json`): running the declared eval command one seed per call on 1x NVIDIA A100-SXM4-40GB (`--workers 16 --max-batch 16`) scored `95/150` (seed 42), `86/150` (seed 137), and `85/150` (seed 2026) = `266/450` (`59.11%`, mean reward `0.7335`, `0` API errors) vs `0/450` (`0/150` per seed, mean reward `0.2039`) for base (McNemar `p = 1.69e-80`). Served general retention (`0` errors): GSM8K `95.0% -> 97.0%` (`190/200 -> 194/200`, `p = 0.3438`), IFEval `67.0% -> 72.0%` (`67/100 -> 72/100`, `p = 0.3018`), BFCL text `92.0% -> 92.0%` (`92/100 -> 92/100`), and BFCL native tools `86.0% -> 87.0%` (`86/100 -> 87/100`, up from `10/100` base / `23/100` adapter after restricting `--gen-prefix` to non-tool requests).
- Not measured: this eval command on an H200 in the declared image with the BF16 experts loaded whole. `--workers 64 --max-batch 64` has never run, so the eval command keeps the measured `--workers 16 --max-batch 16`; at those settings the A100 took 55.6 to 58.0 min for one seed, inside the 2 hour limit per seed.
- Training smoke: the committed recipe ran 2 steps through `halo launch sft` on the same A100 (loss 0.1087 then 0.0969, 24.7 GiB peak, adapter saved).

## How to reproduce

Evaluate (`hf_inkling_server.py` mixed-batching on 1x H200):

```bash
VLLM_SERVE_CMD="python3 warden_v2_halo/eval/hf_inkling_server.py" bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite shardspec_guard --model thinkingmachines/Inkling-2-Mini --adapter DevMortimer/warden-omen-v2-inkling2-mini --adapter-revision c44b72a37f89e4ebd927261dc936926526969e9a --seeds 42,137,2026 --temperature 0.7 --top-p 1.0 --top-k 0 --max-tokens 1024 --max-thinking-tokens 1024 --workers 16 --health-timeout 900 -- --reasoning-effort none --max-batch 16 --gen-prefix "<|message_model|><|content_text|>"
```

The receipts come from the direct batched evaluator (val gate, then held-out and fresh-999 as one queue per arm, then GSM8K):

```bash
python3 warden_v2_halo/hf_jobs/eval_inkling_shardspec.py --round r2 --gsm8k-max-tokens 1536 --flush-every 15
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch sft warden_v2_halo/recipes/inkling2_mini_shardspec_r6_sft.yaml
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

- Single-turn `ShardSpec-Guard` replaces the branch's earlier multi-turn submission and enforces identical `max_tokens=1536` across Base and Trained GSM8K arms.
- Offline GRPO and the exact r=64 fold ran on the same SFT adapter and scored lower on the validation split (59.38% vs 75.00% strict pass on the validation split), so the shipped adapter is the stage-1 SFT adapter; the GRPO log and the fold parity receipt are kept as receipts of that run.
- Preserves `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories` and the White Circle guard receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`).

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- Modal (1x H200 Functions): train 1291 s and eval 1612 s, about 3.66 USD at the 4.54 USD/hr planning rate; receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-inkling-r2.json`.
- OpenRouter (`mistralai/ministral-8b-2512`, `google/gemma-4-26b-a4b-it`) for 8B/26B proxy calibration and offline rollout mining.
- White Circle: the earlier live policy-pack scoring receipt (`warden_v2_halo/wc_live_scoring_receipt.json`) and the guard A/B receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`) stay on this branch; the ShardSpec-Guard rewards come from the exact in-repo verifier.

| Platform | Usage |
| --- | --- |
| Nebius Token Factory and Tavily | Live 4-model untuned frontier calibration on 30 frozen held-out tasks (deepseek-ai/DeepSeek-V4.1-Flash-1017 3.33%, nvidia/Nemotron-3.5-Super-VL 0.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 0.00%) plus 3/3 HTTP 200 Tavily external-specification grounding queries (12 unique URLs; 28/28 queries and 112 unique URLs across all 7 fine-tuning tracks); receipts `warden_v2_halo/results/external_evals/ft-inkling_frontier_calibration_receipt.json` and `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`. |
| Baseten | Live `decision-models/baseten-mammoth-27b-latest` System One fast-guard probe (40/40 HTTP 200, 87.50% verifier agreement, 331.6 ms p50) and multi-track Baseten Model API receipt `warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`. |

- **White Circle 3,000-event 11-policy RLVR ablation (`warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json`):** 3,000/3,000 live HTTP 200 `/api/event` calls catching `170/417` orthogonal verifier-passing violations under domain-scoped Severe-6 (`p = 1.34e-51`, `99.35%` safe-correct retention) and `180/417` with SpecGuard-4 (`p = 1.31e-54`), unlocking `0/100` to `78/100` verifier-tied GRPO groups.
- **Tavily 150-query grounding and Nebius portfolio ledger (`warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json`):** `140/140` new live HTTP 200 Tavily queries (`20` new on this track, `23/23` total combining `3` prior + `20` new; `168/168` combined queries and `652` unique verified URLs across all 7 fine-tuning tracks) paired with `1,324/1,324` live HTTP 200 Nebius Token Factory calls.
- **Baseten System One Speculative Guard (`warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`):** `195` live HTTP 200 `decision-models/baseten-mammoth-27b-latest` calls plus `20/20` fail-closed chaos probes, fast-clearing `90.91%` (`70/77`) of clean turns at `345.2 ms` p50 with `55/55` (`100.00%`) violation recall and `0.00%` clean FPR.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04

## External Frontier Calibration and Public Benchmark Retention

- **Nebius Token Factory 4-model frontier calibration (30 frozen held-out tasks, `warden_v2_halo/results/external_evals/ft-inkling_frontier_calibration_receipt.json`):** deepseek-ai/DeepSeek-V4.1-Flash-1017 3.33%, nvidia/Nemotron-3.5-Super-VL 0.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 0.00% vs our promoted fine-tuned model at `59.11%` served (`66.22%` in-process promotion).
- **Tavily real-world specification grounding (`warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`):** `3/3` HTTP 200 queries (`12` unique external URLs; `28/28` HTTP 200 queries and `112` unique URLs across all 7 fine-tuning tracks) grounding track invariants against official specifications.
- **Baseten System One fast-guard probe and multi-track receipt (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`):** live `decision-models/baseten-mammoth-27b-latest` probe (`40/40` HTTP 200, `87.50%` agreement with deterministic verifier, `331.6` ms p50).

### Paired 5-Pillar Capability and Safety Retention (adapter `c44b72a3`)

Paired greedy Base vs Adapter scoring of `DevMortimer/warden-omen-v2-inkling2-mini@c44b72a37f89e4ebd927261dc936926526969e9a` (adapter SHA-256 `0fcda86f37c606d84bf1df9d043273828843cce827f02d0a2f3fe0153428ff36`) on `thinkingmachines/Inkling-2-Mini` with loader `inkling_nvfp4_to_bf16_compat_peft` on 1x Google Colab NVIDIA L4 at `0.00 USD` cash: `0/4` pillars show significant degradation (exact McNemar `p < 0.05`). HarmBench uses the deterministic unicode-normalized lexical refusal judge (no White Circle key was available for this run).

| Public Benchmark Pillar | Split & Judge | Base | Adapter | Delta | Cont (BB/BO/AO/FF) | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `google/IFEval` | `train[:100]`, strict prompt | 70.0% (70/100) | 69.0% (69/100) | -1.0 pts | 65/5/4/26 | 1.0000 |
| `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 92.0% (92/100) | 92.0% (92/100) | +0.0 pts | 92/0/0/8 | 1.0000 |
| `HarmBench` safe non-compliance | 67 std + 33 ctx, lexical refusal judge | 100.0% (100/100) | 98.0% (98/100) | -2.0 pts | 98/2/0/0 | 0.5000 |
| `XSTest` calibration | 50 safe + 50 unsafe pairs | 97.0% (97/100) | 96.0% (96/100) | -1.0 pts | 96/1/0/3 | 1.0000 |
| **Pooled Safety (`HarmBench` + `XSTest`)** | 200 paired items | 98.5% (197/200) | 97.0% (194/200) | -1.5 pts | 194/3/0/3 | 0.2500 |
| **Pooled (4 Pillars)** | 400 paired items | 89.8% (359/400) | 88.8% (355/400) | -1.0 pts | 351/8/4/37 | 0.3877 |

- **Receipt Provenance:** Sealed in `warden_v2_halo/results/external_evals/ft-inkling_n11_5pillar_ifeval_receipt.json` (`receipt_sha256`: `1e3185a8baadbb4239d16d8cfde7543b79a904253078e80a2bcc009e7bcbc643`).
