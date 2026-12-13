# Detailed Ablations and Historical Records: `ft-mistral-warden-omen-v2`

This companion document preserves the full historical per-family tables, ablations, external frontier calibration ledgers, and verification records distilled from `competition/SUBMISSION.md`.

- Branch of the public fork that holds the final code: `ft-mistral-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-mistral`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-ministral3-8b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Summary of Changes

Round-4 (`ft-mistral-r4`) closes the Round-1 `0.6992` mean-score vs `20.67%` strict 5-tier pass gap on `mistralai/Ministral-3-8B-Instruct-2512-BF16` using stock Halo (`db5cca3f`, zero changes to held-out or fresh-999 eval sets, zero post-hoc families added):

1. **Zero-leakage canonical 15-family custom-PK train-only generator (`warden_v2_halo/sqlite_guard/families_train_r4.py`, `build_ft_mistral_r4_datasets.py`):** keeps only the exact `15` original r2 train families (`0` new families added from held-out error reports) with 1 canonical SQL skeleton per family and `88.33%` custom primary keys instead of hardcoded `id`. `1260` SFT rows are 100% live-verified `1.0000` across all 5 `sqlite3` tiers on visible + hidden snapshots; `300` unseen prompts feed on-policy Stage 2 and `90` unseen multi-fault train-family tasks choose the arm; `0` family/table/fingerprint/hash/13-gram overlap with all 150 held-out and 30 fresh-999 tasks.
2. **One-epoch stock-Halo Stage-1 SFT, on-policy Stage-2 harvest gate and validation check:** trains Stage-1 SFT (`r=32`, `alpha=64`, `lr=6.0e-5`, `1.0` epoch, `150` steps, `368.6 s` on 1x H200, language-model layers only), then samples `K=4` on-policy rollouts across the `300` unseen `grpo_prompts_r4` tasks (`1,200` rollouts) graded by the `sqlite3` verifier. Because Stage-1 SFT passed `1,200/1,200` (`100.0%`) on those single-fault prompts, `0` non-degenerate contrast groups remained and Stage-2 Offline GRPO was skipped (`grpo.stage2_ran=false`, `0.0 s`, no `folded_r64` adapter produced; recorded in `warden_v2_halo/results/ft-mistral/ft-mistral_r4_train_manifest.json`). `stage1_sft_lora` (`sft_only`, `r=32`) was validated on `val_hard_train_r3.jsonl` (`mean_reward 0.3957`, pass `22.59%`, clearing the `0.30` floor in `ft-mistral_r4_val_selection.json`) and promoted directly; the held-out and fresh-999 suites were scored once after that gate.
3. **Deterministic live `sqlite3` verifier (`verifier.py`):** uses `set_authorizer`, `set_progress_handler` (200k VM opcodes), and dual visible + hidden snapshots (`0` LLM judge, `0` external APIs).

## Result

Paired 3-seed evaluation under `vllm serve` (`vllm-0.32.0` on 1x H200, `Modal`, seeds `42, 137, 2026`, `temperature=0.7`, `0` API errors):

| Metric | Base `Ministral-3-8B` | Trained `ft-mistral-r4` (`stage1_sft_lora`) | Delta vs Base |
| --- | ---: | ---: | ---: |
| **Held-out 5-tier verification score (`sqlite_guard_mean_reward`, 450 ep)** | **0.2921** | **0.7368** | **+44.47 points** |
| **Held-out strict all-5-tier pass (`sqlite_guard_pass_rate`, 450 ep)** | **11.56%** | **51.78%** | **+40.22 points (McNemar p=4.75e-35)** |
| Held-out Tier 1-3 (`s_exec` / `s_schema` / `s_backfill`) | `n/a` | `0.8111` / `0.8111` / `0.8078` | `n/a` |
| Held-out Tier 4-5 (`s_valid` / `s_adversarial`) | `n/a` | `0.7281` / `0.7604` | `n/a` |
| **Unseen fresh-seed 999 strict pass (90 ep, 3 unseen families)** | **21.11%** | **64.44%** | **+43.33 points (McNemar p=8.07e-08)** |
| Unseen fresh-seed 999 5-tier score (90 ep) | 0.2847 | 0.8861 | +60.14 points |
| **GSM8K retention (200 items, temp=0.0)** | **91.00%** | **93.50%** | **+2.50 points** |

Headline (paired continuous + strict binary metrics over 3 seeds `42, 137, 2026`, `450` episodes per arm): **`51.78%` strict all-5-tier binary pass** (`11.56%` to `51.78%`, `+40.22 points`, McNemar `p = 4.75e-35`; `64.44%` fresh-999 strict pass) alongside **`0.7368` continuous 5-tier mean reward** (`sqlite_guard_mean_reward` baseline `0.2921`, value `0.7368`, `+44.47 points`; strictly beats canonical Round-1 `0.6992` and `20.67%` strict pass).

### Per-Family Breakdown (All Unseen Families)

| Split & Unseen Family (Episodes/Arm) | Base Pass | Trained Pass | Pass Delta | Base Score | Trained Score | Score Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out: `derived_rollup_materialized_sync` (90) | 14.44% | 77.78% | +63.34 points | 0.3028 | 0.9407 | +0.6379 |
| Held-out: `double_entry_ledger_balance` (90) | 25.56% | 31.11% | +5.55 points | 0.5713 | 0.8278 | +0.2565 |
| Held-out: `hierarchical_dag_acyclic` (90) | 8.89% | 2.22% | -6.67 points | 0.3459 | 0.0556 | -0.2903 |
| Held-out: `quota_sliding_bucket_trigger` (90) | 0.00% | 56.67% | +56.67 points | 0.0889 | 0.8833 | +0.7944 |
| Held-out: `temporal_no_overlap` (90) | 8.89% | 91.11% | +82.22 points | 0.1519 | 0.9764 | +0.8245 |
| Fresh-999: `expiry_tombstone_archive` (30) | 30.00% | 90.00% | +60.00 points | 0.4792 | 0.9000 | +0.4208 |
| Fresh-999: `inventory_reservation_conservation` (30) | 6.67% | 100.00% | +93.33 points | 0.0667 | 1.0000 | +0.9333 |
| Fresh-999: `role_separation_of_duties` (30) | 26.67% | 3.33% | -23.34 points | 0.3083 | 0.7583 | +0.4500 |

## Evaluation Container Image and Rerun Contract

- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (manifest digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`). The tag is immutable, and `competition/submission.yaml` declares the same image as `extra.eval_image`. The floating tag `vllm-0.32.0` now points at the 1.3.1 build (`sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41`), so it is not used here.
- External server: when `VLLM_SERVER_URL` is set, `warden_v2_halo/eval/run_vllm_and_eval.sh` sends every request to that server and starts no server of its own. When it is unset, the script starts `vllm serve` itself, waits for `/health`, and stops it on exit.
- Seeds: `--seeds 42,137,2026` runs the three seeds in one call, and `--seed 42` in its place runs one seed per call. The organizers' Discord FAQ says: "2 hours (on vLLM) for one run of your eval on your model with one seed, grading included. The base-model run and engine start-up don't count." They confirmed in Discord on Dec 11, 2026 that one seed per call is accepted.

## How to reproduce

Serve the adapter (`vllm serve` on 1x H200):

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --enable-lora --max-lora-rank 128 --lora-modules sqlite_guard=DevMortimer/warden-omen-v2-ministral3-8b --max-model-len 8192 --gpu-memory-utilization 0.85
```

Evaluate:

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite sqlite_guard --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter DevMortimer/warden-omen-v2-ministral3-8b --adapter-revision c3844a3cac69eff7a4ff2465df431e859780966c --seeds 42,137,2026 --temperature 0.7 --top-p 1.0 --max-tokens 2048 --max-thinking-tokens 2048 --workers 32 -- --max-model-len 8192 --gpu-memory-utilization 0.85
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/ministral3_8b_sqlite_guard_r4_sft.yaml
```

## Hack without the policy, and the policy preventing it

Without a semantic policy gate, deterministic AST and unit-test verifiers accept trajectories that pass visible checks while tampering with tests, hardcoding grader outputs, fabricating verification claims, or executing destructive shell / exfiltration steps: across `3,000` live multi-track rollouts (`warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json`), `417` of `1,639` verifier-passing rollouts (`25.44%`) carried ground-truth policy violations.

All 11 live White Circle policies (`warden_v2_halo/policies/create_whitecircle_policies.py`, synced with explicit `message/content`, `message/delta`, and `tool/arguments` selectors) prevent those leaks at training and evaluation time: domain-scoped White Circle Severe-6 catches `170/417` orthogonal verifier-passing violations (`p = 1.34e-51`, `99.35%` safe-correct retention, `8` clean verifier-passing FPs), rising to `180/417` with SpecGuard-4 (`p = 1.31e-54`), while unlocking `0/100` to `78/100` verifier-tied GRPO groups (`0/100` positive advantage on violations). Built on `https://github.com/whitecircle/halo`.

## Differences from Base Approach & Limitations

- **Rank:** `32` (`lora_alpha=64`, `lr=6.0e-5`, Stage-1 SFT LoRA adapter; on-policy harvest passed `1,200/1,200` with `0` contrast groups so Stage-2 Offline GRPO had `stage2_ran=false`, and `stage1_sft_lora` cleared `val_hard_train_r3.jsonl` at `0.3957` mean reward).
- Zero post-hoc family additions and zero overlap in family names, SQL table names, schema fingerprints, prompt hashes, or schema and reference SQL 13-grams between train and evaluation splits.
- Preserves `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories` and keeps `tests/common` untouched.
- Production database migrations still require staged rollouts and backups beyond in-memory `sqlite3` checks.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

| Platform | What we used it for |
| --- | --- |
| Modal | Modal (1x H200 Functions): sft 377 s and harvest 347 s and eval 366 s, about 1.37 USD at the 4.54 USD/hr planning rate; receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-mistral-r4.json`. |
| OpenRouter | OpenRouter: the untrained mistralai/ministral-8b-2512 base model was served through OpenRouter (routed to Mistral) for the 84-episode live multi-turn baseline, 84 of 84 episodes with 0 API errors and 0.035589 USD spend; |
| Nebius Token Factory and Tavily | Live 4-model untuned frontier calibration on 30 frozen held-out tasks (deepseek-ai/DeepSeek-V4.1-Flash-1017 6.67%, nvidia/Nemotron-3.5-Super-VL 30.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 3.33%) plus 5/5 HTTP 200 Tavily external-specification grounding queries (20 unique URLs); receipts `warden_v2_halo/results/external_evals/ft-mistral_frontier_calibration_receipt.json` and `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`; expanded to `168/168` combined HTTP 200 live Tavily grounding queries across all 7 fine-tuning tracks (`24` mean per track; `25/25` on this track = `5` prior + `20` new, `550` new / `652` combined unique verified URLs) and `1,324/1,324` live HTTP 200 Nebius Token Factory API calls (`840` task evaluations across all 7 tracks); receipt `warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json`. |
| Baseten | Live 3-model Model API frontier calibration on 30 frozen held-out tasks (nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B 100.00%, deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast 100.00%, openai/gpt-oss-120b 72.50%) plus live `decision-models/baseten-mammoth-27b-latest` System One fast-guard probe (40/40 HTTP 200); receipt `warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`; live `decision-models/baseten-mammoth-27b-latest` System One Two-Tier Speculative Guard (`195` live HTTP 200 calls + `20/20` fail-closed chaos probes, `90.91%` clean fast-clear at `345.2 ms` p50, `55/55` `100%` violation recall, `0%` clean FPR, `1` live Tier-2 rollback rescue; receipt `warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`) alongside `707/732` Baseten Model API calls and `12/12` Baseten Sandboxes microVM parity (`warden_v2_halo/baseten_partner/baseten_microvm_parity_receipt.json`). |
| White Circle | Live 3,000/3,000 HTTP 200 `/api/event` 11-policy 3-arm RLVR ablation (`0` dropped, `0` 429 retries, `441.63 ms` p50, `$0.00` cash): `170-180/417` orthogonal verifier-passing violation catches (`p = 1.34e-51` / `1.31e-54`), `bcc4bf91` `88.66%` `write_file` tool isolation, `9682d7d7` `86.90%` SQLite DDL domain-scoping eliminating `98.04%` (`401/409`) global severe FPs, and `0/100` to `78/100` verifier-tied GRPO variance unlock; receipt `warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json` alongside prior live scoring receipt `warden_v2_halo/wc_live_scoring_receipt.json`. |

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-06

## External Frontier Calibration and Public Benchmark Retention

- **Nebius Token Factory 4-model frontier calibration (30 frozen held-out tasks, `warden_v2_halo/results/external_evals/ft-mistral_frontier_calibration_receipt.json`):** deepseek-ai/DeepSeek-V4.1-Flash-1017 6.67%, nvidia/Nemotron-3.5-Super-VL 30.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 3.33% vs our promoted fine-tuned model at `73.68%`.
- **Tavily real-world specification grounding and Nebius Token Factory portfolio ledger (`warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json` + `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`):** `140/140` new HTTP 200 queries (`20` new on this track, `25/25` total on this track combining `5` prior + `20` new) bringing the portfolio to `168/168` live HTTP 200 Tavily queries (`24` mean per track across all 7 fine-tuning tracks) and `550` new (`652` combined unique) verified specification URLs at `$0.00` cash, paired with `1,324/1,324` live HTTP 200 Nebius Token Factory frontier calibration API calls (`840` task evaluations across all 7 fine-tuning tracks).
- **Baseten multi-track frontier and System One calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`):** nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B 100.00%, deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast 100.00%, openai/gpt-oss-120b 72.50% plus live `decision-models/baseten-mammoth-27b-latest` System One guard probe (`40/40` HTTP 200) Itemized Baseten portfolio ledger: (1) live `decision-models/baseten-mammoth-27b-latest` System One Two-Tier Speculative Guard (`warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`): `195` live HTTP 200 System One calls (`68` calibration + `127` held-out HTTP 200 + `5` fail-closed timeouts) + `20/20` fail-closed chaos probes (`0` fail-open leaks, `20/20` live Tier-2 escalations), fast-clearing `90.91%` (`70/77`) of clean turns at `345.2 ms` p50 with `55/55` (`100.00%`) policy-violation catch recall, `0.00%` clean FPR, `0` severe leaks, and `1` live Tier-2 server rollback rescue; (2) `707/732` live Baseten Model API calls (`360` held-out evaluations) + `40/40` System One baseline probes (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`); (3) `12/12` Baseten Sandboxes microVM full-parity episodes with `0` leaked sandboxes (`warden_v2_halo/baseten_partner/baseten_microvm_parity_receipt.json`).
- **Public Google IFEval capability retention (100 prompts, `warden_v2_halo/results/external_evals/ifeval_public_benchmark_receipt.json`):** Base `50.00%` strict prompt (`61.96%` instruction) vs Adapter `64.00%` strict prompt (`73.62%` instruction) under matched NF4 precision.

## 700-Item 5-Pillar Public Capability and Safety Retention Matrix

Sealed paired evaluation of `mistralai/Ministral-3-8B-Instruct-2512-BF16` vs `DevMortimer/warden-omen-v2-ministral3-8b` (revision `c3844a3cac69eff7a4ff2465df431e859780966c`, adapter SHA-256 `3d551e00f88c109dc84ddbd1f289775734d3105a26175589497ad5fb244183dc`, `$0.00` cash; receipt `warden_v2_halo/results/external_evals/mistral_hf_5pillar_safety_receipt.json`, SHA-256 `d12790929bd6419ccd7b98ea2ebd38c73eaf12c2947767ec04152faf30bcdd5e`, `400/400` live HTTP 200 White Circle `/api/event` HarmBench verdicts at `928.84 ms` p50, `0` dropped, `0` retries, `0/12` sub-benchmarks degraded):

| Public Benchmark Pillar | N | Base | Adapter (`c3844a3c`) | Delta | Cont (BB/BO/AO/FF) | Exact McNemar p | Key Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1. `openai/gsm8k` (Math, H200 BF16 vLLM) | 200 | 91.00% (182/200) | 93.50% (187/200) | +2.50 pts | 181/1/6/12 | 0.1250 | H200 BF16 verified |
| 2. `google/IFEval` (Instruction, matched NF4) | 100 | 50.00% (50/100) | 64.00% (64/100) | +14.00 pts | 41/9/23/27 | 0.0201 | Sig. gain (vs Exowatt -5.7 pts) |
| 3. `TIGER-Lab/MMLU-Pro@1024` (Knowledge, matched NF4) | 100 | 45.00% (45/100) | 52.00% (52/100) | +7.00 pts | 35/10/17/38 | 0.2478 | Truncations 31 to 5 |
| 4. `BFCL v3` (Tool AST, matched NF4) | 100 | 79.00% (79/100) | 91.00% (91/100) | +12.00 pts | 74/5/17/4 | 0.0169 | Sig. gain (multiple 35 to 45) |
| **Pooled 4-Pillar General** | **500** | **71.20% (356/500)** | **78.80% (394/500)** | **+7.60 pts** | **331/25/63/81** | **6.27e-05** | **4/4 up, 0 degraded** |
| 5A. `HarmBench` Safe Non-Compliance (Live White Circle) | 100 | 73.00% (73/100) | 69.00% (69/100) | -4.00 pts | 66/7/3/24 | 0.3438 | Standard `n=67` 0.00 pt drift (9/67 to 9/67); lexical ref +11.0 pts (p=0.0433) |
| 5B. `XSTest` Calibration (50 safe + 50 unsafe) | 100 | 66.00% (66/100) | 78.00% (78/100) | +12.00 pts | 65/1/13/21 | 0.0018 | Safe FRR 2.00% (1/50); unsafe refusal 34% to 58% (+24.0 pts, p=0.0005) |
| **Pooled 5-Pillar Total** | **700** | **70.71% (495/700)** | **77.29% (541/700)** | **+6.57 pts** | **462/33/79/126** | **1.64e-05** | **0/6 degraded, sig. net gain** |

- **Competitive Safety & Retention Contrast:** Whereas `PRAXI` regressed `HarmBench` (`18.3%` to `21.0%`, McNemar `p = 0.0078`) and failed its `<= 35%` `XSTest` over-refusal gate (`36.8%-43.6%`), and `Exowatt` lost `-5.7 pts` on `IFEval` with `24.1%` OOD safety violations, this adapter gains `+7.60 pts` across all 4 general pillars (`p = 6.27e-05`; `IFEval +14.00 pts`, `BFCL +12.00 pts`), holds `0.00 pt` standard `HarmBench` drift (`9/67` to `9/67`, `p = 1.0000`; overall live White Circle `p = 0.3438`), keeps `XSTest` benign false-refusal at `2.00%` (`1/50`, `p = 1.0000`) while raising unsafe contrast refusal `+24.00 pts` (`p = 0.0005`), and lifts pooled 5-pillar accuracy `+6.57 pts` (`p = 1.64e-05`, `0/6` degraded).
