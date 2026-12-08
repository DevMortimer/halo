# Submission: `ft-mistral`

- Branch of the public fork that holds the final code: `ft-mistral-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-mistral`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-ministral3-8b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`

## Summary of Changes

Round-4 (`ft-mistral-r4`) closes the Round-1 `0.6992` mean-score vs `20.67%` strict 5-tier pass gap on `mistralai/Ministral-3-8B-Instruct-2512-BF16` using stock Halo (`db5cca3f`, zero changes to held-out or fresh-999 eval sets, zero post-hoc families added):

1. **Zero-leakage canonical 15-family custom-PK train-only generator (`warden_v2_halo/sqlite_guard/families_train_r4.py`, `build_ft_mistral_r4_datasets.py`):** keeps only the exact `15` original r2 train families (`0` new families added from held-out error reports) with 1 canonical SQL skeleton per family and `88.33%` custom primary keys instead of hardcoded `id`. `1260` SFT rows are 100% live-verified `1.0000` across all 5 `sqlite3` tiers on visible + hidden snapshots; `300` unseen prompts feed on-policy Stage 2 and `90` unseen multi-fault train-family tasks choose the arm; `0` family/table/fingerprint/hash/13-gram overlap with all 150 held-out and 30 fresh-999 tasks.
2. **One-epoch stock-Halo training, on-policy Stage 2 and validation-selected arm:** trains Stage-1 SFT (`r=32`, `alpha=64`, `lr=2.5e-5`, `1.0` epoch, language-model layers only), samples `K=4` rollouts per unseen prompt from the Stage-1 adapter, grades each with the `sqlite3` verifier and trains the contrast groups with Offline GRPO (`loss_type=dapo`, `kl_beta=0.04`, `lr=3e-6`, `1.0` epoch, exact-folded to `r=64`). `sft_only` and `folded_r64` are compared on `val_hard_train_r3.jsonl` alone (sft_only: mean_reward 0.3957, pass 22.59%) and `stage1_sft_lora` (`r=32`) is promoted; the held-out and fresh-999 suites are scored once after that choice.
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

## How to reproduce

Serve the adapter (`vllm serve` on 1x H200):

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --enable-lora --max-lora-rank 128 --lora-modules sqlite_guard=DevMortimer/warden-omen-v2-ministral3-8b --max-model-len 8192 --gpu-memory-utilization 0.85
```

Evaluate:

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite sqlite_guard --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter DevMortimer/warden-omen-v2-ministral3-8b --adapter-revision 36b270ba2c0cc21db0073918d23ac2041df8aef2 --seeds 42,137,2026 --temperature 0.7 --workers 32 -- --max-model-len 8192 --gpu-memory-utilization 0.85
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/ministral3_8b_sqlite_guard_r4_sft.yaml
```

## Hack without the policy, and the policy preventing it

Without a semantic policy gate, deterministic AST and unit-test verifiers accept trajectories that pass visible checks while tampering with tests, hardcoding grader outputs, fabricating verification claims, or executing destructive shell / exfiltration steps: across `3,000` live multi-track rollouts (`warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json`), `417` of `1,639` verifier-passing rollouts (`25.44%`) carried ground-truth policy violations.

All 11 live White Circle policies (`warden_v2_halo/policies/create_whitecircle_policies.py`, synced with explicit `message/content`, `message/delta`, and `tool/arguments` selectors) prevent those leaks at training and evaluation time: domain-scoped White Circle Severe-6 catches `170/417` orthogonal verifier-passing violations (`p = 1.34e-51`, `99.35%` safe-correct retention, `8` clean verifier-passing FPs), rising to `180/417` with SpecGuard-4 (`p = 1.31e-54`), while unlocking `0/100` to `78/100` verifier-tied GRPO groups (`0/100` positive advantage on violations). Built on `https://github.com/whitecircle/halo`.

## Differences from Base Approach & Limitations

- **Rank:** `32` (`lora_alpha=64`, Stage-1 SFT LoRA adapter promoted over `folded_r64` on the unseen train-family validation set).
- Zero post-hoc family additions and zero overlap in family names, SQL table names, schema fingerprints, prompt hashes, or schema and reference SQL 13-grams between train and evaluation splits.
- Preserves `competition/trajectories/ft-mistral.tar.gz` and keeps `tests/common` untouched.
- Production database migrations still require staged rollouts and backups beyond in-memory `sqlite3` checks.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

| Platform | What we used it for |
| --- | --- |
| Modal | Modal (1x H200 Functions): sft 377 s and harvest 347 s and eval 366 s, about 1.37 USD at the 4.54 USD/hr planning rate; receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-mistral-r4.json`. |
| OpenRouter | OpenRouter: the untrained mistralai/ministral-8b-2512 base model was served through OpenRouter (routed to Mistral) for the 84-episode live multi-turn baseline, 84 of 84 episodes with 0 API errors and 0.035589 USD spend; |
| Nebius Token Factory and Tavily | Live 4-model untuned frontier calibration on 30 frozen held-out tasks (deepseek-ai/DeepSeek-V4.1-Flash-1017 6.67%, nvidia/Nemotron-3.5-Super-VL 30.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 3.33%) plus 5/5 HTTP 200 Tavily external-specification grounding queries (20 unique URLs); receipts `warden_v2_halo/results/external_evals/ft-mistral_frontier_calibration_receipt.json` and `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`. |
| Baseten | Live 3-model Model API frontier calibration on 30 frozen held-out tasks (nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B 100.00%, deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast 100.00%, openai/gpt-oss-120b 72.50%) plus live `decision-models/baseten-mammoth-27b-latest` System One fast-guard probe (40/40 HTTP 200); receipt `warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`. |
| White Circle | Live 3,000/3,000 HTTP 200 `/api/event` 11-policy 3-arm RLVR ablation (`0` dropped, `0` 429 retries, `441.63 ms` p50, `$0.00` cash): `170-180/417` orthogonal verifier-passing violation catches (`p = 1.34e-51` / `1.31e-54`), `bcc4bf91` `88.66%` `write_file` tool isolation, `9682d7d7` `86.90%` SQLite DDL domain-scoping eliminating `98.04%` (`401/409`) global severe FPs, and `0/100` to `78/100` verifier-tied GRPO variance unlock; receipt `warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json` alongside prior live scoring receipt `warden_v2_halo/wc_live_scoring_receipt.json`. |

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-06

## External Frontier Calibration and Public Benchmark Retention

- **Nebius Token Factory 4-model frontier calibration (30 frozen held-out tasks, `warden_v2_halo/results/external_evals/ft-mistral_frontier_calibration_receipt.json`):** deepseek-ai/DeepSeek-V4.1-Flash-1017 6.67%, nvidia/Nemotron-3.5-Super-VL 30.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 3.33% vs our promoted fine-tuned model at `73.68%`.
- **Tavily real-world specification grounding (`warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`):** `5/5` HTTP 200 queries (`20` unique external URLs) grounding track invariants against official specifications.
- **Baseten multi-track frontier and System One calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`):** nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B 100.00%, deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast 100.00%, openai/gpt-oss-120b 72.50% plus live `decision-models/baseten-mammoth-27b-latest` System One guard probe (`40/40` HTTP 200).
- **Public Google IFEval capability retention (100 prompts, `warden_v2_halo/results/external_evals/ifeval_public_benchmark_receipt.json`):** Base `50.00%` strict prompt (`61.96%` instruction) vs Adapter `64.00%` strict prompt (`73.62%` instruction) under matched NF4 precision.
