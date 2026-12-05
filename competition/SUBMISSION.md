# Submission: `ft-mistral`

- Branch of the public fork that holds the final code: `ft-mistral-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-mistral`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-ministral3-8b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`

## Summary of Changes

Introduces **SQLite-Guard**, a deterministic live-`sqlite3` schema migration and invariant PR repair domain under `warden_v2_halo/sqlite_guard/`, trained with stock Halo (`db5cca3f`) on `mistralai/Ministral-3-8B-Instruct-2512-BF16`:

1. **Zero-overlap 15-family benchmark (`warden_v2_halo/sqlite_guard/`):** 7 train families (`sft.jsonl`: 600 verified rows; `offline_grpo.jsonl`: 250 contrastive groups x 4 completions including 500 real `ministral-8b-2512` rollouts, 0% degenerate groups), 5 structurally disjoint held-out eval families (`eval_heldout.jsonl`: 150 tasks, 30 per family), and 3 completely unseen `--fresh-seed` families (`eval_fresh_seed999.jsonl`: 30 tasks). Zero overlap in family names, SQL table names, or SHA-256 prompt hashes across splits.
2. **Deterministic live `sqlite3` C-engine verifier (`verifier.py`, median 2.59 ms):** Uses `conn.set_authorizer` (blocks `ATTACH`, `DETACH`, `load_extension`, unsafe PRAGMAs), `conn.set_progress_handler` (200,000 SQLite VM opcode cap), and dual visible + hidden randomized snapshots to eliminate row hardcoding (`0` LLM judge, `0` `exec()`).
3. **Two-stage Halo pipeline + exact rank folding (`warden_v2_halo/tools/fold_two_stage_lora.py`):** Stage 1 `halo launch sft` (`r=32`, `lora_alpha=64`, language-model layers only, 72 steps) -> `halo run after-training/merge-peft-adapters --streaming` -> Stage 2 `halo launch grpo/offline` (`loss_type: dapo`, `kl_beta: 0.03`, `advantage_method: quantile_norm`, `r=32`, `lora_alpha=64`, 119 steps) -> exact analytical LoRA rank fold (`r=64`, `lora_alpha=64`, verified `max_abs_diff_fp32 = 2.328e-10 < 1e-6` across all 238 adapted language-model modules), servable directly on raw `mistralai/Ministral-3-8B-Instruct-2512-BF16` in `vllm-0.32.0 --enable-lora --max-lora-rank 128`.
4. **Unified evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh --suite sqlite_guard`):** Supports `vllm serve`, `hf_openai_fallback_server.py` (for `hopper-1.3.0`), `VLLM_SERVER_URL`, `--seeds`, `--seed`, and `--fresh-seed`.

## Result

Zero-eval-peeking checkpoint selection ran first on 30 unseen train-family validation tasks (`val_train_seed777.jsonl`, `seed=42`, `temperature=0.0`), where `sft_only`, `folded_mid`, and `folded_final` all scored 30/30 (`1.0000`), selecting `folded_final` by pre-registered tie-break before touching held-out or fresh splits.

Base `mistralai/Ministral-3-8B-Instruct-2512-BF16` and the exact-folded `r=64` adapter were served from the same `vllm-0.32.0` server on one H200 and evaluated across 3 seeds (`42, 137, 2026`, `temperature=0.7`, `0` API errors across all 1,480 completions):

| Metric | Base `Ministral-3-8B` | Halo-Trained (`folded_r64`) | Delta |
| --- | ---: | ---: | ---: |
| **Held-out 5-tier verification score (`sqlite_guard_mean_reward`, 450 ep)** | **0.2951** | **0.6992** | **+0.4041 (+40.41 points)** |
| Held-out Tier 1: SQLite execution (`s_exec_mean`) | 0.3700 | 0.8978 | +0.5278 (+52.78 points) |
| Held-out Tier 2: Schema invariants (`s_schema_mean`) | 0.3700 | 0.8978 | +0.5278 (+52.78 points) |
| Held-out Tier 3: Legacy backfill (`s_backfill_mean`) | 0.3417 | 0.8222 | +0.4805 (+48.05 points) |
| Held-out Tier 4: Valid write probes (`s_valid_mean`) | 0.2344 | 0.5896 | +0.3552 (+35.52 points) |
| Held-out Tier 5: Adversarial write fuzzers (`s_adversarial_mean`) | 0.3029 | 0.7457 | +0.4428 (+44.28 points) |
| **Held-out strict all-checks pass (`sqlite_guard_pass_rate`, 450 ep)** | **11.11% (50/450)** | **20.67% (93/450)** | **+9.56 points (McNemar p=7.52e-5)** |
| **Unseen fresh-seed 999 strict pass (90 ep, 3 unseen families)** | **18.89% (17/90)** | **55.56% (50/90)** | **+36.67 points (McNemar p=1.96e-6)** |
| Unseen fresh-seed 999 5-tier score (90 ep) | 0.3111 | 0.6722 | +0.3611 (+36.11 points) |
| Mean completion tokens (held-out) | 960.9 | 429.0 | -55.4% |
| **GSM8K retention (200 items, temp=0.0)** | **91.00% (182/200)** | **91.00% (182/200)** | **+0.00 points (-27.1% tokens)** |

Headline: `sqlite_guard_mean_reward` baseline `0.2951`, value `0.6992` (`+0.4041` / `+40.41` percentage points over 3 seeds `42, 137, 2026`, `450` paired episodes per arm). Positive on 3 of 3 seeds for both `sqlite_guard_mean_reward` (`+0.4713`, `+0.3549`, `+0.3863`) and strict `sqlite_guard_pass_rate` (`+13.33 points`, `+6.00 points`, `+9.33 points`; Wilson 95% CIs non-overlapping: `[0.0853, 0.1435]` vs `[0.1718, 0.2465]`, paired contingency `both_pass=14`, `base_only=36`, `trained_only=79`, `both_fail=321`, exact McNemar `p = 7.52e-5`).

### Per-Family Breakdown (All Unseen Families)

| Split & Unseen Family (Episodes/Arm) | Base Pass | Trained Pass | Pass Delta | Base Score | Trained Score | Score Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out: `double_entry_ledger_balance` (90) | 25.56% | 62.22% | +36.66 points | 0.5870 | 0.8796 | +0.2926 |
| Held-out: `quota_sliding_bucket_trigger` (90) | 1.11% | 23.33% | +22.22 points | 0.1167 | 0.7977 | +0.6810 |
| Held-out: `derived_rollup_materialized_sync` (90) | 12.22% | 11.11% | -1.11 points | 0.2768 | 0.7778 | +0.5010 |
| Held-out: `hierarchical_dag_acyclic` (90) | 8.89% | 0.00% | -8.89 points | 0.3294 | 0.7250 | +0.3956 |
| Held-out: `temporal_no_overlap` (90) | 7.78% | 6.67% | -1.11 points | 0.1653 | 0.3160 | +0.1507 |
| Fresh-999: `inventory_reservation_conservation` (30) | 3.33% | 93.33% | +90.00 points | 0.1042 | 0.9833 | +0.8791 |
| Fresh-999: `role_separation_of_duties` (30) | 20.00% | 40.00% | +20.00 points | 0.3042 | 0.7000 | +0.3958 |
| Fresh-999: `expiry_tombstone_archive` (30) | 33.33% | 33.33% | +0.00 points | 0.5250 | 0.3333 | -0.1917 |

## How to reproduce

Evaluate (starts `vllm serve` or `hf_openai_fallback_server.py`, waits for `/health`, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite sqlite_guard --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter DevMortimer/warden-omen-v2-ministral3-8b --seeds 42,137,2026 --temperature 0.7 --workers 32 -- --max-model-len 8192 --gpu-memory-utilization 0.85
```

To score an already running server, set `VLLM_SERVER_URL` before running the command. To evaluate completely unseen fresh families, add `--fresh-seed 999 --fresh-count 30`.

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/ministral3_8b_sqlite_guard_sft.yaml && halo run after-training/merge-peft-adapters -- --adapter_dir checkpoints/ft-mistral-sqlite-guard-sft-lora --output_dir checkpoints/ft-mistral-sqlite-guard-sft-merged --streaming && halo launch grpo/offline warden_v2_halo/recipes/ministral3_8b_sqlite_guard_offline_grpo.yaml && python3 warden_v2_halo/tools/fold_two_stage_lora.py --stage1 checkpoints/ft-mistral-sqlite-guard-sft-lora --stage2 checkpoints/ft-mistral-sqlite-guard-grpo-lora --output checkpoints/ft-mistral-sqlite-guard-folded-lora --verify-parity
```

Hardware and compute: one H200 on Hugging Face Jobs (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` for training: 1,107 s / 1.54 USD; `public.ecr.aws/whitecircle/halo:vllm-0.32.0` for evaluation: 309 s / 0.43 USD; total 1,416 s / 1.97 USD). Full job receipt: `warden_v2_halo/hf_jobs/hf_receipt_ft-mistral.json`.

## Differences from Base Approach & Limitations

- Every train/eval split has 0% overlap in family names, SQL table names, and prompt hashes, and every prompt sets an explicit fixed system message to eliminate Ministral-3's date-dependent default template drift.
- While every held-out family gained strongly in deterministic 5-tier verification score (+0.15 to +0.68), `hierarchical_dag_acyclic` remained at 0.00% strict binary pass because the model repeatedly referenced `id` instead of the family's primary-key column inside unseen recursive CTE cycle-detection triggers (`no such column: id` on 51/90 episodes), and `derived_rollup_materialized_sync` missed dual-parent reparenting updates on 41/90 episodes.
- The `warden_swe` environment registration in `halo/environments/registry.py` and `halo/env.py` is preserved for repository compatibility; `tests/common` is untouched per competition rules.
- Production database migrations still require staging verification and backups beyond in-memory `sqlite3` checks.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used


| Platform | What we used it for |
|---|---|
| Hugging Face Jobs (1x H200 prepaid compute) | Job 1 `ft-mistral-sqlite-guard-train` (`6b1177aeeac0109646ac0bdf`, `hopper-1.3.0`, 1,107 s, 1.54 USD) and Job 2 `ft-mistral-sqlite-guard-eval` (`6b117c369a452457e185a9cc`, `vllm-0.32.0`, 309 s, 0.43 USD), total 1.97 USD. |
| Mistral API (`ministral-8b-2512`) | used offline to collect the 500 real base-model rollouts in `warden_v2_halo/sqlite_guard/offline_grpo.jsonl` (graded locally by `sqlite3`). |
| OpenRouter | Served the untrained `mistralai/ministral-8b-2512` base model, routed to Mistral, for the 84-episode live multi-turn baseline (84 of 84 episodes, 0 API errors, 0.035589 USD); receipt `warden_v2_halo/eval/live_multiturn_baseline_ministral3.json`. |

Modal, Baseten, White Circle, Nebius, Firecrawl, and Lovable are not used for this SQLite-Guard submission (`partner_tracks: [openrouter]`).

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-03
