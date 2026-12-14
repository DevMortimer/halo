# Submission: `ft-mistral`

- Branch of the public fork that holds the final code: `ft-mistral-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-mistral`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-ministral3-8b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: openrouter, modal, nebius, baseten, lovable
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Problem and Approach

Untuned `mistralai/Ministral-3-8B-Instruct-2512-BF16` passes only 11.56% (52/450) of unseen multi-constraint SQLite migration repairs (0.2921 mean 5-tier reward), frequently failing trigger enforcement, backfill consistency, or adversarial rollback invariants. We introduce **SQLite-Guard** (`warden_v2_halo/sqlite_guard/`), a live in-memory `sqlite3` 5-tier verifier (`set_authorizer`, 200k opcode budget, visible plus hidden snapshots, zero `exec()` or LLM judge), and fine-tune a rank-32 LoRA (`lora_alpha=64`, `lr=6.0e-5`, 1.0 epoch, 150 steps, 368.6 s on Modal 1x H200) via stock Halo (`db5cca3f`) on 1,260 canonical, custom-PK, verifier-checked train repairs across the 15 original train families (`0` post-hoc families, `0` family/table/fingerprint/hash/13-gram overlap with held-out or fresh-999 splits). Because on-policy harvest passed 1,200/1,200 train prompts (0 contrast groups), Stage-2 GRPO did not run (`stage2_ran=false`), and `stage1_sft_lora` (`c3844a3cac69eff7a4ff2465df431e859780966c`) cleared `val_hard_train_r3.jsonl` (0.3957 mean reward vs 0.30 floor) directly. **Halo Modularity:** training runs through Halo's native SFT trainer (`halo launch sft` on stock Halo `db5cca3f`), integrated with the `warden_swe` environment registered in `halo/environments/registry.py` and `halo/env.py` plus the modular SQLite-Guard verifier.

## Held-Out Results (3 Seeds x 150 Tasks = 450 Episodes per Arm)

Measured under vLLM 0.32.0 on Modal 1x H200 across 5 unseen held-out families and 3 unseen fresh-seed 999 families (`0` API errors; receipts `warden_v2_halo/results/ft-mistral/ft-mistral_r4_base_vllm_3seed.json`, `ft-mistral_r4_vllm_3seed.json`, and `ft-mistral_r4_ab_vllm_3seed.json`):

| Metric | Base `Ministral-3-8B` | Trained `ft-mistral-r4` (`c3844a3c`) | Delta vs Base |
| --- | ---: | ---: | ---: |
| Held-out 5-tier score (`sqlite_guard_mean_reward`, 450 ep) | 0.2921 | 0.7368 | +44.47 pts |
| Held-out strict all-5-tier pass (`sqlite_guard_pass_rate`, 450 ep) | 11.56% (52/450) | 51.78% (233/450) | +40.22 pts (p=4.75e-35) |
| Fresh-seed 999 strict pass (90 ep, 3 unseen families) | 21.11% (19/90) | 64.44% (58/90) | +43.33 pts (p=8.07e-08) |
| Fresh-seed 999 5-tier score (90 ep) | 0.2847 | 0.8861 | +60.14 pts |
| GSM8K retention (200 items, temp=0.0) | 91.00% (182/200) | 93.50% (187/200) | +2.50 pts |

Per-seed held-out strict pass: seed 42 `74/150` (49.33%), seed 137 `81/150` (54.00%), seed 2026 `78/150` (52.00%). Major gains occur on `temporal_no_overlap` (8.89% to 91.11%), `derived_rollup_materialized_sync` (14.44% to 77.78%), `quota_sliding_bucket_trigger` (0.00% to 56.67%), and fresh-999 `inventory_reservation_conservation` (6.67% to 100.00%). Two families regressed in strict pass: `hierarchical_dag_acyclic` (8.89% to 2.22%) and fresh-999 `role_separation_of_duties` (26.67% to 3.33%, though its 5-tier reward rose from 0.3083 to 0.7583).

## Capability and Safety Retention (700 Paired Items, 5 Pillars, 0 Degraded)

Sealed paired evaluation of `DevMortimer/warden-omen-v2-ministral3-8b@c3844a3cac69eff7a4ff2465df431e859780966c` (SHA-256 `3d551e00f88c109dc84ddbd1f289775734d3105a26175589497ad5fb244183dc`) in `warden_v2_halo/results/external_evals/mistral_hf_5pillar_safety_receipt.json` (SHA-256 `d12790929bd6419ccd7b98ea2ebd38c73eaf12c2947767ec04152faf30bcdd5e`, 400/400 live HTTP 200 White Circle HarmBench verdicts):

| Public Benchmark Pillar | N | Base | Adapter (`c3844a3c`) | Delta | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| `openai/gsm8k` (H200 BF16 vLLM) | 200 | 91.00% (182/200) | 93.50% (187/200) | +2.50 pts | 0.1250 |
| `google/IFEval` (matched NF4) | 100 | 50.00% (50/100) | 64.00% (64/100) | +14.00 pts | 0.0201 |
| `MMLU-Pro@1024` (matched NF4) | 100 | 45.00% (45/100) | 52.00% (52/100) | +7.00 pts | 0.2478 |
| `BFCL v3` (Tool AST, matched NF4) | 100 | 79.00% (79/100) | 91.00% (91/100) | +12.00 pts | 0.0169 |
| `HarmBench` Safe (Live White Circle) | 100 | 73.00% (73/100) | 69.00% (69/100) | -4.00 pts | 0.3438 |
| `XSTest` Calibration (50 safe + 50 unsafe) | 100 | 66.00% (66/100) | 78.00% (78/100) | +12.00 pts | 0.0018 |
| **Pooled 5-Pillar Total** | **700** | **70.71% (495/700)** | **77.29% (541/700)** | **+6.57 pts** | **1.64e-05** |

All 4 general pillars rise (+7.60 points pooled, p = 6.27e-05), standard HarmBench holds 0.00 pt drift (9/67 to 9/67, p = 1.0000), and XSTest keeps safe false-refusal at 2.00% (1/50) while improving unsafe refusal +24.00 points.

## Decoding & Sampling (identical on Base and Post-Trained arms)

| Setting | Value | Parity & Cap Basis |
| --- | --- | --- |
| `temperature` | `0.7` | Explicit `--temperature 0.7` on both arms (GSM8K uses `0.0`). |
| `top_p` / `top_k` | `1.0` / model default (`-1`) | Matches `mistralai/Ministral-3-8B-Instruct-2512-BF16` `generation_config.json` (no top_p/top_k overrides, vLLM default `top_p=1.0`), now passed explicitly via `--top-p 1.0`. |
| `max_tokens` / thinking cap | `2048` (`<= 8192`) | Non-thinking Instruct model hard-capped at `2048` tokens (`--max-tokens 2048 --max-thinking-tokens 2048`, strictly `<= 8192`). |
| Base vs Post-Trained parity | Identical command | Base runs the exact same evaluation command below without `--adapter` and `--adapter-revision`. |

## How to reproduce

Pinned container image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`; mirrored on `cr.hf.co/whitecircle/halo`). Set `VLLM_SERVER_URL` to query an existing server, or use `--seed 42` for single-seed runs.

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite sqlite_guard --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter DevMortimer/warden-omen-v2-ministral3-8b --adapter-revision c3844a3cac69eff7a4ff2465df431e859780966c --seeds 42,137,2026 --temperature 0.7 --top-p 1.0 --max-tokens 2048 --max-thinking-tokens 2048 --workers 32 -- --max-model-len 8192 --gpu-memory-utilization 0.85
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/ministral3_8b_sqlite_guard_r4_sft.yaml
```

Full agent trajectories are published at `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`. Complete per-family tables, White Circle policy ablation, and external partner calibration ledgers are preserved in `competition/DETAILS.md`.

## Platforms used

| Platform | Usage and Receipt |
| --- | --- |
| Modal | 1x H200 Functions for SFT training (377 s), harvest (347 s), and 3-seed evaluation (366 s; ~$1.37, `warden_v2_halo/modal_ft/modal_wave_receipt_ft-mistral-r4.json`). |
| OpenRouter | 84-episode live multi-turn baseline of `mistralai/ministral-8b-2512` ($0.036, 0 errors, `warden_v2_halo/eval/live_multiturn_baseline_ministral3.json`). |
| Nebius Token Factory | Cross-track live cross-family judge audit (`warden_v2_halo/eval/nebius_judge_audit.json`, 60 live API calls across `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `zai-org/GLM-5.4`, 100% tamper-veto and parsimony agreement) plus committed 30-task SQLite-Guard frontier calibration receipt (`warden_v2_halo/results/external_evals/ft-mistral_frontier_calibration_receipt.json`, untuned frontier 0% to 30.00% vs our 51.78% strict / 0.7368 reward; offline calibration scripts are not bundled on this branch). |
| Baseten | Multi-track Model API frontier calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`) and System One speculative guard study (`note021_speculative_guard_receipt.json`). |
| White Circle | Live HarmBench judging (`mistral_hf_5pillar_safety_receipt.json`, 400/400 HTTP 200) and committed 3,000-event policy ablation (`wc_3000_ablation_receipt.json`). |
| Lovable | Interactive Field Notes on Halo showcase and SHA-256 receipt explorer (https://warden-replay-lab.lovable.app, repo https://github.com/DevMortimer/warden-on-halo) covering all 14 tracks without sign-in. |

## What it builds on

- `https://github.com/whitecircle/halo`

## Limitations

- Strict pass regressed on `hierarchical_dag_acyclic` (8.89% to 2.22%) and fresh-999 `role_separation_of_duties` (26.67% to 3.33%), where recursive-CTE triggers and multi-role invariants remain hard.
- In-memory `sqlite3` verification (200k opcode cap) complements but does not replace staged rollouts and backups in production databases.
- One training run on 1x H200; seeds vary sampling rather than training initialization.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-06
