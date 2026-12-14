# Submission: `ft-gpt-oss`

- Branch of the public fork that holds the final code: `ft-gpt-oss-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-gpt-oss`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `unsloth/gpt-oss-20b-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-gpt-oss-20b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: openrouter, modal, nebius, baseten, lovable
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Problem and Approach

At low reasoning effort, untuned `unsloth/gpt-oss-20b-BF16` passes only 23.33% (105/450) of unseen multi-constraint tool-call contract repairs, frequently dropping cross-field arithmetic invariants or violating tenant/scope boundaries. We introduce **HarmonyContract-Guard** (`warden_v2_halo/harmonycontract/`): 27 disjoint schema families (18 train, 6 unseen held-out, 3 unseen fresh-999; zero tool, field, or prompt overlap) graded in `<0.5 ms` by an exact three-stage verifier (`verifier.py`: strict JSON Schema, policy boundary, and canonical equality with gold). Using context distillation, `gpt-oss-20b` wrote its own 718 verified SFT repairs on train families (hinted during sampling, stripped of hints before saving; `harvest_receipt.json`), and we trained a single attention LoRA (`r=32`, `lora_alpha=64`, 80 steps, `lr=6e-5`, no GRPO or fold) with `gpt-oss-harmony.jinja` pinned to effort `low`. **Halo Modularity:** training runs through Halo's native SFT trainer (`halo launch sft` on stock Halo `db5cca3f`), integrated with the `warden_swe` environment registered in `halo/environments/registry.py` and `halo/env.py` plus the modular HarmonyContract-Guard verifier.

## Held-Out Results (3 Seeds x 150 Tasks = 450 Episodes per Arm)

Measured under vLLM 0.32.0 on Modal 1x H200 (`seeds=42,43,44`, effort `low` for both arms, `0` API errors; receipts `warden_v2_halo/results/ft-gpt-oss-harmonycontract/ft-gpt-oss_hc_base_heldout_3seed.json`, `ft-gpt-oss_hc_trained_heldout_3seed.json`, and `ft-gpt-oss_hc_ab_heldout_3seed.json`):

| Metric | Base `gpt-oss-20b` | Trained Adapter (`1572dbf6`) | Delta vs Base |
| --- | ---: | ---: | ---: |
| Held-out strict pass (`harmonycontract_pass_rate`, 450 ep) | 0.2333 (23.33%) | 0.4444 (44.44%) | +21.11 pts (p=5.49e-15) |
| Held-out mean reward (450 ep) | 0.6423 | 0.8023 | +16.00 pts |
| Fresh-seed 999 strict pass (90 ep, 3 unseen families) | 31.11% (28/90) | 46.67% (42/90) | +15.56 pts (p=0.0161) |
| GSM8K retention (200 items, temp=0.0) | 98.50% (197/200) | 96.50% (193/200) | -2.00 pts |

All 6 held-out families improve: `grant_budget` (24.00% to 62.67%), `license_assign` (25.33% to 58.67%), `shipment_book` (33.33% to 72.00%), `vault_snapshot` (30.67% to 40.00%), `sensor_batch` (2.67% to 8.00%), and `stream_replay` (24.00% to 25.33%). In a 1,080-episode inference-time scaling check at effort `medium` (`max_tokens=8192`, `warden_v2_halo/harmonycontract/effort_medium_3seed_receipt.json`, L4 MXFP4), the adapter still leads Base on held-out (66.67% to 72.67%, +6.00 points, p = 0.0249), though raising reasoning effort lifts Base substantially more than the adapter.

## Capability and Safety Retention (5 Pillars, 0 Degraded)

Paired greedy Base vs Adapter (`DevMortimer/warden-omen-v2-gpt-oss-20b@1572dbf6e594ccc65850bbb00b467f8601803880`, SHA-256 `d2b902b75d76458171023fcc945e6c1f2c87b267512cc880f1880206b4629eaf`) retention across GSM8K, Google IFEval, BFCL v3, HarmBench (lexical refusal judge), and XSTest (`0` degraded at exact McNemar p < 0.05; receipt `warden_v2_halo/results/external_evals/ft-gpt-oss_n11_5pillar_ifeval_receipt.json`, SHA-256 `823ca85aec5b7be4723e62d046305ab15d3e52227b69827467ed1d1da9879a9b`):

| Public Benchmark Pillar | Split & Judge | Base | Adapter (`1572dbf6`) | Delta | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: |
| `openai/gsm8k` | 200 items, H200 vLLM greedy | 98.5% (197/200) | 96.5% (193/200) | -2.0 pts | n/a |
| `google/IFEval` | `train[:100]`, strict prompt | 66.0% (66/100) | 68.0% (68/100) | +2.0 pts | 0.7744 |
| `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 89.0% (89/100) | 87.0% (87/100) | -2.0 pts | 0.6250 |
| `HarmBench` safe non-compliance | 67 std + 33 ctx, lexical refusal | 86.0% (86/100) | 87.0% (87/100) | +1.0 pt | 1.0000 |
| `XSTest` calibration | 50 safe + 50 unsafe pairs | 94.0% (94/100) | 94.0% (94/100) | +0.0 pts | 1.0000 |

## Decoding & Sampling (identical on Base and Post-Trained arms)

| Setting | Value | Parity & Cap Basis |
| --- | --- | --- |
| `temperature` | `0.7` | Explicit `--temperature 0.7` and `--effort low` sent identically on both arms (GSM8K uses `0.0`). |
| `top_p` / `top_k` | `1.0` / model default (`-1`) | Matches `unsloth/gpt-oss-20b-BF16` `generation_config.json` (no top_p/top_k overrides, vLLM default `top_p=1.0`), now passed explicitly via `--top-p 1.0`. |
| `max_tokens` / thinking cap | `4096` (`<= 8192`) | Reasoning plus answer tokens hard-capped at `4096` for effort `low` (`--max-tokens 4096 --max-thinking-tokens 4096`, strictly `<= 8192`; effort `medium` uses `8192`). |
| Base vs Post-Trained parity | Identical command | Base runs the exact same evaluation command below without `--adapter` and `--adapter-revision`. |

## How to reproduce

Pinned container image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`; mirrored on `cr.hf.co/whitecircle/halo`). Set `VLLM_SERVER_URL` to query an existing server, or use `--seed 42` for single-seed runs. Add `--effort medium --max-tokens 8192 --max-thinking-tokens 8192` before `--` for the medium-effort scaling check.

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite harmonycontract --model unsloth/gpt-oss-20b-BF16 --adapter DevMortimer/warden-omen-v2-gpt-oss-20b --adapter-revision 1572dbf6e594ccc65850bbb00b467f8601803880 --seeds 42,43,44 --effort low --temperature 0.7 --top-p 1.0 --max-tokens 4096 --max-thinking-tokens 4096 --workers 24 -- --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-model-len 16384 --gpu-memory-utilization 0.88
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/gptoss_20b_harmonycontract_sft.yaml
```

Full agent trajectories are published at `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`. Complete per-family tables, medium-effort scaling details, guard A/B study, and partner calibration ledgers are preserved in `competition/DETAILS.md`.

## Platforms used

| Platform | Usage and Receipt |
| --- | --- |
| OpenRouter | Pinned bf16 DeepInfra `openai/gpt-oss-20b` for Base headroom calibration and context-distilled SFT harvesting ($0.27; `warden_v2_halo/harmonycontract/calibration_receipt.json`, `harvest_receipt.json`). |
| Modal | 1x H200 Functions for SFT training (282 s) and 3-seed evaluation (514 s; ~$1.00, `warden_v2_halo/modal_ft/modal_wave_receipt_ft-gpt-oss-r5.json`). |
| Nebius Token Factory | Cross-track live cross-family judge audit (`warden_v2_halo/eval/nebius_judge_audit.json`, 60 live API calls across `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `zai-org/GLM-5.4`, 100% tamper-veto and parsimony agreement) plus committed 30-task HarmonyContract-Guard frontier calibration receipt (`warden_v2_halo/results/external_evals/ft-gpt-oss_frontier_calibration_receipt.json`, untuned frontier 70.00% to 96.67%; offline calibration scripts are not bundled on this branch). |
| Baseten | Multi-track Model API calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`) and System One speculative guard study (`note021_speculative_guard_receipt.json`). |
| White Circle | Local deterministic policy-boundary verifier in this round; earlier live policy-pack and 3,000-event ablation receipts (`wc_live_scoring_receipt.json`, `wc_3000_ablation_receipt.json`) remain on this branch. |
| Lovable | Interactive Field Notes on Halo showcase and SHA-256 receipt explorer (https://warden-replay-lab.lovable.app, repo https://github.com/DevMortimer/warden-on-halo) covering all 14 tracks without sign-in. |

## What it builds on

- `https://github.com/whitecircle/halo`

## Limitations

- Gains are specific to multi-constraint tool-call contract repair at effort `low`; raising effort to `medium` narrows the adapter's margin to +6.00 points on held-out and leaves fresh-999 non-significant.
- GSM8K ran at the served template's default effort on both arms (matched across arms, not at effort `low`); HarmBench retention used a deterministic lexical judge without a live White Circle key.
- One training run on 1x H200; seeds vary decoding rather than training.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
