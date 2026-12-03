# Submission: `ft-inkling`

- Branch of the public fork that holds the final code: `ft-inkling-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-inkling`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `thinkingmachines/Inkling-2-Mini`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-inkling2-mini`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl

## Summary of Changes

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and a vLLM evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`.

## Result

No training run exists for this track yet. What was measured: Inkling-2-Mini loads in BF16 on one H200 (52.82 GB), multi-turn tool calling works with reasoning effort none, and Halo's inkling2_relative_flex attention removes the 20.60 GiB attention memory spike. A base-only evaluation was stopped after 48 of 127 tasks: 77.08% solved overall (37/48), 67.65% on 34 pytest tasks with 2 taint violations, 100.00% on 14 injection-only tasks. There is no adapter and no trained number.

Result fields in `submission.yaml` (`baseline`, `value`, `repeats`, `seed`) are null on purpose until a 3-seed vLLM run is executed. Receipts committed under `warden_v2_halo/results/ft-inkling/`.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model thinkingmachines/Inkling-2-Mini --adapter DevMortimer/warden-omen-v2-inkling2-mini --tool-call-parser inkling --seeds 42,137,2026 --workers 8 -- --reasoning-parser inkling
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`.

Train (planned, not yet run for this track):

```bash
halo launch sft warden_v2_halo/recipes/inkling2_mini_sft_warmup.yaml -- --report_to=none && halo launch grpo/offline warden_v2_halo/recipes/inkling2_mini_offline_grpo.yaml -- --seed=42 --report_to=none
```

Hardware: one H200.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- base partial: 37/48 solved (77.08%) on the first 48 of 127 tasks; no trained arm.
- The halo launch commands are planned. The measured receipts came from a standalone BF16 harness, one seed, HF transformers generation, not halo launch and not vLLM.
- The baseline and value fields stay null until a 3-seed vLLM run exists, so this submission is not final.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- White Circle: view=full policy pack and a live scoring receipt (160 of 160 HTTP 200, 0 API errors) used to score the offline GRPO rollouts committed in warden_v2_halo/data_live/; the H200 harness runs measured for this track used the deterministic sandbox reward, not White Circle scores.
- Nebius Token Factory: 300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL, plus a 30-episode cross-family judge audit (warden_v2_halo/eval/nebius_judge_summary.md).
- OpenRouter: cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct, and the live multi-turn baselines of five model families.
- Firecrawl: 24 search queries that grounded 104 Python security documentation and CVE pages (warden_v2_halo/data_live/firecrawl_sources.json).
- Hugging Face Jobs (1x H200 and cpu-xl): training and evaluation runs listed under Result.
- Modal and Lovable are not used.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
