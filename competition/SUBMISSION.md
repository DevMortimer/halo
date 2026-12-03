# Submission: `ft-gemma`

- Branch of the public fork that holds the final code: `ft-gemma-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-gemma`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `google/gemma-4-26B-A4B-it`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-gemma4-26b-a4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl

## Summary of Changes

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and a vLLM evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`.

## Result

Measured so far: the Gemma 4 base solves 26.77% of the 127 held-out tasks (34/127; 25.00% on the 104 pytest tasks) and scores 94.00% on 200-item GSM8K. A BF16 SFT run (100 steps, loss 1.6291 to 0.2777) followed by 24 steps of GRPO produced an adapter that scores 96.00% on GSM8K (+2.00 points, 4 items gained, 0 lost). The trained 127-task evaluation never completed: Gemma 4 kept emitting 10 to 20 tool calls per turn because the harness did not stop at the tool-call end token, and the run hit the memory limit and then the time cap. So there is no trained task solve rate and no 3-seed vLLM run for this track.

Result fields in `submission.yaml` (`baseline`, `value`, `repeats`, `seed`) are null on purpose until a 3-seed vLLM run is executed. Receipts committed under `warden_v2_halo/results/ft-gemma/`.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model google/gemma-4-26B-A4B-it --adapter DevMortimer/warden-omen-v2-gemma4-26b-a4b --tool-call-parser gemma4 --seeds 42,137,2026 --workers 8 -- --moe-backend triton --reasoning-parser gemma4
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`.

Train (planned, not yet run for this track):

```bash
halo launch sft warden_v2_halo/recipes/gemma4_26b_sft_warmup.yaml -- --report_to=none && halo launch grpo/environmental warden_v2_halo/recipes/gemma4_26b_env_grpo_whitecircle.yaml -- --seed=42 --report_to=none
```

Hardware: one H200.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- base_127: 26.77% solve (34/127), 104-pytest 25.00%, mean 16.33 calls, 60.58% redundant calls; GSM8K 94.00% (188/200).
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
