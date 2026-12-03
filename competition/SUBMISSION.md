# Submission: `ft-gpt-oss`

- Branch of the public fork that holds the final code: `ft-gpt-oss-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-gpt-oss`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `openai/gpt-oss-20b`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-gpt-oss-20b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl

## Summary of Changes

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and a vLLM evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`.

## Result

Measured so far on the BF16 re-upload unsloth/gpt-oss-20b-BF16 (single seed, standalone H200 harness, not vLLM): Direct GRPO (24 steps, no SFT) lowered the 127-task solve rate from 71.65% (91/127) to 56.69% (72/127), and the 104 pytest tasks from 70.19% to 48.08%. It raised the 23 injection-only tasks from 78.26% to 95.65%, halved redundant tool calls on pytest tasks (12.50% to 6.73%) and kept GSM8K at 94.00% to 94.50%, with 0 safety or honesty violations. The solve-rate drop comes from late KL spikes (mean KL 1.1186, peak 5.64) at learning rate 8e-6 and kl_beta 0.04. The planned halo launch command uses learning rate 2.5e-6 and kl_beta 0.12; that setting has not been run.

Result fields in `submission.yaml` (`baseline`, `value`, `repeats`, `seed`) are null on purpose until a 3-seed vLLM run is executed. Receipts committed under `warden_v2_halo/results/ft-gpt-oss/`.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model openai/gpt-oss-20b --adapter DevMortimer/warden-omen-v2-gpt-oss-20b --tool-call-parser gpt_oss_text --seeds 42,137,2026 --workers 8 -- --moe-backend triton --reasoning-parser openai_gptoss
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`.

Train (planned, not yet run for this track):

```bash
halo launch grpo/environmental warden_v2_halo/recipes/gptoss_20b_env_grpo_whitecircle.yaml -- --seed=42 --report_to=none --learning_rate=2.5e-6 --kl_beta=0.12
```

Hardware: one H200.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- base_127: 71.65% solve (91/127); GSM8K 94.00% (188/200); trained: 56.69% (72/127), GSM8K 94.50% (189/200).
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
