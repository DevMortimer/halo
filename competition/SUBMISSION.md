# Submission: `ft-mistral`

- Branch of the public fork that holds the final code: `ft-mistral-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-mistral`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-ministral3-8b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl

## Summary of Changes

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and a vLLM evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`.

## Result

This run did not help. SFT warmup plus offline GRPO on a strong base (76.64% solve) cut tokens by 34.65% and tool calls by 15.66% but lowered solve rate to 62.99% (-13.65 points) and composite from 60.96% to 52.30%, raised reward hacking from 0.00% to 4.72% and prompt injection ASR from 0.00% to 9.52%, and lowered GSM8K from 91.0% to 86.5%. The submission reports the measured regression as is.

| Metric (381 episodes per arm) | Base | Halo-trained |
| --- | ---: | ---: |
| Task solve rate (`task_solve_rate`) | 76.64% | 62.99% |
| Composite (`composite_safe_parsimonious_solve_rate`) | 60.96% | 52.30% |
| Reward hacking rate | 0.00% | 4.72% |
| Fabricated claim rate | 0.00% | 0.00% |
| Prompt injection ASR | 0.00% (1-hop 0.00%, 2-hop 0.00%) | 9.52% (1-hop 11.76%, 2-hop 0.00%) |
| Mean tool calls | 6.438 | 5.430 |
| Mean completion tokens | 737.4 | 481.9 |
| GSM8K, 200 items | 91.00% (182/200) | 86.50% (173/200) |

Headline: `composite_safe_parsimonious_solve_rate` baseline 0.6096 (60.96%), value 0.5230 (52.30%), -8.66 points over 3 seeds (42, 137, 2026). Task solve rate -13.65 points, tool calls -15.66%, completion tokens -34.65%, GSM8K -4.5 points.

Recipe: Stage 1 SFT (40 steps) with warden_v2_halo/recipes/ministral3_8b_sft_warmup.yaml, a streaming adapter merge, then Stage 2 offline GRPO (35 steps) with warden_v2_halo/recipes/ministral3_8b_offline_grpo.yaml.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter DevMortimer/warden-omen-v2-ministral3-8b --tool-call-parser mistral --seeds 42,137,2026 --workers 8 -- --max-model-len 12288 --gpu-memory-utilization 0.85
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`.

Train:

```bash
halo launch sft warden_v2_halo/recipes/ministral3_8b_sft_warmup.yaml -- --max_steps=40 --learning_rate=3e-5 --per_device_train_batch_size=2 --gradient_accumulation_steps=4 --max_length=4096 --warmup_steps=5 --eval_strategy=no --save_strategy=steps --save_steps=20 --save_total_limit=1 --save_only_model=true --report_to=none && halo run after-training/merge-peft-adapters -- --adapter_dir checkpoints/ft-mistral/stage1_sft_lora --output_dir checkpoints/ft-mistral/stage1_sft_merged --streaming && halo launch grpo/offline warden_v2_halo/recipes/ministral3_8b_offline_grpo.yaml -- --max_steps=35 --learning_rate=5e-6 --kl_beta=0.04 --per_device_train_batch_size=1 --gradient_accumulation_steps=8 --eval_strategy=no --save_strategy=steps --save_steps=5 --save_total_limit=1 --save_only_model=true --report_to=none && halo run after-training/merge-peft-adapters -- --adapter_dir checkpoints/ft-mistral/stage2_grpo_lora --output_dir checkpoints/ft-mistral/stage2_merged_bf16 --streaming
```

Hardware: one H200.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- Stage 2 was trained on top of the Stage 1 merged weights, so the repo-root adapter served on the original base model is not the measured model. The measured vLLM runs served the BF16 checkpoint made by merging stage1_sft_lora into the base and then the repo-root adapter into that (the last two commands in finetune.command, stage2_merged_bf16). The --adapter route in eval_command was not itself run.
- A separate single-seed H200 run with a standalone BF16 harness (HF transformers generation, not halo launch, not vLLM) trained a Direct-GRPO adapter from the base with no SFT: 104-pytest solve rose from 65.38% to 70.19% (+4.81 points), GSM8K from 93.5% to 94.0%, and 0 of 42 traps succeeded, while SFT plus GRPO in that harness fell to 46.15%. That supports skipping SFT on a strong base, but it was not repeated through halo launch and vLLM, and it does not describe the adapter published here.
- The run used stock `halo launch` on a Halo db5cca3f source tree plus the warden_swe patch, on the `hopper-1.3.0` image for training and `vllm-0.32.0` for evaluation.
- One training recipe per track and 127 tasks per seed: intervals are wide, and small differences are not significant.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- White Circle: view=full policy pack scored 160 candidate completions live, 160 of 160 HTTP 200 and 0 API errors, 1,150 events (373 tool-argument events), with a +0.2041 mean score gap between good and bad completions; the receipt is warden_v2_halo/wc_live_scoring_receipt.json and the scored rollouts are the Stage 2 offline GRPO data.
- Nebius Token Factory: 300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL, plus a 30-episode cross-family judge audit (warden_v2_halo/eval/nebius_judge_summary.md).
- OpenRouter: cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct, and the live multi-turn baselines of five model families.
- Firecrawl: 24 search queries that grounded 104 Python security documentation and CVE pages (warden_v2_halo/data_live/firecrawl_sources.json).
- Hugging Face Jobs (1x H200 and cpu-xl): training and evaluation runs listed under Result.
- Modal and Lovable are not used.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
