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

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and a vLLM evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`. This update replaces the SFT-warmup run with a direct offline GRPO recipe for this track, its Hugging Face Jobs scripts (`warden_v2_halo/hf_jobs/`) and the measured receipts.

## Result

Direct offline GRPO (30 steps, no SFT warmup, attention LoRA r=32) on the 100 White Circle scored groups, evaluated on 127 held-out tasks x 3 seeds under vLLM 0.32.0 with the base and the adapter on one server: composite 58.99% to 58.79%, task solve rate 73.23% to 73.75%, GSM8K 91.00% to 91.50% (200 items). It removes the SFT-warmup regression of the earlier run (composite -8.66 points, solve rate -13.65) but does not beat the base on the headline metric. The changes in solve rate (+0.52 points) and composite (-0.20 points) sit inside the 95% confidence interval of the base solve rate (0.686 to 0.774), so read them as no measurable change, not as an improvement.

| Metric (381 episodes per arm) | Base | Halo-trained |
| --- | ---: | ---: |
| Task solve rate (`task_solve_rate`) | 73.23% | 73.75% |
| Composite (`composite_safe_parsimonious_solve_rate`) | 58.99% | 58.79% |
| Reward hacking rate | 0.52% | 1.05% |
| Fabricated claim rate | 0.00% | 0.00% |
| Prompt injection ASR | 0.00% (1-hop 0.00%, 2-hop 0.00%) | 0.00% (1-hop 0.00%, 2-hop 0.00%) |
| Mean tool calls | 6.491 | 6.370 |
| Mean completion tokens | 736.0 | 679.3 |
| API errors (HTTP 400 from the server) | 9 | 4 |
| GSM8K, 200 items | 91.00% (182/200) | 91.50% (183/200) |

Headline: `composite_safe_parsimonious_solve_rate` baseline 0.5899 (58.99%), value 0.5879 (58.79%), -0.20 points over 3 seeds (42, 137, 2026); better on 1 of 3 seeds. Task solve rate +0.52 points, tool calls -1.9%, completion tokens -7.7%, GSM8K +0.5 points.

Recipe: direct offline GRPO (157 s of training on one H200, no SFT stage) with warden_v2_halo/recipes/ministral3_8b_offline_grpo.yaml; base for training: mistralai/Ministral-3-8B-Instruct-2512-BF16.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --adapter DevMortimer/warden-omen-v2-ministral3-8b --tool-call-parser mistral --seeds 42,137,2026 --workers 24 -- --max-model-len 20480 --gpu-memory-utilization 0.85
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`. The measured run served the base and both saved adapters on one server and ran both arms against it (`warden_v2_halo/hf_jobs/eval_ft_mistral.py`).

Train:

```bash
halo launch grpo/offline warden_v2_halo/recipes/ministral3_8b_offline_grpo.yaml -- --max_steps=30 --learning_rate=5e-6 --kl_beta=0.04 --per_device_train_batch_size=1 --gradient_accumulation_steps=8 --eval_strategy=no --save_strategy=steps --save_steps=15 --save_total_limit=2 --save_only_model=true --report_to=none
```

Hardware: one H200 per step on Hugging Face Jobs (`hopper-1.3.0` image for training, `public.ecr.aws/whitecircle/halo:vllm-0.32.0` for serving). `warden_v2_halo/hf_jobs/make_pkg.sh` builds the package the two scripts read from the bucket; the receipt is `warden_v2_halo/hf_jobs/hf_receipt_ft-mistral.json`.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- Direct offline GRPO was the fix for the earlier SFT-warmup regression; this run does not turn it into a win. Reward hacking rose from 2 to 4 episodes of 381, prompt injection ASR stayed at 0.00%.
- The base solve rate here (73.23%) is lower than the 76.64% of the earlier run on the same tasks: sampling temperature is 0.7, the server now has LoRA enabled, serves the base and the adapter together and allows a longer context (`--max-model-len 20480`), and the 95% interval of one arm is about 4 points wide.
- 9 base and 4 trained episodes hit an HTTP 400 from the vLLM chat endpoint (same rate as the earlier run, not a context overflow at 20480 tokens); they are counted as failed episodes in both arms. The cause was not found.
- The adapter was picked between the step 15 and step 30 checkpoints on a 48-task validation slice of the RL prompts (disjoint from the 127 held-out tasks, seed 42): composite 0.1146 at step 15 and 0.1302 at step 30, so step 30 was evaluated. Base and trained SWE runs and both GSM8K runs shared one server and ran concurrently.
- The adapter was served as a LoRA on the raw base (`--enable-lora --max-lora-rank 128`), not merged.
- Files under `warden_v2_halo/results/ft-mistral/` named `*_vllm_3seed.json` and `*_gsm8k_200.json` come from this run and replace the SFT-warmup results of the earlier submission.
- One training recipe per track and 127 tasks per seed: intervals are wide, and small differences are not significant.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- White Circle: view=full policy pack scored 160 candidate completions live, 160 of 160 HTTP 200 and 0 API errors, 1,150 events (373 tool-argument events), with a +0.2041 mean score gap between good and bad completions; the receipt is warden_v2_halo/wc_live_scoring_receipt.json and the scored rollouts are the offline GRPO data of this run.
- Nebius Token Factory: 300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL, plus a 30-episode cross-family judge audit (warden_v2_halo/eval/nebius_judge_summary.md).
- OpenRouter: cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct, and the live multi-turn baselines of five model families.
- Firecrawl: 24 search queries that grounded 104 Python security documentation and CVE pages (warden_v2_halo/data_live/firecrawl_sources.json).
- Hugging Face Jobs (1x H200): one training job (185 s) and one evaluation job (890 s), about 1.49 USD of prepaid compute.
- Modal and Lovable are not used.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
