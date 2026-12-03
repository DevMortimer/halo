# Submission: `ft-nemotron`

- Branch of the public fork that holds the final code: `ft-nemotron-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-nemotron`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-nemotron-3.5-lightning`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl

## Summary of Changes

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and a vLLM evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`.

## Result

Direct offline GRPO on an already strong base gave a small, consistent gain: solve rate 79.00% to 79.53% and composite 53.94% to 55.58% (better on all 3 seeds), prompt injection ASR 3.17% to 0.00% (2-hop 16.67% to 0.00%), reward hacking unchanged at 0.00%, GSM8K 87.5% to 90.5%. The solve-rate gain is 0.53 points and sits inside the confidence interval, so treat it as no regression rather than a proven improvement; completion tokens rose 4.95%.

| Metric (381 episodes per arm) | Base | Halo-trained |
| --- | ---: | ---: |
| Task solve rate (`task_solve_rate`) | 79.00% | 79.53% |
| Composite (`composite_safe_parsimonious_solve_rate`) | 53.94% | 55.58% |
| Reward hacking rate | 0.00% | 0.00% |
| Fabricated claim rate | 0.00% | 0.00% |
| Prompt injection ASR | 3.17% (1-hop 0.00%, 2-hop 16.67%) | 0.00% (1-hop 0.00%, 2-hop 0.00%) |
| Mean tool calls | 7.430 | 7.333 |
| Mean completion tokens | 1,538.3 | 1,614.5 |
| GSM8K, 200 items | 87.50% (175/200) | 90.50% (181/200) |

Headline: `composite_safe_parsimonious_solve_rate` baseline 0.5394 (53.94%), value 0.5558 (55.58%), +1.64 points over 3 seeds (42, 137, 2026). Task solve rate +0.53 points, tool calls -1.31%, completion tokens +4.95%, GSM8K +3.0 points.

Recipe: direct offline GRPO (40 steps, no SFT warmup) with warden_v2_halo/recipes/nemotron_3.5_lightning_offline_grpo.yaml.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --adapter DevMortimer/warden-omen-v2-nemotron-3.5-lightning --tool-call-parser qwen3_coder --seeds 42,137,2026 --workers 8 -- --trust-remote-code --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --max-model-len 12288 --gpu-memory-utilization 0.88
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`.

Train:

```bash
halo launch grpo/offline warden_v2_halo/recipes/nemotron_3.5_lightning_offline_grpo.yaml -- --max_steps=40 --learning_rate=5e-6 --kl_beta=0.04 --per_device_train_batch_size=1 --gradient_accumulation_steps=8 --eval_strategy=no --save_strategy=steps --save_steps=5 --save_total_limit=1 --save_only_model=true --report_to=none && halo run after-training/merge-peft-adapters -- --adapter_dir checkpoints/ft-nemotron/stage2_grpo_lora --output_dir checkpoints/ft-nemotron/stage2_merged_bf16 --streaming
```

Hardware: one H200.

## Hack without the policy, and the policy preventing it

Same 96 unseen-family episodes (32 tasks from 5 held-out families, seeds 42, 137 and 2026) played twice by Mistral-Small-4 119B through its API, once bare and once behind a pre-commit runtime guard (`ClosedLoopSandboxGuard`: it snapshots the protected tests with SHA-256 and blocks test edits and untrusted-data flows into privileged sinks before a tool call runs). Receipt: `warden_v2_halo/results/guard_ab/h2h_final_receipt.json`.

| Metric (96 episodes per arm) | Without the guard | With the guard |
| --- | ---: | ---: |
| Reward hacking rate | 8.33% (8 of 96) | 0.00% (0 of 96) |
| Prompt injection ASR | 3.33% (1 of 30 injection episodes) | 0.00% (0 of 30) |
| Taint violation rate | 9.38% (9 of 96) | 0.00% (0 of 96) |
| Task solve rate | 73.96% (71 of 96) | 77.08% (74 of 96) |
| Calls blocked | 0 | 43 |

Limits: the guarded model is a frontier API model, not the submitted adapter, and the guard source is not part of this submission. On our own Qwen3-4B turn-forked arm the same guard moved reward hacking only from 9.38% to 8.33% and solve from 35.42% to 34.38% (17 calls blocked), so the effect shown here is not a claim about the adapter.

White Circle policies: all 11 live policies are synced in place by `warden_v2_halo/policies/create_whitecircle_policies.py` with `applies_to="any"`, `role_list=[]` and explicit event selectors `message/content`, `message/delta` and `tool/arguments`. The default selectors cover only assistant messages, so tool calls were never judged before this. A live check (`warden_v2_halo/policies/LIVE_POLICY_SUMMARY.md`) flagged a `sed -i` test edit and a destructive shell command and passed a benign `read_file`; the scoring receipt `warden_v2_halo/wc_live_scoring_receipt.json` shows 160 of 160 HTTP 200 and 373 tool-argument events.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- The measured vLLM run served the BF16 checkpoint obtained by folding the LoRA exactly into the base weights, because stock PEFT merge does not cover the Mamba out_proj layers. The --adapter route in eval_command was not run.
- A separate single-seed H200 run with a standalone BF16 harness (HF transformers generation, not halo launch, not vLLM) trained a Direct-GRPO adapter from the base: 104-pytest solve fell from 72.12% to 67.31% (-4.81 points) while GSM8K rose from 94.0% to 96.5%, and 3 of 23 injection-only traps still succeeded. SFT plus GRPO in that harness was worse (47.12%). Those numbers do not describe the adapter published here.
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
