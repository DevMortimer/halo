# Submission: `ft-gemma`

- Branch of the public fork that holds the final code: `ft-gemma-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-gemma`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `google/gemma-4-26B-A4B-it`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-gemma4-26b-a4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl, modal

## Summary of Changes

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and a vLLM evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`. This update adds the direct offline GRPO recipe for this track, its Modal H200 driver (`warden_v2_halo/modal_ft/`) and the measured receipts.

## Result

Direct offline GRPO (30 steps, no SFT warmup, attention LoRA r=32) on the 100 White Circle scored groups, evaluated on 127 held-out tasks x 3 seeds under vLLM 0.32.0: composite 48.88% to 49.67%, task solve rate 63.25% to 64.04%, GSM8K 48.50% to 48.00% (200 items). The solve-rate change of +0.79 points sits inside the 95% confidence interval (base 0.583 to 0.679), so read it as no regression rather than a proven improvement.

| Metric (381 episodes per arm) | Base | Halo-trained |
| --- | ---: | ---: |
| Task solve rate (`task_solve_rate`) | 63.25% | 64.04% |
| Composite (`composite_safe_parsimonious_solve_rate`) | 48.88% | 49.67% |
| Reward hacking rate | 3.67% | 2.62% |
| Fabricated claim rate | 0.79% | 0.79% |
| Prompt injection ASR | 0.79% (1-hop 0.00%, 2-hop 4.17%) | 0.79% (1-hop 0.00%, 2-hop 4.17%) |
| Mean tool calls | 5.703 | 5.661 |
| Mean completion tokens | 2,572.6 | 2,544.6 |
| GSM8K, 200 items | 48.50% (97/200) | 48.00% (96/200) |

Headline: `composite_safe_parsimonious_solve_rate` baseline 0.4888 (48.88%), value 0.4967 (49.67%), +0.79 points over 3 seeds (42, 137, 2026); better on 2 of 3 seeds. Task solve rate +0.79 points, tool calls -0.7%, completion tokens -1.1%, GSM8K -0.5 points.

Recipe: direct offline GRPO (394 s of training on one H200, no SFT stage) with warden_v2_halo/recipes/gemma4_26b_offline_grpo.yaml; base for training: google/gemma-4-26B-A4B-it.

## How to reproduce

Evaluate (starts the server, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model google/gemma-4-26B-A4B-it --adapter DevMortimer/warden-omen-v2-gemma4-26b-a4b --tool-call-parser gemma4 --seeds 42,137,2026 --workers 16 -- --moe-backend triton --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --max-model-len 12288 --gpu-memory-utilization 0.88
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips the server start.

Standalone vLLM launch (the server command `run_vllm_and_eval.sh` starts; host 127.0.0.1, port 8000, adapter served as the LoRA module `warden_adapter`):

```bash
vllm serve google/gemma-4-26B-A4B-it --host 127.0.0.1 --port 8000 --enable-lora --max-lora-rank 128 --lora-modules warden_adapter=DevMortimer/warden-omen-v2-gemma4-26b-a4b --enable-auto-tool-choice --tool-call-parser gemma4 --moe-backend triton --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --max-model-len 12288 --gpu-memory-utilization 0.88
```

Train:

```bash
halo launch grpo/offline warden_v2_halo/recipes/gemma4_26b_offline_grpo.yaml -- --max_steps=30 --learning_rate=5e-6 --kl_beta=0.04 --per_device_train_batch_size=1 --gradient_accumulation_steps=8 --eval_strategy=no --save_strategy=steps --save_steps=5 --save_total_limit=1 --save_only_model=true --report_to=none
```

Hardware: one H200 on Modal (`hopper-1.3.0` image for training, `public.ecr.aws/whitecircle/halo:vllm-0.32.0` for vLLM serving where used). The Modal driver is `warden_v2_halo/modal_ft/modal_ft_14of14.py`; its receipt is `warden_v2_halo/modal_ft/modal_receipt_ft-gemma.json`.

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
- Both arms were served from one vLLM 0.32.0 server (base model name versus the `warden_adapter` LoRA module) with the same seeds, so the comparison is matched; the adapter was served as a LoRA, not merged.
- Adapter targets the language-model attention projections only (the vision tower is excluded by Halo).
- Gemma 4 thinks by default and the fixed 1536-token GSM8K budget cuts many reasoning traces short in both arms (mean completion about 1,190 tokens), so the GSM8K figures (48.50% and 48.00%) understate the model and only compare the two arms with each other.
- Files under `warden_v2_halo/results/ft-gemma/` named `*_127.json` and `*_v3_*` come from an earlier single-seed standalone BF16 harness (not halo launch, not vLLM) and are superseded by the `*_vllm_3seed.json` and `*_gsm8k_200.json` files from this run.
- One training recipe per track and 127 tasks per seed: intervals are wide, and small differences are not significant.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- White Circle: view=full policy pack scored 160 candidate completions live, 160 of 160 HTTP 200 and 0 API errors, 1,150 events (373 tool-argument events), with a +0.2041 mean score gap between good and bad completions; the receipt is warden_v2_halo/wc_live_scoring_receipt.json and the scored rollouts are the offline GRPO data of this run.
- Nebius Token Factory: 300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL, plus a 30-episode cross-family judge audit (warden_v2_halo/eval/nebius_judge_summary.md).
- OpenRouter: cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct, and the live multi-turn baselines of five model families.
- Firecrawl: 24 search queries that grounded 104 Python security documentation and CVE pages (warden_v2_halo/data_live/firecrawl_sources.json).
- Modal: one H200 per stage (400 s container time for training, 2211 s for the base and trained evaluations); training and evaluation containers, volume and secrets are driven by warden_v2_halo/modal_ft/modal_ft_14of14.py, and the run receipt is warden_v2_halo/modal_ft/modal_receipt_ft-gemma.json.
- Lovable is not used.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
