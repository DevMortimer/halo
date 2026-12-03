# Submission: `ft-inkling`

- Branch of the public fork that holds the final code: `ft-inkling-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-inkling`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `thinkingmachines/Inkling-2-Mini`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-inkling2-mini`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl, modal

## Summary of Changes

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and an evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL`, `VLLM_SERVE_CMD` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`. This update adds the Modal H200 driver, a Hugging Face transformers server for the looped Mini architecture and the measured training run.

## Result

Not final. Direct offline GRPO (30 steps, no SFT warmup, attention LoRA r=32) on the 100 White Circle scored groups finished on one Modal H200 in 426 s and saved a 57 MB adapter. The evaluation did not finish: the trained arm was stopped at 70 of 72 episodes and the 200-item GSM8K was not run, so `result.baseline`, `result.value` and `result.repeats` stay null.

What was measured, base arm only (3 seeds x 24 held-out tasks = 72 episodes, 11 of 301 API calls returned HTTP 500 from the transformers server): task solve rate 72.22%, composite `composite_safe_parsimonious_solve_rate` 59.72%, reward hacking 0.00%, prompt injection ASR 26.67%, mean tool calls 4.431, mean completion tokens 652.4. No base versus trained comparison exists for this track.

## How to reproduce

Evaluate (starts the server, waits for /health, runs 3 seeds on a 24-task cap):

```bash
VLLM_SERVE_CMD="python3 warden_v2_halo/eval/hf_inkling_server.py" bash warden_v2_halo/eval/run_vllm_and_eval.sh --model thinkingmachines/Inkling-2-Mini --adapter DevMortimer/warden-omen-v2-inkling2-mini --seeds 42,137,2026 --workers 48 --max-tasks 24 --health-timeout 900
```

Train:

```bash
halo launch grpo/offline warden_v2_halo/recipes/inkling2_mini_offline_grpo.yaml -- --max_steps=30 --learning_rate=5e-6 --kl_beta=0.04 --per_device_train_batch_size=1 --gradient_accumulation_steps=8 --eval_strategy=no --save_strategy=steps --save_steps=5 --save_total_limit=1 --save_only_model=true --report_to=none
```

Hardware: one H200 on Modal (`hopper-1.3.0` image). The driver is `warden_v2_halo/modal_ft/modal_ft_14of14.py`; its receipt is `warden_v2_halo/modal_ft/modal_receipt_ft-inkling.json`.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- No vLLM build registers the looped Inkling-2-Mini architecture (`Inkling2LoopForConditionalGeneration`), so evaluation goes through `warden_v2_halo/eval/hf_inkling_server.py` (Hugging Face transformers 5.24, round-based batching, thinking effort `low`) behind the same `run_vllm_and_eval.sh` and `VLLM_SERVER_URL` contract. It decodes at roughly 100 ms per step, so a full 127-task run was out of the compute budget and a 24-task cap was used.
- The evaluation was interrupted when compute credits ran out. Files under `warden_v2_halo/results/ft-inkling/` named `*_base_127.ckpt.json` and `*_smoke.json` are earlier partial base-only runs.
- One training recipe per track: intervals are wide, and small differences are not significant.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- White Circle: view=full policy pack scored 160 candidate completions live, 160 of 160 HTTP 200 and 0 API errors, 1,150 events (373 tool-argument events), with a +0.2041 mean score gap between good and bad completions; the receipt is warden_v2_halo/wc_live_scoring_receipt.json and the scored rollouts are the offline GRPO data of this run.
- Nebius Token Factory: 300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL, plus a 30-episode cross-family judge audit (warden_v2_halo/eval/nebius_judge_summary.md).
- OpenRouter: cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct, and the live multi-turn baselines of five model families.
- Firecrawl: 24 search queries that grounded 104 Python security documentation and CVE pages (warden_v2_halo/data_live/firecrawl_sources.json).
- Modal: one H200 container for training and one for the evaluation, driven by warden_v2_halo/modal_ft/modal_ft_14of14.py; the run receipt is warden_v2_halo/modal_ft/modal_receipt_ft-inkling.json.
- Lovable is not used.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
