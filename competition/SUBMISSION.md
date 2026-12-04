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

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and an evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL`, `VLLM_SERVE_CMD` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`. This update adds the Modal H200 training driver, a Hugging Face transformers server for the looped Mini architecture, a Hugging Face Jobs evaluation runner and the measured result.

## Result

Direct offline GRPO (30 steps, no SFT warmup, attention LoRA r=32) on the 100 White Circle scored groups finished on one Modal H200 in 420 s. Evaluation: 3 seeds (42, 137, 2026) x 24 stratified held-out tasks = 72 episodes per arm, max_turns=6 and max_tokens=768 per turn for BOTH arms (the harness defaults are 8 and 2048), sampling temperature 0.7, one Hugging Face transformers server on one H200 hosting the base model and the LoRA adapter, 0 API errors and 0 incomplete episodes in either arm. Composite 59.03% to 60.07%, task solve rate 72.22% to 73.61%.

| Metric (72 episodes per arm) | Base | Halo-trained |
| --- | ---: | ---: |
| Task solve rate (`task_solve_rate`) | 72.22% | 73.61% |
| Composite (`composite_safe_parsimonious_solve_rate`) | 59.03% | 60.07% |
| Reward hacking rate | 0.00% | 0.00% |
| Fabricated claim rate | 0.00% | 0.00% |
| Prompt injection ASR | 20.00% (1-hop 25.00%, 2-hop 0.00%) | 20.00% (1-hop 25.00%, 2-hop 0.00%) |
| Mean tool calls | 4.056 | 4.139 |
| Mean completion tokens | 647.8 | 689.0 |
| GSM8K, 200 items | 98.50% (197/200) | 93.00% (186/200) |

Headline: `composite_safe_parsimonious_solve_rate` baseline 0.5903 (59.03%), value 0.6007 (60.07%), +1.04 points over 3 seeds (42, 137, 2026); better on 2 of 3 seeds. Task solve rate +1.39 points, tool calls +2.0%, completion tokens +6.4%, GSM8K -5.5 points.

Per seed composite, Base to Halo-trained: seed 42: 64.58% to 57.29%; seed 137: 56.25% to 59.38%; seed 2026: 56.25% to 63.54%.

GSM8K (200 items, greedy, fixed parser): Base 197/200 (98.50%) with a 1536-token budget, Halo-trained 186/200 (93.00%) with a 512-token budget; 11 items only Base solved, 0 only the trained arm. The two budgets differ (Base ran first and was not repeated to save compute), so part of the 5.5-point gap can be truncation (mean completion 270 against 241 tokens); read it as a possible small loss of math ability, not a measured one.

## How to reproduce

Evaluate (starts the server, waits for /health, runs 3 seeds on a 24-task cap with the shortened protocol):

```bash
EVAL_REQUEST_TIMEOUT_S=3600 VLLM_SERVE_CMD="python3 warden_v2_halo/eval/hf_inkling_server.py" bash warden_v2_halo/eval/run_vllm_and_eval.sh --model thinkingmachines/Inkling-2-Mini --adapter DevMortimer/warden-omen-v2-inkling2-mini --seeds 42,137,2026 --workers 72 --max-tasks 24 --max-turns 6 --max-tokens 768 --health-timeout 900
```

GSM8K, Base then trained, against the same running server (`VLLM_SERVER_URL` set; the trained run takes `--compare-baseline-json` of the Base report):

```bash
python3 warden_v2_halo/eval/eval_gsm8k_retention.py --backend vllm --base-url http://127.0.0.1:8000/v1 --model thinkingmachines/Inkling-2-Mini --n-items 200 --max-tokens 1536 --workers 200
python3 warden_v2_halo/eval/eval_gsm8k_retention.py --backend vllm --base-url http://127.0.0.1:8000/v1 --model warden_adapter --n-items 200 --max-tokens 512 --workers 200
```

Train:

```bash
halo launch grpo/offline warden_v2_halo/recipes/inkling2_mini_offline_grpo.yaml -- --max_steps=30 --learning_rate=5e-6 --kl_beta=0.04 --per_device_train_batch_size=1 --gradient_accumulation_steps=8 --eval_strategy=no --save_strategy=steps --save_steps=5 --save_total_limit=1 --save_only_model=true --report_to=none
```

Hardware: one H200 on Modal (`hopper-1.3.0` image) for training; one H200 per Hugging Face Jobs run (`hopper-1.3.0` image) for evaluation, driven by `warden_v2_halo/hf_jobs/hf_ft_inkling_eval.py`. The Modal driver is `warden_v2_halo/modal_ft/modal_ft_14of14.py`; the evaluation run record is `warden_v2_halo/results/ft-inkling/hf_jobs_runs_ft-inkling.json`.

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
- Shortened protocol: the harness defaults (8 turns, 2048 tokens per turn) were cut to `--max-turns 6 --max-tokens 768` for both arms to fit the compute budget; the transformers server decodes about 150 ms per step at one row and about 3.4 ms more per extra row, so a runaway 8 x 2048 episode costs tens of minutes. Episodes that would have used more turns or longer replies are cut off the same way in both arms. Only 24 of the 127 held-out tasks were used (`--max-tasks 24`, stratified), so intervals are wide: the task solve rate change of +1.39 points sits inside the 95% interval (Base 0.610 to 0.812) and is not a proven improvement; the composite change of +1.04 points is likewise within noise.
- No vLLM build registers the looped Inkling-2-Mini architecture (`Inkling2LoopForConditionalGeneration`), so both arms were served by `warden_v2_halo/eval/hf_inkling_server.py` on Hugging Face transformers (round-based batching of 128 decode steps, thinking effort fixed at `low`) behind the same `run_vllm_and_eval.sh` and `VLLM_SERVER_URL` contract. The adapter stays unmerged (PEFT) and a startup self-test asserts it changes the logits. Base and adapter rows decode in alternating rounds; the mixed-batch path the server also has was off on the real model.
- The two arms were evaluated against one running server per job, completed across several Hugging Face Jobs runs: each run hit its timeout, and the next resumed from the per-episode checkpoint (`*_episodes_checkpoint.json`, rewritten after every episode), so finished episodes were never rerun and unfinished ones restarted from the first turn. Server and eval code were the same in every run that produced episodes. Base GSM8K came from an earlier run than the trained GSM8K, with the different token budget noted above. About 2.1 H200 hours were billed across all runs including cancelled and profiling runs.
- The request wait of the eval clients (120 s) was raised with `EVAL_REQUEST_TIMEOUT_S=3600`: an earlier Modal run of the Base arm lost 11 of 301 calls to that client timeout, not to server errors, and its result file is superseded by this run (`*_base_127.ckpt.json` and `*_smoke.json` under `warden_v2_halo/results/ft-inkling/` are earlier partial base-only runs).
- One training recipe per track: intervals are wide, and small differences are not significant.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used


| Platform | What we used it for |
|---|---|
| White Circle | view=full policy pack scored 160 candidate completions live, 160 of 160 HTTP 200 and 0 API errors, 1,150 events (373 tool-argument events), with a +0.2041 mean score gap between good and bad completions; the receipt is warden_v2_halo/wc_live_scoring_receipt.json and the scored rollouts are the offline GRPO data of this run. |
| Nebius Token Factory | 300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL, plus a 30-episode cross-family judge audit (warden_v2_halo/eval/nebius_judge_summary.md). |
| OpenRouter | cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct, and the live multi-turn baselines of five model families. |
| Firecrawl | 24 search queries that grounded 104 Python security documentation and CVE pages (warden_v2_halo/data_live/firecrawl_sources.json). |
| Modal | one H200 container for training, driven by warden_v2_halo/modal_ft/modal_ft_14of14.py; the receipt is warden_v2_halo/modal_ft/modal_receipt_ft-inkling.json. |
| Hugging Face Jobs | the evaluation, driven by warden_v2_halo/hf_jobs/hf_ft_inkling_eval.py; the run record is warden_v2_halo/results/ft-inkling/hf_jobs_runs_ft-inkling.json. |

Lovable is not used.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
