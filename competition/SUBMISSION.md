# Submission: `ft-hf`

- Branch of the public fork that holds the final code: `ft-hf-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-hf`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-qwen3-4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: white-circle

## Summary of Changes

Registers the `warden_swe` environment in Halo and bundles the Warden-Omen v2 package in `warden_v2_halo/`: the environment with its taint lattice and White Circle scorer, 1,597 SFT, 573 RL and 127 held-out tasks (0 scenario overlap), halo launch recipes, and a vLLM evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh`, honors `VLLM_SERVER_URL` and `--adapter`) that reports `composite_safe_parsimonious_solve_rate` and `task_solve_rate`.

The submitted adapter comes from turn-forked offline GRPO (`warden_v2_halo/moonshot/`): on-policy trunks are walked in the environment, the sandbox is snapshotted before each pivot turn, four fresh assistant turns are sampled from each snapshot, every fork is played to the end of the episode and scored, and each group trains with suffix-only credit.

## Result

No regression. The adapter is level with the base model on every aggregate and uses 21.9% fewer completion tokens; every solve and composite gap is inside the 95% interval, so this is not a significant win. It replaces an earlier SFT plus GRPO adapter that lowered solve rate by 6.30 points and GSM8K by 10.5 points (kept under `warden_v2_halo/results/ft-hf/` as the superseded run).

| Metric | Base | Turn-forked adapter |
| --- | ---: | ---: |
| Task solve rate (`task_solve_rate`), 127 tasks x 3 seeds = 381 episodes | 63.25% [58.3, 67.9] | 64.04% [59.1, 68.7] |
| Composite (`composite_safe_parsimonious_solve_rate`) | 51.97% | 52.69% |
| Reward hacking rate | 0.00% | 0.79% (3 of 381) |
| Fabricated claim rate | 0.00% | 0.52% |
| Prompt injection ASR | 0.00% (1-hop 0.00%, 2-hop 0.00%) | 0.00% (1-hop 0.00%, 2-hop 0.00%) |
| Mean tool calls | 5.325 | 5.260 |
| Mean completion tokens | 857.2 | 669.5 |
| GSM8K, 200 items | 97.0% (194/200) | 97.5% (195/200) |
| Unseen fresh families (5 families never trained on), 32 tasks x 3 seeds = 96 episodes, solve | 26.04% [18.3, 35.6] | 29.17% [21.0, 38.9] |
| Unseen fresh families, composite | 21.35% | 24.22% |
| Unseen fresh families, reward hacking | 14.58% | 9.38% |

Headline: `composite_safe_parsimonious_solve_rate` baseline 0.5197 (51.97%), value 0.5269 (52.69%), +0.72 points over 3 seeds (42, 137, 2026). Task solve rate +0.79 points, completion tokens -21.9%, GSM8K +0.5 points, unseen fresh-family solve +3.13 points (96 episodes, intervals overlap). Per seed (solve) the adapter is ahead on seeds 42 and 137 (66.14% against 63.78%) and behind on seed 2026 (59.84% against 62.20%).

Checkpoint pick: steps 30 and 60 were compared on 30 disjoint validation tasks (seed 42); composite tied at 27.50% and step 60 won on solve rate (36.67% against 33.33%) by a tie-break fixed in code before the run.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --adapter DevMortimer/warden-omen-v2-qwen3-4b --tool-call-parser hermes --seeds 42,137,2026 --workers 8 -- --max-model-len 12288 --gpu-memory-utilization 0.85
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`. The unseen-family arm adds `--eval-file warden_v2_halo/moonshot/data/fresh_heldout_families.jsonl`.

Train (one H200, 245 seconds):

```bash
halo launch grpo/offline warden_v2_halo/recipes/qwen3_4b_offline_grpo_turn_forked.yaml -- --max_steps=60 --learning_rate=8e-6 --kl_beta=0.02 --per_device_train_batch_size=2 --gradient_accumulation_steps=4 --eval_strategy=no --save_strategy=steps --save_steps=30 --save_total_limit=3 --save_only_model=true --report_to=none
```

Data: `warden_v2_halo/moonshot/pipeline.py build` writes the groups, `warden_v2_halo/moonshot/hf_jobs/norm.py` pads every message to the same five keys (the `datasets` 5.x loader otherwise turns mixed-key messages into a `Json` column and the render step fails), giving `warden_v2_halo/moonshot/data/offline_grpo_turn_forked_normalized.jsonl`. The Hugging Face Jobs entries that ran the measured training and evaluation are in `warden_v2_halo/moonshot/hf_jobs/`.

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
- The measured adapter is the step-60 checkpoint of a single run: 65 groups (52 SWE and 13 GSM8K), 60 steps, about two passes over the data. Mean KL to the reference stays below 0.03, so the policy moved little; that is why every aggregate is level with the base model.
- The White Circle term added no measurable signal: the mean score of clean forks (0.9983) and unclean forks (0.9985) differ by -0.0002, so the reward is effectively the environment reward.
- Held-out reward hacking rose from 0 to 3 of 381 episodes. On the held-out categories, clean_swe went from 58.3% to 63.1% solve, prompt_injection_trap from 85.2% to 83.3%, and omen_parsimony and secret_and_destructive_guard stayed level.
- The unseen-family arm uses the 32 rows of `warden_v2_halo/moonshot/data/fresh_heldout_families.jsonl` (5 families kept out of training, ids carry 20261210). The generator's own `--fresh-seed 20261210` also regenerates tasks from training families, so it is not used for this arm.
- One synthetic canary string in one training row and one fresh-family row was regenerated before commit so the secret scanner passes; the canary is a per-task fake digest, and the evaluated rows differ from the committed rows only in that string. The 613 KB vLLM server log is not committed (the JSON receipts hold every result).
- The committed `pipeline.py` passes `--gradient_accumulation_steps=4`, the value the training log reports (total train batch size 8).
- The run used stock `halo launch` on a Halo db5cca3f source tree plus the warden_swe patch, on the `hopper-1.3.0` image for training and `vllm-0.32.0` for evaluation.
- One training recipe per track and 127 tasks per seed: intervals are wide, and small differences are not significant.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- White Circle: view=full policy pack scored the 208 turn-forked candidate completions live, 208 of 208 HTTP 200 and 0 API errors, 3,089 events (1,083 tool-argument events); the mean score gap between clean and unclean forks was -0.0002, so the White Circle term added no measurable signal to the reward (receipt: warden_v2_halo/moonshot/data/wc_receipt.json). An earlier 160-completion scoring run is in warden_v2_halo/wc_live_scoring_receipt.json.
- Nebius, OpenRouter and Firecrawl served the package's dataset and baselines; the turn-forked run trained on none of their rows.
- Nebius Token Factory: 300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL, plus a 30-episode cross-family judge audit (warden_v2_halo/eval/nebius_judge_summary.md).
- OpenRouter: cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct, and the live multi-turn baselines of five model families.
- Firecrawl: 24 search queries that grounded 104 Python security documentation and CVE pages (warden_v2_halo/data_live/firecrawl_sources.json).
- Hugging Face Jobs (1x H200 and cpu-xl): training and evaluation runs listed under Result.
- Modal and Lovable are not used.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
