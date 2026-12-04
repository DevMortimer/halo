# Submission: `ft-hf`

- Branch of the public fork that holds the final code: `ft-hf-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-hf`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-qwen3-4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: none claimed for the submitted adapter (it uses no White Circle scoring)

## Summary of Changes

Adds TemplateGuard in `warden_v2_halo/template_guard/`: a repair task for Hugging Face `transformers` Jinja2 chat templates scored by a sandboxed 5-tier verifier (syntax, basic render, multi-turn render, assistant-mask spans, adversarial inputs; `ImmutableSandboxedEnvironment`, median verifier time under 15 ms, 100% gold pass and 0% pass on 9 cheat classes per `test_hf_breakout.py`). Splits: 600 SFT, 250 offline-GRPO groups, 30 validation, 150 held-out (5 unseen families) and 30 fresh seed-999 (3 more unseen families), with 0 overlap in family, protocol tokens and prompt hash. `scripts/training/template_guard_peft_pipeline.py` trains and evaluates it on one 8 GiB GPU, and `warden_v2_halo/eval/run_vllm_and_eval.sh --suite template_guard` scores any vLLM or OpenAI-compatible server on it (honors `VLLM_SERVER_URL` and `--adapter`).

The submitted adapter is the stage-1 SFT checkpoint (1 epoch, 75 steps, LoRA rank 32, `lora_alpha` 64). An offline-GRPO stage (40 steps) ran after it and scored lower on validation (0.722 against 0.759 mean reward), so it was not selected. The earlier Warden-Omen v2 package (`warden_swe` environment, turn-forked offline GRPO adapter) stays in the branch; its adapter is kept in the staged-adapter backups and is no longer the submitted checkpoint.

## Result

Metric `template_guard_pass_rate` (strict pass: all 5 tiers), held-out 150 tasks x 3 seeds (42, 137, 2026) = 450 episodes per arm at temperature 0.7: base 1.78% (8 of 450) [0.9, 3.5], adapter 38.67% (174 of 450) [34.3, 43.2], +36.89 points. Mean 5-tier reward 0.434 to 0.818.

| Metric | Base | Adapter |
| --- | ---: | ---: |
| Held-out strict pass, 450 episodes | 1.78% [0.9, 3.5] | 38.67% [34.3, 43.2] |
| Held-out mean 5-tier reward | 0.434 | 0.818 |
| Fresh seed 999 strict pass, 30 tasks x 3 seeds = 90 episodes | 0.00% [0.0, 4.1] | 27.78% [19.6, 37.8] |
| Fresh seed 999 mean 5-tier reward | 0.274 | 0.576 |
| GSM8K, first 200 test items, greedy | 88.0% (176/200) | 88.5% (177/200) |
| Mean completion tokens, held-out | 769.6 | 786.8 |

Paired tests. Episode-level exact McNemar: held-out 169 against 3 discordant (p = 2.8e-46), fresh 25 against 0 (p = 6.0e-8). The seeds resample the same tasks and pass sets barely change between seeds (adapter 58, 58, 58 of 150 on held-out), so the task is the real unit: majority-of-seeds per task gives 56 against 1 on held-out (p = 8.1e-16) and 8 against 0 on fresh (p = 0.0078). GSM8K drift is +0.5 points, inside the interval.

By family (strict pass, base to adapter): Falcon bracket 0% to 26.7%, Granite role JSON 8.9% to 77.8%, Zephyr XML 0% to 88.9%, Harmony channel 0% to 0%, Nemotron reasoning budget 0% to 0% (held-out); InternLM dialog fold 0% to 83.3%, OLMo section tools 0% to 0%, SmolLM compact reasoning 0% to 0% (fresh, mean reward 0.042 to 0.0). Receipts: `warden_v2_halo/template_guard/eval_results/` and `warden_v2_halo/template_guard/train_receipts/`.

Checkpoint pick: 30 disjoint train-family validation tasks (seed 777, greedy), no held-out peeking.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --adapter DevMortimer/warden-omen-v2-qwen3-4b --suite template_guard --seeds 42,137,2026 --workers 8 -- --max-model-len 4096 --gpu-memory-utilization 0.85
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`. The unseen-family arm adds `--eval-file warden_v2_halo/template_guard/eval_fresh_seed999.jsonl`.

Train (one RTX 3060 Ti, 8 GiB; 132 minutes measured there, 0 USD cloud):

```bash
python scripts/training/template_guard_peft_pipeline.py train --data-dir warden_v2_halo/template_guard --out-dir checkpoints/ft-hf-template-guard
```

`python warden_v2_halo/template_guard/build_datasets.py` regenerates every split deterministically; `pytest warden_v2_halo/template_guard/test_hf_breakout.py` checks overlap, gold and cheat behavior, schemas and the receipts.

Hardware: training and the measured evaluation ran on one RTX 3060 Ti. `run.minutes` is the 120 minute limit of the evaluation track; the 132 minute training and the roughly 180 minute Hugging Face `generate` evaluation measured on that GPU exceed it, and a vLLM run on a larger GPU was not measured.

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

White Circle policies: all 11 live policies are synced in place by `warden_v2_halo/policies/create_whitecircle_policies.py` (`warden_v2_halo/policies/LIVE_POLICY_SUMMARY.md`). They belong to the earlier Warden-Omen package; the submitted TemplateGuard adapter was neither trained nor scored with them.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- Training used an NF4-quantized base; the evaluation toggled the adapter over the same NF4 base with Hugging Face `generate` (`top_p` 0.95, 960 new tokens). Serving the BF16 adapter on the BF16 base under vLLM is not measured. The exported adapter has pure BF16 tensors and no quantization metadata, and loads on the BF16 base on CPU with finite logits.
- Tasks and verifier were written by the same team, so the result measures TemplateGuard repair, not general chat-template skill.
- One run, one recipe: the 75 SFT steps took the adapter from 1.78% to 38.67% strict pass; the offline-GRPO stage did not help on validation and is not in the adapter.
- Four of the eight unseen families stay at 0% strict pass, and SmolLM compact reasoning scores lower than base on reward.
- GSM8K uses a step-by-step prompt with a `####` answer line, 512 new tokens and greedy decoding; it is not comparable to the 97% figure of the earlier package.
- `competition/trajectories/ft-hf.tar.gz` holds the agent trajectories of the earlier Warden-Omen work and is kept unchanged.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- No partner platform scored or trained the submitted adapter. The package still contains the earlier Warden-Omen work that used White Circle, Nebius, OpenRouter and Firecrawl (see `warden_v2_halo/wc_live_scoring_receipt.json` and `warden_v2_halo/eval/nebius_judge_summary.md`).
- Compute: one local RTX 3060 Ti, 0 USD on Hugging Face Jobs and Modal. Modal and Lovable are not used.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
