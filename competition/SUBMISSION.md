# Submission: `ft-gemma`

- Branch of the public fork that holds the final code: `ft-gemma-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-gemma`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `google/gemma-4-26B-A4B-it`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-gemma4-26b-a4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`

## Summary of Changes

Introduces **ChronoPlan-Guard**, a formal discrete-time resource-constrained DAG, mutex cooldown, and thermal/power schedule repair domain under `warden_v2_halo/chronoplan_guard/`, trained with stock Halo (`db5cca3f`) on `google/gemma-4-26B-A4B-it`:

1. **Zero-overlap 15-family benchmark (`warden_v2_halo/chronoplan_guard/`):** 7 train families (`sft.jsonl`: 600 verified repairs; `offline_grpo.jsonl`: 250 contrastive groups x 4 completions with 647 real live Gemma-4 rollouts, 0% degenerate), 5 disjoint held-out families (`eval_heldout.jsonl`: 150 tasks), and 3 unseen `--fresh-seed` families (`eval_fresh_seed999.jsonl`: 30 tasks).
2. **Exact <0.1 ms RCPSP + mutex/thermal verifier (`verifier.py`):** 0 `exec()`, 0 LLM judge, 5 reward tiers, 0/495 pass across 11 exploit classes.
3. **Stock Halo training (`r=64` SFT + `r=64` Offline GRPO + exact `r=128` fold parity `max_abs_diff_fp32=1.164e-09`):** Language-tower attention LoRA (`q/k/v/o_proj`), `attn_implementation: sdpa`, `moe_balancing: none`, `use_chunked_grpo_logprobs: true`, serving natively via `vllm serve --enable-lora --max-lora-rank 128`.

## Result

Matched 3-seed evaluation under `vllm serve` (vLLM 0.32.0 on 1x H200, `seeds=42,137,2026`, `temp=0.7`, `enable_thinking=False` on both arms):

| Metric | Base `Gemma-4-26B-A4B-it` | Staged Winner (`folded_final`) | Delta vs Base |
| --- | ---: | ---: | ---: |
| **Held-out strict pass (450 ep)** | **40.67%** | **78.67%** | **+38.00 pp (McNemar p=1.90e-40)** |
| **Held-out 5-tier reward (450 ep)** | **0.6692** | **0.9126** | **+24.34 pp** |
| **Fresh-seed 999 strict pass (90 ep)** | **10.00%** | **24.44%** | **+14.44 pp (McNemar p=0.0044)** |
| **GSM8K retention (200 items, enable_thinking=False)** | **97.00%** | **97.00%** | **+0.00 pp** |

### Per-Family Breakdown (All Unseen Families)

| Split & Unseen Family (Episodes/Arm) | Base Pass | Trained Pass | Pass Delta | Base Score | Trained Score | Score Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out: `heldout_diamond_lag_bottleneck` (90) | 10.00% | 67.78% | +57.78 pp | 0.4160 | 0.8583 | +0.4423 |
| Held-out: `heldout_mutex_cooldown_cascade` (90) | 61.11% | 95.56% | +34.44 pp | 0.8341 | 0.9868 | +0.1528 |
| Held-out: `heldout_pinned_maintenance_window` (90) | 56.67% | 90.00% | +33.33 pp | 0.7739 | 0.9858 | +0.2119 |
| Held-out: `heldout_thermal_throttle_dip` (90) | 33.33% | 53.33% | +20.00 pp | 0.6055 | 0.7857 | +0.1802 |
| Held-out: `heldout_tight_makespan_repack` (90) | 42.22% | 86.67% | +44.44 pp | 0.7165 | 0.9462 | +0.2297 |
| Fresh-999: `fresh_cascading_sla_squeeze` (30) | 0.00% | 26.67% | +26.67 pp | 0.5546 | 0.6894 | +0.1348 |
| Fresh-999: `fresh_cryo_ramp_blackout` (30) | 0.00% | 16.67% | +16.67 pp | 0.3608 | 0.5699 | +0.2091 |
| Fresh-999: `fresh_dual_pin_interleave` (30) | 30.00% | 30.00% | +0.00 pp | 0.7018 | 0.6592 | -0.0426 |

## How to reproduce

Serve the adapter (`vllm serve` on 1x H200):

```bash
vllm serve google/gemma-4-26B-A4B-it --enable-lora --max-lora-rank 128 --lora-modules chronoplan_adapter=DevMortimer/warden-omen-v2-gemma4-26b-a4b --moe-backend triton --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --max-model-len 8192 --gpu-memory-utilization 0.88
```

Evaluate (the runner starts the same server and scores the suite):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite chronoplan_guard --model google/gemma-4-26B-A4B-it --adapter DevMortimer/warden-omen-v2-gemma4-26b-a4b --seeds 42,137,2026 --temperature 0.7 --workers 24 -- --moe-backend triton --reasoning-parser gemma4 --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --max-model-len 8192 --gpu-memory-utilization 0.88
```

Train (stock Halo `db5cca3f`, 1x H200):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch sft warden_v2_halo/recipes/gemma4_26b_a4b_chronoplan_sft.yaml && halo run after-training/merge-peft-adapters -- --adapter_dir checkpoints/ft-gemma-chronoplan-guard-sft-lora --output_dir checkpoints/ft-gemma-chronoplan-guard-sft-merged --streaming && halo launch grpo/offline warden_v2_halo/recipes/gemma4_26b_a4b_chronoplan_offline_grpo.yaml && python3 warden_v2_halo/tools/fold_two_stage_lora.py --stage1 checkpoints/ft-gemma-chronoplan-guard-sft-lora --stage2 checkpoints/ft-gemma-chronoplan-guard-grpo-lora --output checkpoints/ft-gemma-chronoplan-guard-folded-lora --verify-parity
```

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

- Zero overlap across train, validation, held-out, and fresh splits; identical `chat_template_kwargs={"enable_thinking": False}` across Base and Trained on ChronoPlan-Guard and GSM8K (eliminating Gemma-4 thought-channel truncation).
- Preserves `competition/trajectories/ft-gemma.tar.gz` and the D11 White Circle guard receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`).

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used


| Platform | What we used it for |
|---|---|
| Modal (1x H200 Functions) | train 1053 s and eval 655 s, about 2.15 USD at the 4.54 USD/hr planning rate; receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-gemma.json`. |
| Nebius Token Factory & OpenRouter | OpenRouter (`google/gemma-4-26b-a4b-it`) and Nebius Token Factory (`google/gemma-3-27b-it`) for offline rollout mining and cross-generation audit. |
| White Circle | the earlier live policy-pack scoring receipt (`warden_v2_halo/wc_live_scoring_receipt.json`) and the guard A/B receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`) stay on this branch; the ChronoPlan-Guard rewards come from the exact in-repo verifier. |

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
