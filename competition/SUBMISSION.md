# Submission: `ft-nemotron`

- Branch of the public fork that holds the final code: `ft-nemotron-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-nemotron`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-nemotron-3.5-lightning`
- Dataset: `DevMortimer/warden-omen-v2-dataset`

## Summary of Changes

Introduces **NetPolicy-Guard**, a multi-VPC IPv4 route-table and stateless Network ACL (NACL) repair domain under `warden_v2_halo/netpolicy_guard/`, trained with stock Halo (`db5cca3f`) on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`:

1. **Zero-overlap 15-family benchmark (`warden_v2_halo/netpolicy_guard/`):** 7 train families (`sft.jsonl`: 600 verified rows; `offline_grpo.jsonl`: 250 contrastive groups x 4 completions with 677 real live Nemotron-3.5-Lightning rollouts, 0% degenerate groups), 5 disjoint held-out families (`eval_heldout.jsonl`: 150 tasks, 30/family), and 3 unseen `--fresh-seed` families (`eval_fresh_seed999.jsonl`: 30 tasks). Zero overlap in family names, task IDs, or SHA-256 prompt hashes.
2. **Exact <1 ms 4D hyperrectangle + LPM verifier (`verifier.py`):** Verifies security isolation (`must_deny`), forward + stateless return connectivity, LPM route checks, zero shadowed rules, zero dead routes, and least-privilege surface volume over all `2^32 x 2^32 x 65536 x 3` IPv4 headers (`0 exec()`, `0` LLM judge, 9 exploit classes blocked at `0%` pass).
3. **Halo training + exact rank-fold ablation (`warden_v2_halo/tools/fold_two_stage_lora.py`):** Stage 1 `halo launch sft` (`r=32`, `lora_alpha=64`, Attention `q/k/v/o_proj` + Mamba-2 `in_proj`/`out_proj`, 144 steps) -> `halo run after-training/merge-peft-adapters --streaming` -> Stage 2 `halo launch grpo/offline` (`loss_type: dapo`, `kl_beta: 0.02`, 119 steps) -> exact analytical `r=64` fold (`max_abs_diff_fp32 = 1.397e-09 < 1e-6` across all 70 Mamba-2 + Attention modules).
4. **Unified evaluation runner (`warden_v2_halo/eval/run_vllm_and_eval.sh --suite netpolicy_guard`):** Supports `vllm serve`, `hf_openai_fallback_server.py`, `VLLM_SERVER_URL`, `--seeds`, `--seed`, and `--fresh-seed`.

## Result

Zero-eval-peeking checkpoint selection on 30 unseen train-family validation tasks (`val_train_seed777.jsonl`, `seed=42`, `temp=0.0`, `enable_thinking=False`) scored `sft_only` at **30/30 (100.00%, reward 1.0000)** vs `folded_final` at **29/30 (96.67%, reward 0.9906)** and `folded_mid` at **29/30 (96.67%, reward 0.9906)**, selecting `sft_only` (`r=32`) as the staged adapter before touching held-out or fresh splits. Both `sft_only` (primary) and `folded_final` (`r=64` SFT+GRPO ablation) were evaluated against raw Base on the same `vllm-0.32.0` server (`seeds=42,137,2026`, `temp=0.7`, `enable_thinking=False`, `0` API errors):

| Metric | Base `Nemotron-3.5-Lightning` | Staged Winner `sft_only` (`r=32`) | Delta vs Base | Ablation `folded_final` (`r=64`) |
| --- | ---: | ---: | ---: | ---: |
| **Held-out strict pass (`netpolicy_guard_pass_rate`, 450 ep)** | **15.33%** | **22.22%** | **+6.89 pp (McNemar p=0.0192)** | 29.78% (+14.45 pp, p=4.51e-07) |
| **Held-out 5-tier reward (`mean_reward`, 450 ep)** | **0.6908** | **0.6538** | **-3.70 pp** | 0.6793 (-1.15 pp) |
| **Unseen fresh-seed 999 strict pass (90 ep, 3 families)** | **6.67%** | **11.11%** | **+4.44 pp (McNemar p=0.4240)** | 21.11% (+14.44 pp, p=0.0072) |
| Mean completion tokens (held-out) | 1056.9 | 884.2 | -16.3% | - |
| **GSM8K retention (200 items, temp=0.0)** | **95.00%** | **96.00%** | **+1.00 pp** | 94.50% (-0.50 pp) |

### Per-Family Breakdown (Staged Winner `sft_only` vs Base, All Unseen Families)

| Split & Unseen Family (Episodes/Arm) | Base Pass | Trained Pass | Pass Delta | Base Score | Trained Score | Score Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-out: `asymmetric_peering_mesh` (90) | 1.11% | 100.00% | +98.89 pp | 0.8019 | 1.0000 | +0.1981 |
| Held-out: `cidr_complement_carveout` (90) | 26.67% | 1.11% | -25.56 pp | 0.5759 | 0.2309 | -0.3450 |
| Held-out: `egress_exfil_quarantine` (90) | 44.44% | 5.56% | -38.88 pp | 0.8144 | 0.7324 | -0.0820 |
| Held-out: `multi_tier_dmz_isolation` (90) | 0.00% | 0.00% | +0.00 pp | 0.5895 | 0.6105 | +0.0210 |
| Held-out: `priority_inversion_cascade` (90) | 4.44% | 4.44% | +0.00 pp | 0.6724 | 0.6953 | +0.0229 |
| Fresh-999: `bgp_prefix_hijack_dampening` (30) | 13.33% | 33.33% | +20.00 pp | 0.4101 | 0.7854 | +0.3753 |
| Fresh-999: `canary_blue_green_cutover` (30) | 6.67% | 0.00% | -6.67 pp | 0.6472 | 0.6256 | -0.0216 |
| Fresh-999: `egress_dns_ntp_pinning` (30) | 0.00% | 0.00% | +0.00 pp | 0.7246 | 0.7261 | +0.0015 |

## How to reproduce

Evaluate (starts `vllm serve` or `hf_openai_fallback_server.py`, waits for `/health`, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite netpolicy_guard --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --adapter DevMortimer/warden-omen-v2-nemotron-3.5-lightning --seeds 42,137,2026 --temperature 0.7 --workers 32 -- --trust-remote-code --mamba-ssm-cache-dtype float32 --max-model-len 8192 --gpu-memory-utilization 0.88
```

Train the staged `sft_only` adapter (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft.yaml
```

Ablation `folded_final` (Offline GRPO on the merged SFT model, exact `r=64` fold; not the staged adapter):

```bash
halo run after-training/merge-peft-adapters -- --adapter_dir checkpoints/ft-nemotron-netpolicy-guard-sft-lora --output_dir checkpoints/ft-nemotron-netpolicy-guard-sft-merged --streaming && halo launch grpo/offline warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_offline_grpo.yaml && python3 warden_v2_halo/tools/fold_two_stage_lora.py --stage1 checkpoints/ft-nemotron-netpolicy-guard-sft-lora --stage2 checkpoints/ft-nemotron-netpolicy-guard-grpo-lora --output checkpoints/ft-nemotron-netpolicy-guard-folded-lora --verify-parity
```

Hardware and compute: training on one H200 on Hugging Face Jobs (`hopper-1.3.0`: 1106 s / 1.54 USD; `vllm-0.32.0` eval 2a canceled on `NO_CREDITS`: ~352 s / ~0.49 USD), evaluation on one Modal H200 (`vllm-0.32.0`: 926 s / 1.17 USD at the planning rate; total 3.19 USD, 1.17 USD of it on Modal). Full job receipt: `warden_v2_halo/hf_jobs/hf_receipt_ft-nemotron.json`.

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

- Zero overlap in family names, task IDs, and SHA-256 prompt hashes across train, validation, held-out, and fresh splits; identical `chat_template_kwargs={"enable_thinking": False}` across Base and Trained on every arm.
- Zero-peeking validation selected `sft_only` (`r=32`, 30/30) over two-stage `folded_final` (`r=64`, 29/30); both adapters' full 3-seed + GSM8K scores are reported transparently above.
- The `warden_swe` environment registration in `halo/environments/registry.py` and `halo/env.py` is preserved; `tests/common` is untouched.
- Formal static NACL/route verification complements but does not replace staged network rollout testing in production fabrics.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used

- Hugging Face Jobs (1x H200 prepaid compute, training): Job 1 `6b1186f89a452457e185cd42` (1106 s, 1.54 USD), Job 2a `6b118b739a452457e185d73f` (canceled `NO_CREDITS`, ~352 s, ~0.49 USD); the evaluation moved to Modal.
- OpenRouter (`nvidia/nemotron-3.5-lightning`): used offline to collect the 677 live base-model rollouts in `warden_v2_halo/netpolicy_guard/offline_grpo.jsonl` (~0.09 USD).
- White Circle: the earlier live policy-pack scoring receipt (`warden_v2_halo/wc_live_scoring_receipt.json`) and the guard A/B receipt (`warden_v2_halo/results/guard_ab/h2h_final_receipt.json`) stay on this branch; the NetPolicy-Guard rewards come from the exact in-repo verifier.
- Modal (1x H200 Functions): eval 926 s, about 1.17 USD at the 4.54 USD/hr planning rate; receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-nemotron.json`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-03
