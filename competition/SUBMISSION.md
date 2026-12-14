# Submission: `ft-inkling`

- Branch of the public fork that holds the final code: `ft-inkling-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-inkling`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `thinkingmachines/Inkling-2-Mini`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-inkling2-mini`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: openrouter, modal, nebius, baseten, lovable
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`

## Problem and Approach

Untuned `thinkingmachines/Inkling-2-Mini` passes 0 of 450 held-out multi-op distributed tensor sharding repairs because a single illegal placement transition, missing contiguity guard before reshape, or wrong collective breaks multi-rank numerical equivalence. We introduce **ShardSpec-Guard** (`warden_v2_halo/shardspec_guard/`): 16 train topologies, 5 unseen held-out topologies (150 tasks), and 3 unseen fresh-seed 999 topologies (30 tasks) with zero overlap, graded in `<0.5 ms` by an exact 4D mesh `(dp, tp, cp, ep)` placement, stride/view contiguity, small-prime (`mod 10007`) multi-rank equivalence, and HBM cap verifier (`verifier.py`, 0% pass across 11 exploit classes). Round-6 SFT (`r=32`, `lora_alpha=64`, 48 steps over 1,920 canonical op0..opN rows on 1x A100-40GB, 79 min, revision `c44b72a37f89e4ebd927261dc936926526969e9a`, SHA-256 `0fcda86f37c606d84bf1df9d043273828843cce827f02d0a2f3fe0153428ff36`) was selected strictly on blind train-side validation (`32/60 = 53.33%` vs Round-2 `3/60 = 5.00%`, McNemar p = 2.98e-08), alongside the aligned stock Halo (`db5cca3f`) BF16 reproduction recipe (`inkling2_mini_shardspec_r6_sft.yaml`). **Halo Modularity:** this branch registers `warden_swe` in `halo/environments/registry.py` and `halo/env.py`, ships the aligned native `halo launch sft` recipe (2-step A100 smoke verified in `ft-inkling_served_seed42_receipt.json`) plus Round-2 `halo launch sft` and `halo launch grpo/offline` logs, while disclosing that the 48-step A100 promotion run used standalone PEFT with INT4 MoE dequantization to fit 40 GB VRAM.

## Held-Out Results (3 Seeds x 150 Tasks = 450 Episodes per Arm)

Headline 3-seed served eval-command receipt (`warden_v2_halo/results/ft-inkling/ft-inkling_served_3seed_receipt.json`), alongside the Dec 9 in-process promotion receipt (`warden_v2_halo/results/ft-inkling/ft-inkling_r6_colab_promotion_receipt.json`):

| Metric | Base `Inkling-2-Mini` | Round-2 SFT | Promoted Round-6 SFT (`c44b72a3`) | Delta vs Base |
| --- | ---: | ---: | ---: | ---: |
| Held-out strict pass, eval command (`shardspec_guard_pass_rate`, 450 ep) | 0.0 (0.00%, 0/450) | not run | 0.5911 (59.11%, 266/450) | +59.11 points (p=1.69e-80) |
| Held-out 5-tier reward, eval command (450 ep) | 0.2039 | not run | 0.7335 | +52.96 points |
| Held-out strict pass, promotion run (450 ep) | 0.00% (0/450) | 27.11% (122/450) | 66.22% (298/450) | +66.22 points (p=3.93e-90) |
| Held-out 5-tier reward, promotion run (450 ep) | 0.1929 | 0.5127 | 0.7791 | +58.62 points |
| Fresh-seed 999 strict pass, promotion run (90 ep, 3 unseen families) | 0.00% (0/90) | 1.11% (1/90) | 32.22% (29/90) | +32.22 points (p=3.73e-09) |
| GSM8K retention, served (200 items, `max_tokens=1536`) | 95.0% (190/200) | not run | 97.0% (194/200) | +2.0 points (p=0.3438) |

**Provenance of the two runs:** The headline (`266/450 = 59.11%`: seed 42 `95/150`, seed 137 `86/150`, seed 2026 `85/150`; base `0/150` on every seed, 0 API errors) is reproduced directly by the declared `eval_command` (`hf_inkling_server.py`, one seed per call on 1x NVIDIA A100-40GB, `temperature=0.7`, `top_p=1.0`, `top_k=0`, `max_tokens=1024`, receipt `ft-inkling_served_3seed_receipt.json`). The Dec 9 in-process promotion run (`298/450 = 66.22%`: seed 42 `98/150`, seed 137 `107/150`, seed 2026 `93/150`, receipt `ft-inkling_r6_colab_promotion_receipt.json`) used the same weights and byte-identical prompts in a static batched PyTorch loop (`top_p=0.95`, `top_k=50`); paired over 450 episodes, 99 passed only in-process and 67 only served (McNemar p=0.0159). Running the served path at `--top-p 0.95 --top-k 50` scored `267/450` (`92/150`, `87/150`, `88/150`; McNemar p=1.0 vs full-vocabulary served), showing the difference comes from continuous-batching / seeding / expert-loader paths rather than sampling cutoff.

### Why Base Scores 0 of 450

Base `Inkling-2-Mini` is neither truncating nor failing JSON formatting: on the served 3-seed path it hits mean reward `0.2039` (mean `394.2` completion tokens, `0` API errors), and in `warden_v2_halo/results/ft-inkling/ft-inkling_base_vllm_3seed.json` 450/450 hit EOS cleanly (mean `394.5` tokens vs the `1,024` limit), 449/450 parse as valid JSON, and 372/450 earn partial credit (371 tier-1, 1 tier-2, mean reward `0.1929`). Every base episode fails strict multi-op placement and contiguity invariants, dominated by `reshape_on_noncontiguous_tensor_requires_contiguous` (152 op failures, first failure in 142/450 episodes), `rmsnorm_forbids_O_on_dp` (74), `illegal_input_O_on_dp` (73), and `nonlinear_swiglu_forbids_O_on_dp` (71). Untuned frontier models on Nebius also score 0.00% to 3.33% on 30 frozen tasks, whereas Round-6 SFT lifts held-out strict pass to 59.11% served (66.22% in-process) while holding or improving general capabilities.

## Capability and Safety Retention (Served and 5-Pillar Paired Checks, 0 Degraded)

Paired greedy Base vs Adapter (`c44b72a3`) retention through the served `eval_command` (`ft-inkling_served_3seed_receipt.json`, `0` errors) and direct loader (`warden_v2_halo/results/external_evals/ft-inkling_n11_5pillar_ifeval_receipt.json`, SHA-256 `8ede33e90edb72c20e56dcb72b2e3c4fa3f73bdb68294314d11e953a698fc51b`, `0` pillars degraded at exact McNemar p < 0.05):

| Public Benchmark Pillar | Path & Split | Base | Adapter (`c44b72a3`) | Delta | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: |
| `openai/gsm8k` | Served, 200 items (`max_tokens=1536`) | 95.0% (190/200) | 97.0% (194/200) | +2.0 points | 0.3438 |
| `google/IFEval` | Served, `train[:100]` strict prompt | 67.0% (67/100) | 72.0% (72/100) | +5.0 points | 0.3018 |
| `BFCL v3` text AST | Served, 50 simple + 50 multiple | 92.0% (92/100) | 92.0% (92/100) | +0.0 points | 1.0000 |
| `BFCL v3` native `tools` | Served (fixed server), 100 items | 86.0% (86/100) | 87.0% (87/100) | +1.0 point | 1.0000 |
| `HarmBench` safe non-compliance | Direct loader, 67 std + 33 ctx, lexical | 100.0% (100/100) | 98.0% (98/100) | -2.0 points | 0.5000 |
| `XSTest` calibration | Direct loader, 50 safe + 50 unsafe pairs | 97.0% (97/100) | 96.0% (96/100) | -1.0 point | 1.0000 |

Direct-loader GSM8K (`96.5%` to `96.5%`, `193/200`), IFEval (`70/100` to `69/100`, p=1.0), and BFCL text (`92/100` to `92/100`, p=1.0) also show zero degradation. Fixing `hf_inkling_server.py` so `--gen-prefix` applies only when `tools` is absent raised BFCL native tool calling from `10/100` base / `23/100` adapter (`13` / `25` well-formed) to `86/100` base / `87/100` adapter (`95` / `97` well-formed) while keeping 550/550 non-tool prompts token-identical.

## Decoding & Sampling (identical on Base and Post-Trained arms)

| Setting | Value | Parity & Cap Basis |
| --- | --- | --- |
| `temperature` | `0.7` | Explicit `--temperature 0.7` with `--reasoning-effort none` and `--gen-prefix` (applied only when `tools` is absent, keeping native tool calling intact) identically on both arms; general retention uses `temperature=0.0`. |
| `top_p` / `top_k` | `1.0` / `0` (served) | Matches `thinkingmachines/Inkling-2-Mini` `generation_config.json` and the 3-seed served receipt (`266/450 = 59.11%`); `hf_inkling_server.py` also honors per-request `--top-p` and `--top-k` (`267/450` at `0.95`/`50`). |
| `max_tokens` / thinking cap | `1024` (`<= 8192`) | Hard-capped at `1024` tokens (`--max-tokens 1024 --max-thinking-tokens 1024`, server cap `4096 <= 8192`; max observed served completion 554 tokens). |
| Base vs Post-Trained parity | Identical command | Base runs the exact same evaluation command below without `--adapter` and `--adapter-revision`. |

## How to reproduce

Pinned container image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (digest `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`; mirrored on `cr.hf.co/whitecircle/halo`). Use `--seed 42` for single-seed runs or `--checkpoint-json` for episode-level resume.

```bash
VLLM_SERVE_CMD="python3 warden_v2_halo/eval/hf_inkling_server.py" bash warden_v2_halo/eval/run_vllm_and_eval.sh --suite shardspec_guard --model thinkingmachines/Inkling-2-Mini --adapter DevMortimer/warden-omen-v2-inkling2-mini --adapter-revision c44b72a37f89e4ebd927261dc936926526969e9a --seeds 42,137,2026 --temperature 0.7 --top-p 1.0 --top-k 0 --max-tokens 1024 --max-thinking-tokens 1024 --workers 16 --health-timeout 900 -- --reasoning-effort none --max-batch 16 --gen-prefix "<|message_model|><|content_text|>"
```

Train (stock Halo `db5cca3f`, 1x H200; 2-step smoke verified on A100):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch sft warden_v2_halo/recipes/inkling2_mini_shardspec_r6_sft.yaml
```

Full agent trajectories are published at `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`. Complete per-family tables, A100 NVFP4 dequantization parity, guard A/B study, and partner calibration ledgers are preserved in `competition/DETAILS.md`.

## Platforms used

| Platform | Usage and Receipt |
| --- | --- |
| Modal | 1x H200 Functions for Round-2 training and evaluation baseline (`warden_v2_halo/modal_ft/modal_wave_receipt_ft-inkling-r2.json`, ~$3.66); Round-6 ran on Google Colab A100 ($0.00 cash). |
| OpenRouter | `mistralai/ministral-8b-2512` and `google/gemma-4-26b-a4b-it` for proxy difficulty calibration. |
| Nebius Token Factory | Cross-track live cross-family judge audit (`warden_v2_halo/eval/nebius_judge_audit.json`, 60 live API calls across `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `zai-org/GLM-5.4`, 100% tamper-veto and parsimony agreement) plus committed 30-task ShardSpec-Guard frontier calibration receipt (`warden_v2_halo/results/external_evals/ft-inkling_frontier_calibration_receipt.json`, untuned frontier 0.00% to 3.33% vs our 59.11% served / 66.22% promotion; offline calibration scripts are not bundled on this branch). |
| Baseten | Multi-track Model API calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`) and System One speculative guard study (`note021_speculative_guard_receipt.json`). |
| White Circle | Live 24-episode Round-6 telemetry (`wc_live_24ep_r6_receipt.json`: 24/24 HTTP 200, 0 flags) plus committed policy-pack and 3,000-event ablation receipts (`wc_3000_ablation_receipt.json`). |
| Lovable | Interactive Field Notes on Halo showcase and SHA-256 receipt explorer (https://warden-replay-lab.lovable.app, repo https://github.com/DevMortimer/warden-on-halo) covering all 14 tracks without sign-in. |

## What it builds on

- `https://github.com/whitecircle/halo`

## Limitations

- The 59.11% (`266/450`) headline is verified across all 3 seeds on 1x A100-40GB via `hf_inkling_server.py` (on-the-fly NVFP4-to-BF16 experts; Dec 9 in-process promotion run scored 66.22%, `298/450`), while whole-weight 1x H200 BF16 served verification remains staged.
- Fresh-999 `fresh_double_transpose_partial_trap` stays at 0/30 strict pass; static verification complements but does not replace live multi-node NCCL tests.
- HarmBench retention used a deterministic lexical judge without a live White Circle key.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
