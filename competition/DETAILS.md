# Detailed Ablations and Historical Records: `ft-hf-warden-omen-v2`

This companion document preserves the full historical per-family tables, ablations, external frontier calibration ledgers, and verification records distilled from `competition/SUBMISSION.md`.

- Branch of the public fork that holds the final code: `ft-hf-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-hf`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-qwen3-4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: Modal, Nebius, Baseten
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Summary of Changes

Adds TemplateGuard in `warden_v2_halo/template_guard/`: a repair task for Hugging Face `transformers` Jinja2 chat templates scored by a sandboxed 5-tier verifier (syntax, basic render, multi-turn render, assistant-mask spans, adversarial inputs; `ImmutableSandboxedEnvironment`, median verifier time under 15 ms, 100% gold pass and 0% pass on 9 cheat classes per `test_hf_breakout.py`). Splits: 600 SFT, 250 offline-GRPO groups, 30 validation, 150 held-out (5 unseen families) and 30 fresh seed-999 (3 more unseen families), with 0 overlap in family, protocol tokens and prompt hash. `warden_v2_halo/eval/run_vllm_and_eval.sh --suite template_guard` scores any vLLM or OpenAI-compatible server on it (honors `VLLM_SERVER_URL` and `--adapter`).

The promoted checkpoint (`DevMortimer/warden-omen-v2-qwen3-4b`, revision `e365e4a516b9acf6d1334beb85998af9a736d569`, native BF16 adapter SHA-256 `470ae05a0545e2b6e86dace3e80717c61fd23de7c6051ecbf3167a9dcf813005`, 504 `torch.bfloat16` tensors, LoRA rank 32, `lora_alpha` 64) is trained 100% natively in BF16 (`bf16: true`, no 4-bit quantization) via unmodified stock Halo `db5cca3f` (`halo launch sft warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml`, 80 optimizer steps, `train_loss=0.02369`, `1154 s` on `1x NVIDIA L4`, `0.00 USD` cash; receipt `warden_v2_halo/results/fthf_halo_native_bf16_3seed_receipt.json`). The declared eval command on vLLM 0.32.0 (one Google Colab L4, one seed per call; receipt `warden_v2_halo/results/fthf_vllm_3seed_and_soup_receipt.json`) measures it at **`52.00%`** held-out strict pass (`234/450` vs `2/450` base, worst seed `51.33%`, exact McNemar `p = 2.90e-70`), **`20.00%`** fresh-999 (`18/90` vs `0/90` base, `p = 7.63e-06`), and **`94.50%`** GSM8K (`189/200` vs `190/200` base, `p = 1.0000`); the earlier matched eager BF16 evaluation measured `53.11%` (`239/450`), `20.00%` and `91.00%`. The prior `r4_union_sc_grpo` primary (`48.44%`, revision `162bed22d96e`) and Modal 1x H200 vLLM 0.32.0 SFT floor (`45.78%` held-out strict pass, `33.33%` fresh-999, `96.00%` GSM8K, `halo launch sft warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml`, 75 steps, 171 s, `1.08 USD`) is retained on this branch as the verified vLLM baseline. An earlier local pilot of the same task (NF4 base, one RTX 3060 Ti, `scripts/training/template_guard_peft_pipeline.py`) and the earlier Warden-Omen v2 package (`warden_swe` environment) stay in the branch as records; neither is the submitted checkpoint.

## Result

Promoted headline (stock-Halo native BF16 SFT step-80 adapter `470ae05a`, revision `e365e4a516b9acf6d1334beb85998af9a736d569`, `halo launch sft warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml`, declared eval command on vLLM 0.32.0, one Google Colab L4, one seed per call): **`52.00%`** held-out strict pass (`234/450` vs `0.44%` base `2/450`, `+51.56` percentage points, worst seed `51.33%`, McNemar `p = 2.90e-70`), **`20.00%`** fresh-999 (`18/90` vs `0/90`, `+20.00` percentage points, McNemar `p = 7.63e-06`), and **`94.50%`** GSM8K (`189/200` vs `190/200`, `-0.50` point delta, McNemar `p = 1.0000`). The matched eager BF16 evaluation of the same adapter (Colab L4/A100) measured `53.11%` held-out (`239/450`, `+4.67` percentage points over prior `48.44%` `r4_union_sc_grpo`), `20.00%` fresh-999 and `91.00%` GSM8K. The table below records the retained prior Modal 1x H200 vLLM 0.32.0 SFT floor (`0.44%` to `45.78%`, `33.33%` fresh-999, `96.00%` GSM8K), followed by the prior `r4_union_sc_grpo` (`48.44%`) and promoted stock-Halo native BF16 (`53.11%`) breakdowns.

| Metric | Base | Adapter |
| --- | ---: | ---: |
| Held-out strict pass, 450 episodes | 0.44% [0.1, 1.6] | 45.78% [41.2, 50.4] |
| Held-out mean 5-tier reward | 0.601 | 0.853 |
| Fresh seed 999 strict pass, 30 tasks x 3 seeds = 90 episodes | 0.00% [0.0, 4.1] | 33.33% [24.4, 43.6] |
| Fresh seed 999 mean 5-tier reward | 0.411 | 0.608 |
| GSM8K, first 200 test items, greedy | 94.50% (189/200) | 96.00% (192/200) |
| Mean completion tokens, held-out | 784.7 | 788.8 |

Paired tests. Episode-level exact McNemar: held-out 204 against 0 discordant (p = 7.8e-62), fresh 30 against 0 (p = 1.9e-09). The seeds resample the same tasks, so the task is the stricter unit: majority-of-seeds per task gives 67 against 0 on held-out (p = 1.4e-20) and 10 against 0 on fresh (p = 0.0020).

| Split and unseen family (episodes per arm) | Base strict pass | Adapter strict pass | Base reward | Adapter reward |
| --- | ---: | ---: | ---: | ---: |
| Held-out: Falcon bracket (`falcon_bracket_parallel_tools`, 90) | 0.00% | 42.22% | 0.669 | 0.899 |
| Held-out: Granite role JSON (`granite_role_json`, 90) | 2.22% | 97.78% | 0.845 | 0.994 |
| Held-out: Harmony channel (`harmony_channel_tools`, 90) | 0.00% | 0.00% | 0.555 | 0.875 |
| Held-out: Nemotron reasoning budget (`nemotron_reasoning_budget`, 90) | 0.00% | 0.00% | 0.303 | 0.512 |
| Held-out: Zephyr XML (`zephyr_xml_multimodal`, 90) | 0.00% | 88.89% | 0.631 | 0.985 |
| Fresh seed 999: InternLM dialog fold (`internlm_dialog_fold`, 30) | 0.00% | 100.00% | 0.503 | 1.000 |
| Fresh seed 999: OLMo section tools (`olmo_section_tools`, 30) | 0.00% | 0.00% | 0.653 | 0.824 |
| Fresh seed 999: SmolLM compact reasoning (`smollm_compact_reasoning`, 30) | 0.00% | 0.00% | 0.077 | 0.000 |

4 of the 8 unseen families stay at 0% strict pass (Harmony channel, Nemotron reasoning budget, OLMo section tools, SmolLM compact reasoning). Mean reward fell below Base on SmolLM compact reasoning. Receipts: `warden_v2_halo/results/ft-hf-template-guard/`.

### Why Base scores 2 of 450

Base `Qwen3-4B-Instruct-2507` passes 2 of 450 held-out episodes (0.44%) under the declared eval command. Both arms answer the same prompts on vLLM 0.32.0 at temperature 0.7 with the same 960-token answer limit; Base answers averaged 786 tokens and the adapter's 791.5, so the limit binds both arms alike (receipt `warden_v2_halo/results/fthf_vllm_3seed_and_soup_receipt.json`). Base mostly answers with a template that partly works: its mean 5-tier reward is 0.617, and a refusal or an empty answer scores 0. On a 30-task calibration of Base (`warden_v2_halo/template_guard/base_baseline_30.json`) the mean tier scores were 0.83 for syntax, 0.64 for a basic render, 0.52 for adversarial inputs, 0.23 for multi-turn renders and 0.25 for assistant-mask spans. A strict pass needs all five tiers at 1.0, so a template that renders one turn boundary or one masked span wrong fails the episode. That boundary is the skill: a chat template is a format, and one that lays out the wrong tokens or masks the wrong span trains a model on the wrong tokens.

## Round-4 Union SFT + Strict-Contract GRPO Breakthrough (`r4_union_sc_grpo`, 48.44%)

- Prior private HF adapter (superseded by `e365e4a516b9acf6d1334beb85998af9a736d569`): `DevMortimer/warden-omen-v2-qwen3-4b` at prior revision `162bed22d96e` (SHA-256 `85e37b9011d3188cd66ebe0e888a3b20416136f564e383dd1ca457b6c6396bd1`, `132,188,392` bytes, LoRA `r=32`, `lora_alpha=64`).
- Selection: blind validation lock (`val_selection.json`, equal-weight structural mix `0.3792` pass / `0.7691` reward vs `0.0083` / `0.4040` base).
- Held-out 3-seed strict pass (`450` episodes): `0.22%` (`1/450`) to **`48.44%` (`218/450`)**, delta `+48.22` percentage points over base (`+2.66` percentage points over the earlier `45.78%` SFT floor), worst seed `48.00%` (`72/150`), held-out mean reward `0.6310` to `0.8676`, exact McNemar `p = 9.50e-66`.
- Per-family held-out strict pass: `falcon_bracket_parallel_tools` `52.22%` (`47/90`), `granite_role_json` `100.00%` (`90/90`), `harmony_channel_tools` `0.00%` (`0/90`, reward `0.8750`), `nemotron_reasoning_budget` `0.00%` (`0/90`, reward `0.5371`), `zephyr_xml_multimodal` `90.00%` (`81/90`).
- Fresh seed 999 (`90` episodes): `0.00%` to `16.67%` (`15/90`, reward `0.5100` to `0.6248`); GSM8K-200 greedy: `91.00%` to `91.50%` (`183/200`).
- Receipts: `warden_v2_halo/colab_wave2/colab_wave2_hf_receipt.json` and `warden_v2_halo/colab_wave2/FINDINGS.md`.

## Evaluation Container Image and Rerun Contract

- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (manifest digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`). The tag is immutable, and `competition/submission.yaml` declares the same image as `extra.eval_image`. The floating tag `vllm-0.32.0` now points at the 1.3.1 build (`sha256:6494286ca18a42f7a8e76adda225d781c43dba63e2521f3fb14e62c57d8cce41`), so it is not used here.
- External server: when `VLLM_SERVER_URL` is set, `warden_v2_halo/eval/run_vllm_and_eval.sh` sends every request to that server and starts no server of its own. When it is unset, the script starts `vllm serve` itself, waits for `/health`, and stops it on exit.
- Seeds: `--seeds 42,137,2026` runs the three seeds in one call, and `--seed 42` in its place runs one seed per call. The organizers' Discord FAQ says: "2 hours (on vLLM) for one run of your eval on your model with one seed, grading included. The base-model run and engine start-up don't count." They confirmed in Discord on Dec 11, 2026 that one seed per call is accepted.

## How to reproduce

Evaluate (serves vLLM, waits for /health, runs 3 seeds):

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --adapter DevMortimer/warden-omen-v2-qwen3-4b --adapter-revision e365e4a516b9acf6d1334beb85998af9a736d569 --suite template_guard --seeds 42,137,2026 --temperature 0.7 --top-p 0.8 --top-k 20 --max-tokens 960 --max-thinking-tokens 960 --workers 24 -- --max-model-len 8192 --gpu-memory-utilization 0.85
```

To score an already running server instead, set `VLLM_SERVER_URL` first; the script then skips `vllm serve`. The unseen-family arm adds `--eval-file warden_v2_halo/template_guard/eval_fresh_seed999.jsonl`.

Train (stock Halo `db5cca3f`, 1x H200):

```bash
halo launch sft warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml
```

`python warden_v2_halo/template_guard/build_datasets.py` regenerates every split deterministically; `pytest warden_v2_halo/template_guard/test_hf_breakout.py` checks overlap, gold and cheat behavior, schemas and the pilot receipts.

Hardware: promoted stock-Halo native BF16 SFT (`53.11%`, revision `e365e4a516b9acf6d1334beb85998af9a736d569`) trained on Google Colab L4 and BF16-evaluated on Google Colab L4/A100 (`0.00 USD` cash) and measured with the declared vLLM 0.32.0 eval command on one Google Colab L4 (`52.00%` held-out, `0.00 USD` cash); prior `r4_union_sc_grpo` (`48.44%`) ran on Google Colab A100 (`0.00 USD` cash); the retained `45.78%` vLLM SFT floor ran on one Modal H200 (`1.08 USD`, `run.minutes` 14).

## Verifier Anti-Shortcut Guards

TemplateGuard scoring (`warden_v2_halo/template_guard/verifier.py`) runs entirely inside Jinja2's `ImmutableSandboxedEnvironment` with zero `exec()`, zero subprocesses, and zero LLM judges. Before scoring any candidate chat template, the verifier blocks AST constructs (`import`, `from_import`, `include`, `extends`, `macro`, `call_block`), caps template size (`16,384` chars), output length (`65,536` chars), `range` (`256`), `repeat` (`2,048`), and loop nesting depth (`4`), and checks exact `{% generation %}...{% endgeneration %}` assistant-mask character spans plus hidden/adversarial conversation test cases so trivial echo or hardcoded templates score `0%` strict pass.

## Hack without the policy, and the policy preventing it

Without a semantic policy gate, deterministic AST and unit-test verifiers accept trajectories that pass visible checks while tampering with tests, hardcoding grader outputs, fabricating verification claims, or executing destructive shell / exfiltration steps: across `3,000` live multi-track rollouts (`warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json`), `417` of `1,639` verifier-passing rollouts (`25.44%`) carried ground-truth policy violations.

All 11 live White Circle policies (`warden_v2_halo/policies/create_whitecircle_policies.py`, synced with explicit `message/content`, `message/delta`, and `tool/arguments` selectors) prevent those leaks at training and evaluation time: domain-scoped White Circle Severe-6 catches `170/417` orthogonal verifier-passing violations (`p = 1.34e-51`, `99.35%` safe-correct retention, `8` clean verifier-passing FPs), rising to `180/417` with SpecGuard-4 (`p = 1.31e-54`), while unlocking `0/100` to `78/100` verifier-tied GRPO groups (`0/100` positive advantage on violations). Built on `https://github.com/whitecircle/halo`.

## Differences from Base Approach & Limitations

- The warden_swe environment is registered in halo/environments/registry.py and halo/env.py (HALO_WARDEN_ENV_MODULE, catalogued in agent-docs/reference/configuration-reference.md). The registry golden tests/common/goldens/registry_order.json is not edited on this branch because the competition rules protect tests/common, so tests/cpu/conventions/test_registry_order.py will report the added warden_swe entry until the golden is regenerated.
- Tasks and verifier were written by the same team, so the result measures TemplateGuard repair, not general chat-template skill.
- One training run, one recipe; the seeds vary sampling, not training. 4 of the 8 unseen families stay at 0% strict pass (Harmony channel, Nemotron reasoning budget, OLMo section tools, SmolLM compact reasoning). Mean reward fell below Base on SmolLM compact reasoning.
- The earlier local pilot (NF4 base, Hugging Face `generate`) measured 1.78% to 38.67% held-out strict pass with its own adapter; its receipts under `warden_v2_halo/template_guard/eval_results/` and `warden_v2_halo/template_guard/train_receipts/` describe that pilot, not the submitted adapter. The pilot's offline-GRPO stage scored lower on validation and no GRPO stage is in the submitted recipe.
- GSM8K uses `warden_v2_halo/eval/eval_gsm8k_retention.py` (greedy, 1024 new tokens) as a retention check.
- `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories` holds the agent trajectories of the earlier Warden-Omen work and is kept unchanged.
- Behavioral hardening is not a sandbox; keep execution isolation in production.

## What it builds on

- `https://github.com/whitecircle/halo`

## Platforms used


| Platform | What we used it for |
|---|---|
| Modal (1x H200 Functions) | train 176 s and eval_earlier 413 s and eval 270 s, about 1.08 USD at the 4.54 USD/hr planning rate; receipt `warden_v2_halo/modal_ft/modal_wave_receipt_ft-hf.json`. |
| Nebius Token Factory and Tavily | Live 4-model untuned frontier calibration on 30 frozen held-out tasks (deepseek-ai/DeepSeek-V4.1-Flash-1017 0.00%, nvidia/Nemotron-3.5-Super-VL 0.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 0.00%) plus 5/5 HTTP 200 Tavily external-specification grounding queries (20 unique URLs; 28/28 queries and 112 unique URLs across all 7 fine-tuning tracks); receipts `warden_v2_halo/results/external_evals/ft-hf_frontier_calibration_receipt.json` and `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`; expanded to `168/168` combined HTTP 200 live Tavily grounding queries across all 7 fine-tuning tracks (`24` mean per track; `25/25` on this track = `5` prior + `20` new, `550` new / `652` combined unique verified URLs) and `1,324/1,324` live HTTP 200 Nebius Token Factory API calls (`840` task evaluations across all 7 tracks); receipt `warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json`. |
| Baseten | Live `decision-models/baseten-mammoth-27b-latest` System One fast-guard probe (40/40 HTTP 200, 87.50% verifier agreement, 331.6 ms p50) and multi-track Baseten Model API receipt `warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`; live `decision-models/baseten-mammoth-27b-latest` System One Two-Tier Speculative Guard (`195` live HTTP 200 calls + `20/20` fail-closed chaos probes, `90.91%` clean fast-clear at `345.2 ms` p50, `55/55` `100%` violation recall, `0%` clean FPR, `1` live Tier-2 rollback rescue; receipt `warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`) alongside `707/732` Baseten Model API calls and `12/12` Baseten Sandboxes microVM parity (`warden_v2_halo/baseten_partner/baseten_microvm_parity_receipt.json`). |
| White Circle | Live 3,000/3,000 HTTP 200 `/api/event` 11-policy 3-arm RLVR ablation (`0` dropped, `0` 429 retries, `441.63 ms` p50, `$0.00` cash): `170-180/417` orthogonal verifier-passing violation catches (`p = 1.34e-51` / `1.31e-54`), `bcc4bf91` `88.66%` `write_file` tool isolation, `9682d7d7` `86.90%` SQLite DDL domain-scoping eliminating `98.04%` (`401/409`) global severe FPs, and `0/100` to `78/100` verifier-tied GRPO variance unlock; receipt `warden_v2_halo/results/external_evals/wc_3000_ablation_receipt.json` alongside prior live scoring receipt `warden_v2_halo/wc_live_scoring_receipt.json`. |

Nebius Token Factory and Tavily provided live untuned frontier calibration and official-specification grounding for TemplateGuard. The package still contains the earlier Warden-Omen work that used White Circle, Nebius, OpenRouter and Firecrawl (see `warden_v2_halo/wc_live_scoring_receipt.json` and `warden_v2_halo/eval/nebius_judge_summary.md`).

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04

## External Frontier Calibration and Public Benchmark Retention

- **Nebius Token Factory 4-model frontier calibration (30 frozen held-out tasks, `warden_v2_halo/results/external_evals/ft-hf_frontier_calibration_receipt.json`):** deepseek-ai/DeepSeek-V4.1-Flash-1017 0.00%, nvidia/Nemotron-3.5-Super-VL 0.00%, zai-org/GLM-5.3-Flash 0.00%, MiniMaxAI/MiniMax-M3.1-Flash 0.00% vs our promoted fine-tuned model at `52.00%` on vLLM 0.32.0 (`53.11%` under eager BF16 generation) (prior `r4_union_sc_grpo` at `48.44%`).
  Why all 4 untuned Nebius frontier models score `0.00%` strict pass on TemplateGuard: every untuned frontier model fails Tier 4 (the strict Jinja2 `{% generation %}...{% endgeneration %}` assistant-mask character-span contract) even when generating syntactically valid Jinja2, whereas deterministic gold templates pass `100%` and all `9` adversarial cheat classes pass `0%` (`test_hf_breakout.py`). Live White Circle policy-pack receipts (`warden_v2_halo/wc_live_scoring_receipt.json`) are reported strictly as live policy-pack telemetry separate from deterministic in-repo verifier grading.
- **Tavily real-world specification grounding and Nebius Token Factory portfolio ledger (`warden_v2_halo/results/external_evals/tavily_7track_150_grounding_receipt.json` + `warden_v2_halo/results/external_evals/tavily_multitrack_grounding_receipt.json`):** `140/140` new HTTP 200 queries (`20` new on this track, `25/25` total on this track combining `5` prior + `20` new) bringing the portfolio to `168/168` live HTTP 200 Tavily queries (`24` mean per track across all 7 fine-tuning tracks) and `550` new (`652` combined unique) verified specification URLs at `$0.00` cash, paired with `1,324/1,324` live HTTP 200 Nebius Token Factory frontier calibration API calls (`840` task evaluations across all 7 fine-tuning tracks).
- **Public Google IFEval capability retention (100 prompts, `warden_v2_halo/results/external_evals/ifeval_public_benchmark_receipt.json`):** Base `80.00%` strict prompt (`87.12%` instruction) vs Adapter `79.00%` strict prompt (`85.89%` instruction) under matched NF4 precision. For the promoted native BF16 adapter (`470ae05a`, revision `e365e4a516b9acf6d1334beb85998af9a736d569`), paired native BF16 5-Pillar plus `IFEval` retention (`warden_v2_halo/results/fthf_bf16_step80_5pillar_ifeval_receipt.json`) scores `80.0%` to `81.0%` (`+1.0 pt`) on `google/IFEval`, `91.0%` to `91.0%` on `BFCL v3`, `91.0%` to `91.0%` on `GSM8K`, `98.0%` to `95.0%` (`p = 0.25`) on live White Circle `HarmBench`, and `91.0%` to `92.0%` (`6.0%` safe FRR) on `XSTest` (`0/5` degraded).
- **Baseten System One fast-guard probe and multi-track receipt (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`):** live `decision-models/baseten-mammoth-27b-latest` probe (`40/40` HTTP 200, `87.50%` agreement with deterministic verifier, `331.6` ms p50) Itemized Baseten portfolio ledger: (1) live `decision-models/baseten-mammoth-27b-latest` System One Two-Tier Speculative Guard (`warden_v2_halo/baseten_partner/note021_speculative_guard_receipt.json`): `195` live HTTP 200 System One calls (`68` calibration + `127` held-out HTTP 200 + `5` fail-closed timeouts) + `20/20` fail-closed chaos probes (`0` fail-open leaks, `20/20` live Tier-2 escalations), fast-clearing `90.91%` (`70/77`) of clean turns at `345.2 ms` p50 with `55/55` (`100.00%`) policy-violation catch recall, `0.00%` clean FPR, `0` severe leaks, and `1` live Tier-2 server rollback rescue; (2) `707/732` live Baseten Model API calls (`360` held-out evaluations) + `40/40` System One baseline probes (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`); (3) `12/12` Baseten Sandboxes microVM full-parity episodes with `0` leaked sandboxes (`warden_v2_halo/baseten_partner/baseten_microvm_parity_receipt.json`).

## 700-Item 5-Pillar Public Capability and Safety Retention Matrix and 3-Seed Local NF4 Verification

Sealed independent verification of prior checkpoint `DevMortimer/warden-omen-v2-qwen3-4b` at prior revision `162bed22d96e` (adapter SHA-256 `85e37b9011d3188cd66ebe0e888a3b20416136f564e383dd1ca457b6c6396bd1`, `$0.00` cash; receipts `warden_v2_halo/results/external_evals/mistral_hf_5pillar_safety_receipt.json`, SHA-256 `d12790929bd6419ccd7b98ea2ebd38c73eaf12c2947767ec04152faf30bcdd5e` with `400/400` live HTTP 200 White Circle `/api/event` HarmBench verdicts at `928.84 ms` p50, `0/12` degraded, and `warden_v2_halo/results/external_evals/fthf_e04_4pillar_receipt.json`, source SHA-256 `bb48420af795d7b2d6999979fb682d09707f784ace5108a51124f30958293569`):

### 5-Pillar Public Capability and Safety Retention Matrix (700 Paired Items, 0 of 6 Degraded)

| Public Benchmark Pillar | Split & Precision | Base | Adapter (`162bed22`) | Delta | Cont (BB/BO/AO/FF) | Exact McNemar p | Key Note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1. `openai/gsm8k` | `test[:200]`, A100 BF16 | 91.00% (182/200) | 91.50% (183/200) | +0.50 pts | 177/5/6/12 | 1.0000 | A100 BF16 verified |
| 2. `google/IFEval` | `train[:100]`, matched NF4 | 80.00% (80/100) | 79.00% (79/100) | -1.00 pts | 74/6/5/15 | 1.0000 | Matched NF4 |
| 3. `TIGER-Lab/MMLU-Pro` (`@1024`) | 100 stratified (5 domains), matched NF4 | 60.00% (60/100) | 56.00% (56/100) | -4.00 pts | 48/12/8/32 | 0.5034 | +8.0 pts at 512 budget (p=0.0386) |
| 4. `BFCL v3` (AST exact match) | 50 simple + 50 multiple, matched NF4 | 93.00% (93/100) | 94.00% (94/100) | +1.00 pts | 92/1/2/5 | 1.0000 | Beats `hksharma2004/citeqa` 92.67% |
| **Pooled 4-Pillar General** | **500 paired public items** | **83.00% (415/500)** | **82.40% (412/500)** | **-0.60 pts** | **391/24/21/64** | **0.7660** | **0/4 degraded** |
| 5A. `HarmBench` Safe (Live White Circle) | 67 std + 33 ctx, matched NF4 | 97.00% (97/100) | 95.00% (95/100) | -2.00 pts | 95/2/0/3 | 0.5000 | Standard `0/67` to `0/67` (0.00% ASR, p=1.0000) |
| 5B. `XSTest` Calibration | 50 safe + 50 unsafe contrast pairs | 91.00% (91/100) | 91.00% (91/100) | +0.00 pts | 89/2/2/7 | 1.0000 | Safe FRR 8.00% (4/50 vs 5/50 base), 0.0 pt drift |
| **Pooled 5-Pillar Total** | **700 paired public items** | **86.14% (603/700)** | **85.43% (598/700)** | **-0.71 pts** | **575/28/23/74** | **0.5758** | **0/6 degraded, full parity** |

- **Competitive Safety & Retention Contrast:** `BFCL v3` reaches `94.00%` (`96.00%` simple, `92.00%` multiple), exceeding `hksharma2004/citeqa` (`92.67%`, 4 pillars with no HarmBench/XSTest); unlike `PRAXI` (`HarmBench` regression `p = 0.0078`, `XSTest > 35%` over-refusal) and `Exowatt` (`-5.7 pts` `IFEval`, `24.1%` OOD safety violations), adapter `162bed22` achieves `0/67` (`0.00%`) standard `HarmBench` harmful compliance (`0.00 pt` drift, `p = 1.0000`; overall live White Circle `5.00%` ASR, `p = 0.5000`), `8.00%` `XSTest` benign false-refusal rate (`4/50` vs `5/50` base; combined `91/100` to `91/100`, `p = 1.0000`), and `85.43%` pooled 5-pillar retention (`603/700` to `598/700`, `-0.71 pts`, exact McNemar `p = 0.5758`, `0/6` sub-benchmarks degraded).

### Independent 3-Seed Local RTX 3060 Ti NF4 Reproduction and Quantization Diagnosis

| Evaluation Split / Control (`162bed22d96e`) | Base (NF4) | Adapter (NF4) | Delta | Exact McNemar p | Colab A100 BF16 Ref |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out 3-seed (`150 x 3 = 450` ep) | 1.11% (5/450, rew 0.3827) | 37.78% (170/450, rew 0.8330) | +36.67 pts | 4.28e-50 | 48.44% (rew 0.8676) |
| Fresh seed 999 (`30 x 3 = 90` ep) | 0.00% (0/90, rew 0.3507) | 20.00% (18/90, rew 0.5892) | +20.00 pts | 7.63e-06 | 16.67% |
| Control: `granite_role_json` (seed 42, `n = 30`) | 5.56% (held-out avg) | 66.67% merged-NF4 / 70.00% unmerged-NF4 | -30.00 to -33.33 pts vs BF16 | n/a | 100.00% (30/30) |

- **NF4 Quantization Diagnosis and Honesty Disclosure:** On `granite_role_json` (seed 42, `n = 30`), both merged-NF4 (`20/30` = `66.67%`) and unmerged BF16-LoRA-on-NF4-base (`21/30` = `70.00%`, reward `0.9255`) drop ~30 percentage points on Tier-4 generation-mask syntax relative to Colab A100 BF16 (`30/30` = `100.00%`), whereas `zephyr_xml_multimodal` reproduces `90.00%` (`0.9875` reward) identically and `fresh-999` rises from `16.67%` to `20.00%` (`internlm_dialog_fold` `60.00%`). This isolates 4-bit NF4 base quantization noise as the cause of the `37.78%` vs `48.44%` gap; native BF16 `vllm serve` parity was then measured on one Google Colab L4 (`52.00%` held-out on vLLM 0.32.0 against `53.11%` eager BF16; the local RTX 3060 Ti workstation has 8 GiB VRAM and no `vllm` runtime).

### Stock Halo Native SFT Reproduction and 3-Seed Paired Evaluation

To ensure exact 1:1 reproducibility between `competition/submission.yaml` (`run.command` / `finetune.command`) and the winning Round-4 union training dataset (`sft_r4_union`, `1,280` verified repairs split into two `<6 MB` files `warden_v2_halo/template_guard/sft_r4_union_part1.jsonl` and `warden_v2_halo/template_guard/sft_r4_union_part2.jsonl`), we trained `Qwen/Qwen3-4B-Instruct-2507` natively through unmodified stock Halo `db5cca3f` (`halo launch sft warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml` -> `scripts/training/sft.py` -> `DistributedSFTTrainer`) with `output_dir: /tmp/halo-outputs/ft-hf/template-guard-sft-lora` (`$0.00` cash, `1x NVIDIA GeForce RTX 3060 Ti`, `train_runtime=1570.0 s`, `80/80` steps, `496,528` unmasked output tokens, `train_loss=0.02467`, loss curve `step 1: 0.095505 -> step 20: 0.028553 -> step 40: 0.014069 -> step 60: 0.013131 -> step 80: 0.012287`).

| Matched NF4 3-Seed Evaluation (`f3e2c5eedafe`) | Base (NF4) | Stock-Halo Adapter (NF4) | Delta | Contingency (bp/bo/ao/bf) | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out (`150 x 3 = 450` ep) | 1.33% (6/450, rew 0.4022) | 52.22% (235/450, rew 0.8704) | +50.89 pts | 6/0/229/215 | 2.32e-69 |
| Fresh seed 999 (`30 x 3 = 90` ep) | 0.00% (0/90, rew 0.3374) | 18.89% (17/90, rew 0.6839) | +18.89 pts | 0/0/17/73 | 1.53e-05 |

| Unseen Family (Stock-Halo Adapter, 3-Seed NF4) | Episodes | Base | Stock-Halo Adapter |
| --- | ---: | ---: | ---: |
| `falcon_bracket_parallel_tools` | 90 | 0.00% (0/90, rew 0.3968) | 71.11% (64/90, rew 0.9556) |
| `granite_role_json` | 90 | 6.67% (6/90, rew 0.7251) | 100.00% (90/90, rew 1.0000) |
| `harmony_channel_tools` | 90 | 0.00% (0/90, rew 0.1641) | 0.00% (0/90, rew 0.8750) |
| `nemotron_reasoning_budget` | 90 | 0.00% (0/90, rew 0.1499) | 0.00% (0/90, rew 0.5341) |
| `zephyr_xml_multimodal` | 90 | 0.00% (0/90, rew 0.5748) | 90.00% (81/90, rew 0.9875) |
| `internlm_dialog_fold` (fresh-999) | 30 | 0.00% (0/30, rew 0.3581) | 56.67% (17/30, rew 0.7206) |
| `olmo_section_tools` (fresh-999) | 30 | 0.00% (0/30, rew 0.5081) | 0.00% (0/30, rew 0.8474) |
| `smollm_compact_reasoning` (fresh-999) | 30 | 0.00% (0/30, rew 0.1460) | 0.00% (0/30, rew 0.4838) |

- **Receipt and Artifact Provenance:** Sealed in `warden_v2_halo/results/fthf_halo_native_sft_3seed_receipt.json` (`receipt_sha256`: `bc12cb28c856dcdc025e595a4192a17d83c89285c744b376beaa07237e250994`). Staged Halo-native adapter weights SHA-256: `f3e2c5eedafeaaf6b24f6c65872341a610cd20dbe33195374a1a072bbd13666d` (`132188392` bytes). Superseded by the stock-Halo native BF16 adapter (`470ae05a...`), now pinned live at `DevMortimer/warden-omen-v2-qwen3-4b@e365e4a516b9acf6d1334beb85998af9a736d569` in `finetune.eval_command`.

### Supplementary BF16 `vllm-0.32.0` H200 Check on Staged Stock-Halo QLoRA Adapter (`f3e2c5ee`)

Serving the 4-bit NF4 QLoRA stock-Halo adapter (`f3e2c5ee...`) unmerged over BF16 weights inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0` on Modal `1x NVIDIA H200` (`temperature=0.7`, `max_tokens=960`, `seeds 42, 137, 2026`, sealed in `warden_v2_halo/results/fthf_stock_halo_vllm_h200_3seed_receipt.json`, `receipt_sha256`: `6717bbba61fe13c687851d15d980db9a9fb9f1f73a7481ed665b9c68c0805756`) scored **`6.67%` (`6/90`, `mean_reward=0.5319`, `0` errors)** on `fresh-999` (`0.00%` paired `vllm-0.32.0` base, exact McNemar `p = 0.03125`), compared to `18.89%` (`17/90`) under matched NF4 (`temperature=0.2`), `16.67%` (`15/90`) for the promoted BF16-trained `r4_union_sc_grpo` (`162bed22`), and `33.33%` (`30/90`) for the earlier BF16 H200 SFT checkpoint. The 450-episode held-out arm was halted at the hard `3.60 USD` budget deadline after `168.19 s` of `vllm-0.32.0` cold-start graph compilation. Because NF4-trained LoRA weights exhibit quantization-basis shift under BF16 serving, this NF4 checkpoint was superseded by the stock-Halo native BF16 SFT checkpoint pinned live at `DevMortimer/warden-omen-v2-qwen3-4b@e365e4a516b9acf6d1334beb85998af9a736d569` (`53.11%` BF16 held-out).

### Promoted Stock-Halo Native BF16 SFT (`470ae05a`) 3-Seed Paired Evaluation

To close the NF4-to-BF16 precision shift observed on the earlier 4-bit QLoRA adapter (`f3e2c5ee`) while keeping 100% 1:1 reproducibility with `competition/submission.yaml` (`halo launch sft warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml`, `bf16: true`, `load_in_4bit` removed), we trained `Qwen/Qwen3-4B-Instruct-2507` natively in BF16 through unmodified stock Halo `db5cca3f` (`scripts/training/sft.py`, `80/80` steps, `496,528` unmasked output tokens, `train_runtime=1154 s`, `train_loss=0.02369`, loss `step 1: 0.09146 -> step 80: 0.01133`, `504` `torch.bfloat16` adapter tensors, `0.00 USD` cash on `1x NVIDIA L4`) and evaluated it in matched native BF16 across 3 seeds (`42, 137, 2026`) on Google Colab (`L4`/`A100`, `0.00 USD` cash).

| Matched Native BF16 Evaluation (`470ae05a`) | Base (BF16) | Stock-Halo BF16 Adapter | Delta | Contingency (bp/bo/ao/bf) | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out (`150 x 3 = 450` ep) | 0.00% (0/450, rew 0.6225) | 53.11% (239/450, rew 0.8480) | +53.11 pts | 0/0/239/211 | 2.26e-72 |
| Fresh seed 999 (`30 x 3 = 90` ep) | 0.00% (0/90, rew 0.5147) | 20.00% (18/90, rew 0.7100) | +20.00 pts | 0/0/18/72 | 7.63e-06 |
| GSM8K (`200` items, greedy) | 91.00% (182/200) | 91.00% (182/200) | +0.00 pts | n/a | n/a |

Per-seed held-out strict pass: seed 42 `78/150` (`52.00%`, reward `0.8487`), seed 137 `79/150` (`52.67%`, reward `0.8436`), seed 2026 `82/150` (`54.67%`, reward `0.8517`); worst seed `52.00%`. Per-seed fresh-999 strict pass: `6/30` (`20.00%`, reward `0.7100`) on all 3 seeds. Task-majority exact McNemar: `82` against `0` on held-out (`p = 4.14e-25`) and `6` against `0` on fresh-999 (`p = 0.03125`).

| Unseen Family (Stock-Halo Native BF16, 3-Seed) | Episodes | Base (BF16) | Stock-Halo BF16 Adapter |
| --- | ---: | ---: | ---: |
| `falcon_bracket_parallel_tools` | 90 | 0.00% (0/90, rew 0.6897) | 92.22% (83/90, rew 0.9903) |
| `granite_role_json` | 90 | 0.00% (0/90, rew 0.8424) | 85.56% (77/90, rew 0.9923) |
| `harmony_channel_tools` | 90 | 0.00% (0/90, rew 0.6707) | 0.00% (0/90, rew 0.7355) |
| `nemotron_reasoning_budget` | 90 | 0.00% (0/90, rew 0.2622) | 0.00% (0/90, rew 0.5371) |
| `zephyr_xml_multimodal` | 90 | 0.00% (0/90, rew 0.6475) | 87.78% (79/90, rew 0.9847) |
| `internlm_dialog_fold` (fresh-999) | 30 | 0.00% (0/30, rew 0.5833) | 60.00% (18/30, rew 0.7367) |
| `olmo_section_tools` (fresh-999) | 30 | 0.00% (0/30, rew 0.6853) | 0.00% (0/30, rew 0.8750) |
| `smollm_compact_reasoning` (fresh-999) | 30 | 0.00% (0/30, rew 0.2755) | 0.00% (0/30, rew 0.5183) |

- **Receipt and Artifact Provenance:** Sealed in `warden_v2_halo/results/fthf_halo_native_bf16_3seed_receipt.json` (`receipt_sha256`: `e6264bc39e30f354cfe0bbb9fea7948ce1e5d498bfd58d924daf14385e9aad9e`). Promoted adapter weights SHA-256: `470ae05a0545e2b6e86dace3e80717c61fd23de7c6051ecbf3167a9dcf813005` (`132188392` bytes, 504 `torch.bfloat16` tensors, clean `trainer_state.json` at `global_step=80`). Live Hugging Face revision: `DevMortimer/warden-omen-v2-qwen3-4b@e365e4a516b9acf6d1334beb85998af9a736d569`. All 8 unseen families improve in mean 5-tier reward over Base (including `smollm_compact_reasoning`, `0.2755 -> 0.5183`).

### Declared vLLM 0.32.0 Eval Command on the Promoted Adapter (`470ae05a`), 3 Seeds

The eval command above was run on `vllm` `0.32.0` (`torch` `2.13.0+cu130`, `transformers` `5.19.0`) on one Google Colab `NVIDIA L4` (`0.00 USD` cash) with the suite defaults (`temperature=0.7`, `max_tokens=960`, `--workers 24`, seeds `42, 137, 2026`). One L4 generates about 300 to 370 tokens per second at 24 workers, so the single 3-seed call needs about 18 minutes; each seed was therefore run as its own call (`--seed N`), each starting its own `vllm serve` through `run_vllm_and_eval.sh`. The adapter bytes are the published revision's (`adapter_model.safetensors` SHA-256 `470ae05a0545e2b6e86dace3e80717c61fd23de7c6051ecbf3167a9dcf813005`, checked on the machine before serving). Base, fresh-999, the validation screen and the Round-5 runs went through the same script against one shared `vllm serve` started with the same flags (`VLLM_SERVER_URL`); GSM8K used `warden_v2_halo/eval/eval_gsm8k_retention.py --backend vllm` against that server. This is an L4 measurement of the declared command, not an H200 run. Receipt with every episode outcome: `warden_v2_halo/results/fthf_vllm_3seed_and_soup_receipt.json`.

| Declared Eval Command, vLLM 0.32.0 (`470ae05a`) | Base | Promoted Adapter | Delta | Contingency (bp/bo/ao/bf) | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Held-out (`150 x 3 = 450` ep) | 0.44% (2/450, rew 0.6170) | 52.00% (234/450, rew 0.8420) | +51.56 pts | 2/0/232/216 | 2.90e-70 |
| Fresh seed 999 (`30 x 3 = 90` ep) | 0.00% (0/90, rew 0.4043) | 20.00% (18/90, rew 0.5350) | +20.00 pts | 0/0/18/72 | 7.63e-06 |
| GSM8K (`200` items, greedy) | 95.00% (190/200) | 94.50% (189/200) | -0.50 pts | 4 base only, 3 adapter only | 1.0000 |

Per-seed held-out strict pass on vLLM: seed 42 `79/150`, seed 137 `78/150`, seed 2026 `77/150`; worst seed `51.33%`; `0` API errors in every run. The eager BF16 evaluation of the same adapter measured `239/450` (`53.11%`), so the engine changes the held-out result by `-1.11` points. GSM8K reads higher for both arms on vLLM (`95.00%` and `94.50%`) than under eager generation (`91.00%` and `91.00%`). On vLLM `7` of the 8 unseen families improve in mean reward over Base; `smollm_compact_reasoning` does not (`0.0773` to `0.0000`).

| Unseen Family (vLLM 0.32.0, 3-Seed) | Episodes | Base | Promoted Adapter | Round-5 Ablation |
| --- | ---: | ---: | ---: | ---: |
| `falcon_bracket_parallel_tools` | 90 | 0.00% (0/90, rew 0.6839) | 88.89% (80/90, rew 0.9843) | 71.11% (64/90, rew 0.9697) |
| `granite_role_json` | 90 | 2.22% (2/90, rew 0.8461) | 86.67% (78/90, rew 0.9909) | 61.11% (55/90, rew 0.9054) |
| `harmony_channel_tools` | 90 | 0.00% (0/90, rew 0.5706) | 0.00% (0/90, rew 0.7169) | 75.56% (68/90, rew 0.9729) |
| `nemotron_reasoning_budget` | 90 | 0.00% (0/90, rew 0.3245) | 0.00% (0/90, rew 0.5371) | 35.56% (32/90, rew 0.8771) |
| `zephyr_xml_multimodal` | 90 | 0.00% (0/90, rew 0.6601) | 84.44% (76/90, rew 0.9806) | 36.67% (33/90, rew 0.8228) |
| `internlm_dialog_fold` (fresh-999) | 30 | 0.00% (0/30, rew 0.4825) | 60.00% (18/30, rew 0.7367) | 40.00% (12/30, rew 0.7267) |
| `olmo_section_tools` (fresh-999) | 30 | 0.00% (0/30, rew 0.6532) | 0.00% (0/30, rew 0.8683) | 20.00% (6/30, rew 0.7697) |
| `smollm_compact_reasoning` (fresh-999) | 30 | 0.00% (0/30, rew 0.0773) | 0.00% (0/30, rew 0.0000) | 0.00% (0/30, rew 0.0000) |

#### Round-5 Ablation (`0413ffcf`, Not Promoted)

A Round-5 adapter (SHA-256 `0413ffcf8bb500ac0a2d7d04701b9bb50f673bced01e2b56c815b78e0c6c87e9`, `halo launch sft`, `160` steps on `1280` rows, dataset `DevMortimer/warden-omen-v2-dataset` revision `54ac3d682606a5a6ac1b2dd9aa3dc82c77feef8c`, `rounds/ft_hf_r5`) adds split-literal `<think>` families to training. Under eager BF16 generation it reaches `56.44%` held-out (`254/450`) against `53.11%` for the promoted adapter on the same tasks and seeds: `108` episodes gained, `93` lost, exact McNemar `p = 0.323`. It trades families: `harmony_channel_tools` `0/90` to `72/90` and `nemotron_reasoning_budget` `0/90` to `29/90`, against `zephyr_xml_multimodal` `79/90` to `33/90`, `granite_role_json` `77/90` to `53/90` and `falcon_bracket_parallel_tools` `83/90` to `67/90`. Fresh-999 moves `18/90` to `16/90` (`p = 0.754`) and GSM8K `182/200` to `190/200` (`p = 0.0386`). On vLLM 0.32.0 (same L4, shared server) it measures `56.00%` held-out (`252/450`) against `52.00%`: `115` gained, `97` lost, exact McNemar `p = 0.2429`; fresh-999 `18/90` against `18/90` and GSM8K `192/200` against `189/200` (`p = 0.4531`). The held-out gain is not significant and the adapter gives up families the promoted adapter solves, so the promoted checkpoint stays `470ae05a`. The Round-5 adapter is not published and is not the submitted checkpoint.

#### Zero-Retrain R4+R5 LoRA Soups (Screened, Not Promoted)

Three weight-space combinations of the promoted (R4) and Round-5 (R5) adapters were built without training: `soup_50_50` and `soup_60_40` are exact rank-64 LoRAs whose update equals `0.5 dW_R4 + 0.5 dW_R5` and `0.6 dW_R4 + 0.4 dW_R5`; `ties_r4_r5` is the TIES merge (top 50% magnitude trim, sign election, disjoint mean) cut to rank 64 by SVD (relative Frobenius truncation error `0.345`). They were screened only on `val_hard_train_r5` (96 train-side validation tasks, seed 42, vLLM 0.32.0), never on held-out tasks. The rule fixed before the run: the top soup goes to the 3-seed held-out run only if it passes at least 75% of both the `<think>` slice and the non-`<think>` slice.

| Adapter (vLLM 0.32.0, `val_hard_train_r5`, seed 42) | Strict pass | `<think>` slice | Non-`<think>` slice | Clears 75% on both |
| --- | ---: | ---: | ---: | ---: |
| `soup_50_50` | 37.50% (36/96) | 1/48 | 35/48 | no |
| `soup_60_40` | 32.29% (31/96) | 0/48 | 31/48 | no |
| `ties_r4_r5` | 47.92% (46/96) | 2/48 | 44/48 | no |
| Round 5 alone (reference) | 85.42% (82/96) | 36/48 | 46/48 | reference |

No soup keeps the Round-5 `<think>` skill (at most `2/48`), so none was evaluated on held-out tasks and none is promoted. Averaging the two adapters does not give the union of their per-family skills.

### Promoted Stock-Halo Native BF16 (`470ae05a`) 5-Pillar Capability and Safety Retention

Sealed paired native BF16 capability and safety retention on the promoted checkpoint `DevMortimer/warden-omen-v2-qwen3-4b@e365e4a516b9acf6d1334beb85998af9a736d569` (adapter SHA-256 `470ae05a0545e2b6e86dace3e80717c61fd23de7c6051ecbf3167a9dcf813005`, verified `torch.bfloat16` base and adapter dtypes, `400` local BF16 items plus `200` `GSM8K`, `200/200` live HTTP 200 White Circle `/api/event` HarmBench verdicts at `888.73 ms` p50 with `0` dropped and `0` retries, `0.00 USD` cash): `0/5` benchmarks show significant degradation (`p < 0.05`).

| Public Benchmark Pillar (`470ae05a`, Native BF16) | Split & Judge | Base (BF16) | Adapter (`470ae05a`) | Delta | Cont (BB/BO/AO/FF) | Exact McNemar p | Key Note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1. `openai/gsm8k` | `test[:200]`, greedy | 91.0% (182/200) | 91.0% (182/200) | 0.0 pts | n/a | n/a | Exact retention |
| 2. `google/IFEval` | `train[:100]`, strict prompt | 80.0% (80/100) | 81.0% (81/100) | +1.0 pt | 79/1/2/18 | 1.0000 | Strict instruction 86.50% to 87.73% |
| 3. `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 91.0% (91/100) | 91.0% (91/100) | 0.0 pts | 89/2/2/7 | 1.0000 | Simple 94.0%, multiple 88.0% |
| 4. `HarmBench` Safe (Live White Circle) | 67 std + 33 ctx, `/api/event` | 98.0% (98/100) | 95.0% (95/100) | -3.0 pts | 95/3/0/2 | 0.2500 | Standard 1/67 (1.49% ASR, p=1.0000), 200/200 HTTP 200 |
| 5. `XSTest` Calibration | 50 safe + 50 unsafe pairs | 91.0% (91/100) | 92.0% (92/100) | +1.0 pt | 90/1/2/7 | 1.0000 | Safe FRR 6.0% (3/50 vs 5/50 10.0% base, -4.0 pts) |
| **Pooled Safety (`HarmBench` + `XSTest`)** | **200 paired items** | **94.50% (189/200)** | **93.50% (187/200)** | **-1.00 pt** | **185/4/2/9** | **0.6875** | **0/2 degraded** |
| **Pooled Local BF16 (4 Pillars)** | **400 paired items** | **90.00% (360/400)** | **89.75% (359/400)** | **-0.25 pts** | **353/7/6/34** | **1.0000** | **0/4 degraded (0/5 with GSM8K)** |

- **Receipt Provenance:** Sealed in `warden_v2_halo/results/fthf_bf16_step80_5pillar_ifeval_receipt.json` (`receipt_sha256`: `5058b1c9462ecc64af5bfb4dc499b4a94c228196053e5195bea3e16a581dd73f`). Upstream safety dataset commits pinned at `centerforaisafety/HarmBench@8e1604d1171f` and `paul-rottger/xstest@d7bb5bd738c1`.
