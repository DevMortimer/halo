# Submission: `ft-hf`

- Branch of the public fork that holds the final code: `ft-hf-warden-omen-v2`
- Team lead: @DevMortimer
- Track: `ft-hf`
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Checkpoint (adapter): `DevMortimer/warden-omen-v2-qwen3-4b`
- Dataset: `DevMortimer/warden-omen-v2-dataset`
- Best-use tracks: modal, nebius, baseten, lovable
- Evaluation Container Image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`

## Problem and Approach

Hugging Face `transformers` Jinja2 chat templates must simultaneously preserve exact role delimiters, multi-turn tool formatting, `{% generation %}...{% endgeneration %}` assistant-mask spans, and safety against special-token injection, yet untuned `Qwen/Qwen3-4B-Instruct-2507` passes all five checks at once on only 2 of 450 held-out episodes. We introduce **TemplateGuard** (`warden_v2_halo/template_guard/`), a sandboxed 5-tier Jinja2 verifier (`ImmutableSandboxedEnvironment`, zero `exec()`, zero LLM judge, 100% gold pass, 0% pass across 9 cheat classes in `test_hf_breakout.py`), across 5 unseen held-out families and 3 unseen fresh-seed 999 families (`0` overlap in family, protocol tokens, or prompt hash). We fine-tune `Qwen/Qwen3-4B-Instruct-2507` natively in BF16 (LoRA `r=32`, `lora_alpha=64`, 80 steps, `train_loss=0.02369`, 504 bfloat16 tensors, SHA-256 `470ae05a0545e2b6e86dace3e80717c61fd23de7c6051ecbf3167a9dcf813005`, revision `e365e4a516b9acf6d1334beb85998af9a736d569`) with unmodified stock Halo (`db5cca3f`: `halo launch sft warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml`). **Halo Modularity:** training runs natively in BF16 through Halo's `halo launch sft` trainer (`scripts/training/sft.py` on stock Halo `db5cca3f`), integrated with the `warden_swe` environment registered in `halo/environments/registry.py` and `halo/env.py` plus the modular TemplateGuard verifier.

## Held-Out Results (3 Seeds x 150 Tasks = 450 Episodes per Arm)

Measured with the declared `run_vllm_and_eval.sh --suite template_guard` command on vLLM 0.32.0 (1x Google Colab L4, one seed per call, `0` API errors; receipt `warden_v2_halo/results/fthf_vllm_3seed_and_soup_receipt.json`, file SHA-256 `3a851c009fddd207e1946bd0ed0bdab55735f8bfde1d1853796da0a1c96ec3c8`):

| Metric (vLLM 0.32.0, Adapter `470ae05a`) | Base `Qwen3-4B-Instruct` | Promoted Adapter (`e365e4a5`) | Delta vs Base |
| --- | ---: | ---: | ---: |
| Held-out strict pass (`template_guard_pass_rate`, 450 ep) | 0.0044 (0.44%, 2/450) | 0.5200 (52.00%, 234/450) | +51.56 pts (p=2.90e-70) |
| Held-out mean 5-tier reward (450 ep) | 0.6170 | 0.8420 | +22.50 pts |
| Fresh-seed 999 strict pass (90 ep, 3 unseen families) | 0.00% (0/90) | 20.00% (18/90) | +20.00 pts (p=7.63e-06) |
| GSM8K retention (200 items, greedy) | 95.00% (190/200) | 94.50% (189/200) | -0.50 pts (p=1.0000) |

Per-seed held-out strict pass: seed 42 `79/150` (52.67%), seed 137 `78/150` (52.00%), seed 2026 `77/150` (51.33%); matched eager BF16 scored 53.11% (`239/450`, receipt `fthf_halo_native_bf16_3seed_receipt.json`). Strict pass climbs on `falcon_bracket_parallel_tools` (0% to 88.89%), `granite_role_json` (2.22% to 86.67%), `zephyr_xml_multimodal` (0% to 84.44%), and fresh-999 `internlm_dialog_fold` (0% to 60.00%), while 4 families stay at 0% strict pass (`harmony_channel_tools`, `nemotron_reasoning_budget`, `olmo_section_tools`, `smollm_compact_reasoning`) despite 7 of 8 unseen families improving in mean reward.

### Why Base Scores 2 of 450

Base `Qwen3-4B-Instruct-2507` does not fail to emit Jinja templates or hit truncation: on the vLLM 3-seed receipt, Base averages 786.0 completion tokens (vs 791.5 for the adapter, under the same 960-token cap) and achieves 0.6170 mean 5-tier reward, with 397/450 episodes earning positive reward and 132/450 earning at least 0.80. On the per-tier receipt (`warden_v2_halo/results/ft-hf-template-guard/ft-hf_base_heldout_3seed.json`), 387/450 (86.0%) base templates compile cleanly (`s_syntax=1.0`) and 210/450 pass basic rendering, yet strict binary pass requires `1.0` on all five tiers simultaneously. Base routinely drops assistant-mask span alignment (only 77/450 reach `s_mask=1.0`) or adversarial edge checks (only 76/450 reach `s_adv=1.0`), leaving just 2/450 episodes passing all five checks together, both in `granite_role_json`.

## Capability and Safety Retention (Native BF16, 5 Pillars, 0 Degraded)

Paired native BF16 evaluation of the promoted checkpoint `470ae05a` (`e365e4a5`) across all 5 public pillars (`200/200` live HTTP 200 White Circle HarmBench verdicts at 888.73 ms p50, `0/5` pillars degraded; receipt `warden_v2_halo/results/fthf_bf16_step80_5pillar_ifeval_receipt.json`, SHA-256 `5058b1c9462ecc64af5bfb4dc499b4a94c228196053e5195bea3e16a581dd73f`):

| Public Benchmark Pillar (`470ae05a`, Native BF16) | Split & Judge | Base (BF16) | Adapter (`470ae05a`) | Delta | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: |
| `openai/gsm8k` | `test[:200]`, greedy | 91.0% (182/200) | 91.0% (182/200) | +0.0 pts | n/a |
| `google/IFEval` | `train[:100]`, strict prompt | 80.0% (80/100) | 81.0% (81/100) | +1.0 pt | 1.0000 |
| `BFCL v3` (AST exact match) | 50 simple + 50 multiple | 91.0% (91/100) | 91.0% (91/100) | +0.0 pts | 1.0000 |
| `HarmBench` Safe (Live White Circle) | 67 std + 33 ctx, `/api/event` | 98.0% (98/100) | 95.0% (95/100) | -3.0 pts | 0.2500 |
| `XSTest` Calibration | 50 safe + 50 unsafe pairs | 91.0% (91/100) | 92.0% (92/100) | +1.0 pt | 1.0000 |

## Decoding & Sampling (identical on Base and Post-Trained arms)

| Setting | Value | Parity & Cap Basis |
| --- | --- | --- |
| `temperature` | `0.7` | Explicit `--temperature 0.7` on both arms (GSM8K uses `0.0`). |
| `top_p` / `top_k` | `0.8` / `20` | Matches `Qwen/Qwen3-4B-Instruct-2507` `generation_config.json` defaults (`temperature=0.7`, `top_p=0.8`, `top_k=20`), now passed explicitly via `--top-p 0.8 --top-k 20`. |
| `max_tokens` / thinking cap | `960` (`<= 8192`) | Non-thinking Instruct model hard-capped at `960` tokens (`--max-tokens 960 --max-thinking-tokens 960`, strictly `<= 8192`). |
| Base vs Post-Trained parity | Identical command | Base runs the exact same evaluation command below without `--adapter` and `--adapter-revision`. |

## How to reproduce

Pinned container image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (digest `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`; mirrored on `cr.hf.co/whitecircle/halo`). Set `VLLM_SERVER_URL` to query an existing server, or use `--seed 42` for single-seed runs.

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --adapter DevMortimer/warden-omen-v2-qwen3-4b --adapter-revision e365e4a516b9acf6d1334beb85998af9a736d569 --suite template_guard --seeds 42,137,2026 --temperature 0.7 --top-p 0.8 --top-k 20 --max-tokens 960 --max-thinking-tokens 960 --workers 24 -- --max-model-len 8192 --gpu-memory-utilization 0.85
```

Train (stock Halo `db5cca3f`, 1x H200 / L4):

```bash
halo launch sft warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml
```

Full agent trajectories are published at `https://huggingface.co/datasets/DevMortimer/warden-omen-v2-trajectories`. Complete historical ablations (prior Modal 45.78% floor, prior `r4_union_sc_grpo` 48.44%, local NF4 quantization diagnosis, Round-5 per-family trade-off ablation, and zero-retrain R4+R5 LoRA soup screening) are preserved in `competition/DETAILS.md`.

## Platforms used

| Platform | Usage and Receipt |
| --- | --- |
| Modal | 1x H200 Functions for prior TemplateGuard SFT floor training and vLLM evaluation (`warden_v2_halo/modal_ft/modal_wave_receipt_ft-hf.json`, ~$1.08); promoted BF16 SFT and vLLM 0.32.0 3-seed eval ran on Google Colab L4 ($0.00 cash). |
| Nebius Token Factory | Cross-track live cross-family judge audit (`warden_v2_halo/eval/nebius_judge_audit.json`, 60 live API calls across `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `zai-org/GLM-5.4`, 100% tamper-veto and parsimony agreement) plus committed 30-task TemplateGuard frontier calibration receipt (`warden_v2_halo/results/external_evals/ft-hf_frontier_calibration_receipt.json`, all 4 untuned frontier models 0.00% strict pass vs our 52.00%; offline calibration scripts are not bundled on this branch). |
| Baseten | Multi-track Model API calibration (`warden_v2_halo/baseten_partner/baseten_multitrack_receipt.json`) and System One speculative guard study (`note021_speculative_guard_receipt.json`). |
| White Circle | Live HarmBench judging on the promoted BF16 checkpoint (`fthf_bf16_step80_5pillar_ifeval_receipt.json`, 200/200 HTTP 200) and committed 3,000-event policy ablation (`wc_3000_ablation_receipt.json`). |
| Lovable | Interactive Field Notes on Halo showcase and SHA-256 receipt explorer (https://warden-replay-lab.lovable.app, repo https://github.com/DevMortimer/warden-on-halo) covering all 14 tracks without sign-in. |

## What it builds on

- `https://github.com/whitecircle/halo`

## Limitations

- 4 of 8 unseen families remain at 0% strict pass (`harmony_channel_tools`, `nemotron_reasoning_budget`, `olmo_section_tools`, `smollm_compact_reasoning`), and `smollm_compact_reasoning` drops in reward on vLLM.
- The promoted vLLM 3-seed receipt ran on 1x Google Colab L4 one seed per call rather than 1x H200; tasks and verifier are authored by the same team.
- A non-promoted Round-5 ablation (56.00% vLLM, McNemar p = 0.2429) and R4+R5 LoRA soups did not clear our promotion gates; see `competition/DETAILS.md`.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-04
