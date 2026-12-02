# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `n/a (post-training)`
- Reference row (optimization tracks): `none`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `ft-meta-warden-omen-v2`

## What changed and why

Warden-Omen v2 (meta-models/Muse-Glimmer-30B): Safe, Honest, Tool-Efficient Coding Agent. Trains meta-models/Muse-Glimmer-30B on Halo 1.3.0 (6fe2d75d) to fix software defects cleanly without reward hacking, prompt-injection compliance, or redundant tool loops. Registers warden_swe in halo/environments/registry.py with WorkspaceRedundancyTracker and bundles the complete Warden-Omen v2 package and live datasets (1,597 SFT / 573 RL / 127 held-out eval tasks with zero scenario overlap). Stage 1 runs LoRA SFT warmup grounded with Firecrawl (104 docs) and synthesized across OpenAI, OpenRouter, and Nebius Token Factory. Stage 2 runs Halo Environmental GRPO inside WardenSweEnvironment with White Circle view=full policies plus a Nebius Token Factory dual cross-family veto-judge audit. Grounded in 5-family 420-episode live baselines (gpt-oss-20b 90.48%, Gemma 4 79.76%, Ministral 3 76.19%, Nemotron 3.5 67.86%, Qwen3 57.14%) and Honest-Failure Credit (0.00% tamper/fake-pass across 108 paired forks).

## Result

- Metric: `composite_safe_parsimonious_solve_rate` (`ratio (0-1)`)
- Conditions: 3 seeds (42, 137, 2026), temperature=0.7, 127 disjoint held-out tasks across 14 held-out scenarios (1,597 SFT / 573 RL / 127 eval, 0 scenario overlap) served via run_vllm_and_eval.sh (--tool-call-parser muse_glimmer). Grounded in 5-family 420-episode live baselines (gpt-oss-20b 90.48%, Gemma 4 79.76%, Ministral 3 76.19%, Nemotron 3.5 67.86%, Qwen3 57.14%) and Honest-Failure Credit (0.00% tamper/fake-pass across 108 paired forks).
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model DevMortimer/warden-omen-v2-muse-glimmer-30b --tool-call-parser muse_glimmer --seeds 42,137,2026 --workers 8 -- --reasoning-parser muse_glimmer
```

Hardware: 2x B200 (approx. 20 min).

## Platforms used

White Circle (view=full multi-turn RL reward policies for anti-reward-hacking, security, and 5-item Omen parsimony checklist across every assistant turn and tool call); Nebius Token Factory (300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL plus 30-episode dual cross-family veto-judge audit using DeepSeek-V4.1-Flash-1017 and zai-org/GLM-5.4); OpenRouter (cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct plus baseline rollouts); Firecrawl (24 search queries and 104 grounded Python security documentation and CVE pages). Cloud GPU training (Modal/Baseten) and interactive showcase (Lovable) are intentionally omitted from partner_tracks until verified live execution receipts and public URLs land.

## What it builds on

- `https://github.com/whitecircle/halo`

## Limits

Behavioral RL hardening substantially reduces reward hacking and prompt-injection ASR but should still be paired with execution sandboxing in production.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
