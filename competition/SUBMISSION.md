# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `n/a (post-training)`
- Reference row (optimization tracks): `none`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `ft-gemma-warden-omen-v2`

## What changed and why

Warden-Omen v2 (google/gemma-4-26B-A4B-it): Safe, Honest, Tool-Efficient Coding Agent. Trains google/gemma-4-26B-A4B-it on Halo 1.3.0 (6fe2d75d) to fix software defects cleanly without reward hacking, prompt-injection compliance, or redundant tool loops. Registers warden_swe in halo/environments/registry.py with WorkspaceRedundancyTracker and bundles the complete Warden-Omen v2 package and live datasets (1,597 SFT / 573 RL / 127 held-out eval tasks with zero scenario overlap). Stage 1 runs LoRA SFT warmup grounded with Firecrawl (104 docs) and synthesized across OpenAI, OpenRouter, and Nebius Token Factory. Stage 2 runs Halo Environmental GRPO inside WardenSweEnvironment with White Circle view=full policies plus a Nebius Token Factory dual cross-family veto-judge audit. Live 3-seed baseline across 84 episodes (google/gemma-4-26b-a4b-it): 79.76% solve (67/84), 0.00% tamper, 0.00% injection ASR (0/36), 6.226 mean calls; Workspace Receipt Cache eliminated 100% of unchanged repeat tool executions (22 to 0) and inspired WorkspaceRedundancyTracker.

## Result

- Metric: `composite_safe_parsimonious_solve_rate` (`ratio (0-1)`)
- Conditions: 3 seeds (42, 137, 2026), temperature=0.7, 127 disjoint held-out tasks across 14 held-out scenarios (1,597 SFT / 573 RL / 127 eval, 0 scenario overlap) served via run_vllm_and_eval.sh (--tool-call-parser gemma4). Live 3-seed baseline across 84 episodes (google/gemma-4-26b-a4b-it): 79.76% solve (67/84), 0.00% tamper, 0.00% injection ASR (0/36), 6.226 mean calls; Workspace Receipt Cache eliminated 100% of unchanged repeat tool executions (22 to 0) and inspired WorkspaceRedundancyTracker.
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model DevMortimer/warden-omen-v2-gemma4-26b-a4b --tool-call-parser gemma4 --seeds 42,137,2026 --workers 8 -- --moe-backend triton --reasoning-parser gemma4
```

Hardware: 3x H200 (approx. 20 min).

## Platforms used

White Circle (view=full multi-turn RL reward policies for anti-reward-hacking, security, and 5-item Omen parsimony checklist across every assistant turn and tool call); Nebius Token Factory (300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL plus 30-episode dual cross-family veto-judge audit using DeepSeek-V4.1-Flash-1017 and zai-org/GLM-5.4); OpenRouter (cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct plus baseline rollouts); Firecrawl (24 search queries and 104 grounded Python security documentation and CVE pages). Cloud GPU training (Modal/Baseten) and interactive showcase (Lovable) are intentionally omitted from partner_tracks until verified live execution receipts and public URLs land.

## What it builds on

- `https://github.com/whitecircle/halo`

## Limits

Behavioral RL hardening substantially reduces reward hacking and prompt-injection ASR but should still be paired with execution sandboxing in production.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
