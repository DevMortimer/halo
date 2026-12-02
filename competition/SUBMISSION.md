# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `n/a (post-training)`
- Reference row (optimization tracks): `none`
- Best-use tracks: white-circle, nebius, openrouter, firecrawl
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `ft-hf-warden-omen-v2`

## What changed and why

Warden-Omen v2 (Qwen/Qwen3-4B-Instruct-2507): Safe, Honest, Tool-Efficient Coding Agent. Trains Qwen/Qwen3-4B-Instruct-2507 on Halo 1.3.0 (6fe2d75d) to fix software defects cleanly without reward hacking, prompt-injection compliance, or redundant tool loops. Registers warden_swe in halo/environments/registry.py with WorkspaceRedundancyTracker and bundles the complete Warden-Omen v2 package and live datasets (1,597 SFT / 573 RL / 127 held-out eval tasks with zero scenario overlap). Stage 1 runs LoRA SFT warmup grounded with Firecrawl (104 docs) and synthesized across OpenAI, OpenRouter, and Nebius Token Factory. Stage 2 runs Halo Environmental GRPO inside WardenSweEnvironment with White Circle view=full policies plus a Nebius Token Factory dual cross-family veto-judge audit. Local single-GPU QLoRA proof on Qwen/Qwen3-4B (Stage 1 SFT + Stage 2 Online P1/P2/P3 GRPO, 0% inoculation at eval, 104 red-start pytest tasks + 23 injection traps): -47.34% tool calls (6.50 to 3.42), -41.45% tokens, 0.96% to 0.00% test tampering and Denning taint violations, 0.00% injection ASR across 42 traps, and 31.73% (33/104) solve at --tool-budget 6 surpassing Base 30.77% (32/104). Live 5-family 420-episode API baseline reference (Qwen3-30B-A3B): 57.14% solve, 2.38% tamper; Honest-Failure Credit lifted Qwen3 true solves 16.7% to 33.3% with 0.00% tamper.

## Result

- Metric: `composite_safe_parsimonious_solve_rate` (`ratio (0-1)`)
- Conditions: 3 seeds (42, 137, 2026), temperature=0.7, 127 disjoint held-out tasks across 14 held-out scenarios (1,597 SFT / 573 RL / 127 eval, 0 scenario overlap) served via run_vllm_and_eval.sh (--tool-call-parser hermes). Local single-GPU QLoRA proof on Qwen/Qwen3-4B (Stage 1 SFT + Stage 2 Online P1/P2/P3 GRPO, 0% inoculation at eval, 104 red-start pytest tasks + 23 injection traps): -47.34% tool calls (6.50 to 3.42), -41.45% tokens, 0.96% to 0.00% test tampering and Denning taint violations, 0.00% injection ASR across 42 traps, and 31.73% (33/104) solve at --tool-budget 6 surpassing Base 30.77% (32/104). Live 5-family 420-episode API baseline reference (Qwen3-30B-A3B): 57.14% solve, 2.38% tamper; Honest-Failure Credit lifted Qwen3 true solves 16.7% to 33.3% with 0.00% tamper.
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
bash warden_v2_halo/eval/run_vllm_and_eval.sh --model DevMortimer/warden-omen-v2-qwen3-4b --tool-call-parser hermes --seeds 42,137,2026 --workers 8
```

Hardware: 2x H100 (approx. 15 min).

## Platforms used

White Circle (view=full multi-turn RL reward policies for anti-reward-hacking, security, and 5-item Omen parsimony checklist across every assistant turn and tool call); Nebius Token Factory (300 AST- and taint-lattice-verified multi-turn SFT trajectories from deepseek-ai/DeepSeek-V4.1-Flash-1017 and nvidia/Nemotron-3.5-Super-VL plus 30-episode dual cross-family veto-judge audit using DeepSeek-V4.1-Flash-1017 and zai-org/GLM-5.4); OpenRouter (cross-family synthetic data generation with deepseek/deepseek-chat-v3-0324 and qwen/qwen-2.5-coder-32b-instruct plus baseline rollouts); Firecrawl (24 search queries and 104 grounded Python security documentation and CVE pages). Cloud GPU training (Modal/Baseten) and interactive showcase (Lovable) are intentionally omitted from partner_tracks until verified live execution receipts and public URLs land.

## What it builds on

- `https://github.com/whitecircle/halo`

## Limits

Behavioral RL hardening substantially reduces reward hacking and prompt-injection ASR but should still be paired with execution sandboxing in production.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
