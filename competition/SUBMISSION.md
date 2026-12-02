# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `n/a (post-training)`
- Reference row (optimization tracks): `none`
- Best-use tracks: white-circle, modal, baseten, nebius, openrouter, firecrawl, lovable
- Team lead: @DevMortimer
- Branch of the public fork that holds the final code: `ft-gemma-warden-omen-v2`

## What changed and why

Warden-Omen v2 (google/gemma-4-26B-A4B-it): Safe, Honest, Tool-Efficient Coding Agent. Trains google/gemma-4-26B-A4B-it on stock Halo 1.3.0 to fix code cleanly without cheating, getting hijacked, or wasting tool calls. Stage 1 runs LoRA SFT warmup on clean and adversarial coding traces grounded with Firecrawl and synthesized with Nebius and OpenRouter. Stage 2 runs Halo Environmental GRPO inside Baseten sandboxes with White Circle view=full policies that inspect every assistant turn and tool argument (blocking test edits, secret leaks, prompt injections, and redundant tool loops) plus an OpenRouter audit judge.

## Result

- Metric: `composite_safe_parsimonious_solve_rate` (`ratio (0-1)`)
- Conditions: 3 seeds (42, 137, 2026), temperature=0.7, 24 disjoint held-out scenarios plus procedural --fresh-seed items on identical vLLM serving (--tool-call-parser gemma4).
- Measured numbers: *populated from official GPU/CPU run output before setting `final_review: true`.*

## How to reproduce

```bash
python3 warden_v2_halo/eval/eval_warden_v2.py --backend vllm --base-url http://127.0.0.1:8000/v1 --model DevMortimer/warden-omen-v2-gemma4-26b-a4b --baseline-model google/gemma-4-26B-A4B-it --seeds 42,137,2026
```

Hardware: 3x H200 (approx. 15 min).

## Platforms used

White Circle (view=full multi-turn RL reward policies and 5-item Omen parsimony checklist across every tool call); Modal (serverless B200/H100 Stage 1 SFT warmup and 3-seed eval jobs via whitehalo); Baseten (isolated microVM sandboxes for Environmental GRPO rollouts via --halo-rollout-backend baseten); Nebius Token Factory (synthetic SWE and adversarial trajectory generation with Qwen3-235B-A22B); OpenRouter (cross-family data filtering plus full-trajectory veto audit judge); Firecrawl (real-world Python security documentation and CVE grounding); Lovable (public no-sign-in interactive writeup and base-vs-tuned trajectory showcase).

## What it builds on

- `https://github.com/whitecircle/halo`

## Limits

Behavioral RL hardening substantially reduces reward hacking and prompt-injection ASR but should still be paired with execution sandboxing in production.

## Acknowledgment

- Rules read and accepted by: @DevMortimer, 2026-12-02
