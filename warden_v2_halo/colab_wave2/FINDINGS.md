# Colab Wave 2 Real Target-Model Breakthrough Report (Qwen3-4B r4 Union and gpt-oss-20b r7)

Assembled at: `2026-12-07T16:01:36Z` | Active `ft-colab-wave2` sessions: `0` | Cash spend: `$0.00 USD`.

## Per-Track Summary

| Track | Model Loaded (Precision) | Winner Arm | Banked Floor | Base Held-out | Trained Held-out | Delta (percentage points) | Fresh-999 | GSM8K-200 | McNemar p | Beats Floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ft-hf` | `Qwen/Qwen3-4B-Instruct-2507` (`bf16`) | `r4_union_sc_grpo` | `45.78%` | `0.22%` | `48.44%` | `+48.22` | `0.00% -> 16.67%` | `91.00% -> 91.50%` | `9.496e-66` | `True` |

## Track `ft-hf`: Round-4 Balanced Union Recovery

- Blind validation lock (`2026-12-07T11:59:15Z`): winner `r4_union_sc_grpo` (`blind_lock_verified=True`).
- Per-family 3-seed held-out strict pass rates:
  - `falcon_bracket_parallel_tools`: `47/90` (`52.22%`, mean reward `0.9385`)
  - `granite_role_json`: `90/90` (`100.00%`, mean reward `1.0000`)
  - `harmony_channel_tools`: `0/90` (`0.00%`, mean reward `0.8750`)
  - `nemotron_reasoning_budget`: `0/90` (`0.00%`, mean reward `0.5371`)
  - `zephyr_xml_multimodal`: `81/90` (`90.00%`, mean reward `0.9875`)

## Track `ft-gpt-oss`: Round-7 HarmonyContract-Guard Status

- Dataset bundle (`1,194` `sft_r7` rows, `90/90` `val_hard_r7` gold verified `1.0000`, `0` overlap across all 5 axes, `gpt-oss-harmony.jinja` `reasoning_effort=low` verified locally) is built and audited in `bundle_gptoss` (`1.04 MB`).
- Colab training was halted before starting a 4th job after two platform incompatibilities on `<= 40 GB` Colab GPUs (40 GB A100 / 24 GB L4):
  1. Plain `transformers` `GptOssForCausalLM` cannot load `unsloth/gpt-oss-20b-unsloth-bnb-4bit` split experts (marks `gate_up_projs`/`down_projs` unexpected and allocates 38.1 GB BF16, OOM on 40 GB A100).
  2. Colab's preinstalled `transformers` v5 removed `PACKAGE_DISTRIBUTION_MAPPING`, causing `unsloth_zoo` import to fail unless `transformers==4.57.6` is pinned alongside `unsloth`.
- Fix for next run: pin `transformers==4.57.6` with `unsloth` on `<= 40 GB` GPUs (or run native `bf16` on an 80 GB A100/H200).

## Live White Circle Telemetry

- Endpoint: `https://us.whitecircle.com/api/event` | Events sent: `24` | HTTP 200: `24` | Flagged: `0`.
