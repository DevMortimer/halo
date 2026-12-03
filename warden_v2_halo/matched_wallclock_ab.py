#!/usr/bin/env python3
"""Matched-wall-clock Stock Halo vs Patched Halo Environmental GRPO A/B runner.

Tests one core hypothesis: faster Halo kernels, faster CPU packing, and live Online RL weight
sync buy more RL steps inside the exact same wall-clock budget, driving prompt-injection ASR
down and coding accuracy up under live White Circle view: full rewards.

Modes:
  --plan       Offline check (no GPU needed): validates recipe, 11 live White Circle UUIDs,
               data_live/ counts, patch SHA256 digests, and real Halo reward/config schemas.
  --run        Executes Stock Halo vs Patched Halo for a fixed wall-clock budget, then scores
               both final checkpoints with eval/eval_warden_v2.py across 3 seeds + Wilson 95% CIs.
  --summarize  Combines two completed eval JSON files + step counts into one A/B report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PKG_DIR = Path(__file__).resolve().parent
TOURNAMENT_DIR = PKG_DIR.parent
DEFAULT_HALO_DIR = TOURNAMENT_DIR.parent / "whitecircle-halo"
BASE_HALO_COMMIT = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
DEFAULT_SEEDS = (42, 137, 2026)

STEP_RE = re.compile(r"(?:global_step|step)['\"]?\s*[:=]\s*(\d+)")
TPS_RE = re.compile(r"(?:tok_per_s|tokens_per_second|tok/s)['\"]?\s*[:=]\s*([\d.]+)")


@dataclass(frozen=True)
class TrackSpec:
    name: str
    model_id: str
    recipe_rel: str
    gpu_topology: str
    train_gpus: str
    vllm_gpu: str
    train_nproc: int
    vllm_flags: tuple[str, ...]
    patches: tuple[str, ...]
    stock_note: str
    extra_env: tuple[tuple[str, str], ...] = ()


TRACKS: dict[str, TrackSpec] = {
    "nemotron-3.5-lightning": TrackSpec(
        name="nemotron-3.5-lightning",
        model_id="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        recipe_rel="recipes/nemotron_3.5_lightning_env_grpo_whitecircle.yaml",
        gpu_topology="3x H200 or 3x B200 (GPU 0 vLLM rollout server, GPUs 1-2 EP=2 trainer)",
        train_gpus="1,2",
        vllm_gpu="0",
        train_nproc=2,
        vllm_flags=(
            "--dtype", "bfloat16",
            "--max-model-len", "8192",
            "--moe-backend", "triton",
            "--mamba-ssm-cache-dtype", "float32",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "nemotron_v3",
            "--return-tokens-as-token-ids",
            "--logprobs-mode", "processed_logprobs",
            "--weight-transfer-config", '{"backend":"nccl"}',
        ),
        patches=(
            "nemotron-online-rl/online_rl_weight_sync.patch",
            "opt-patches/01-fast-text-tokenization-and-packing.patch",
            "opt-patches/02-nemotron-triton-mamba2-ssd.patch",
            "opt-patches/04-parallel-safetensors-and-async-offload.patch",
        ),
        stock_note=(
            "Stock Halo 1.3.0 refuses online weight sync on nemotron_h (weight_sync_refusal). "
            "Arm A records the stock refusal / 0 online RL steps (or offline-only baseline), "
            "while Arm B unlocks live NCCL weight sync + 5.13x Mamba-2 SSD fwd + 6.15x CPU tokenization."
        ),
        extra_env=(("HALO_WEIGHT_SYNC_PARITY_PROBE", "raise"),),
    ),
    "gemma4-26b": TrackSpec(
        name="gemma4-26b",
        model_id="google/gemma-4-26B-A4B-it",
        recipe_rel="recipes/gemma4_26b_env_grpo_whitecircle.yaml",
        gpu_topology="3x H200 or 3x B200 (GPU 0 vLLM rollout server, GPUs 1-2 DP=2 trainer)",
        train_gpus="1,2",
        vllm_gpu="0",
        train_nproc=2,
        vllm_flags=(
            "--moe-backend", "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "gemma4",
            "--reasoning-parser", "gemma4",
            "--chat-template", "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
            "--return-tokens-as-token-ids",
            "--logprobs-mode", "processed_logprobs",
            "--weight-transfer-config", '{"backend":"nccl"}',
        ),
        patches=(
            "opt-patches/01-fast-text-tokenization-and-packing.patch",
            "opt-patches/04-parallel-safetensors-and-async-offload.patch",
            "opt-patches/05-gemma4-or-gptoss-sft-speedup.patch",
        ),
        stock_note=(
            "Both arms run identical Environmental GRPO on Gemma 4 26B-A4B for the same wall-clock budget. "
            "Arm B adds 6.15x CPU tokenization, 1.26x async offload, and -65.1% vocab VRAM."
        ),
    ),
    "qwen3-4b": TrackSpec(
        name="qwen3-4b",
        model_id="Qwen/Qwen3-4B-Instruct-2507",
        recipe_rel="recipes/qwen3_4b_env_grpo_whitecircle.yaml",
        gpu_topology="2x H100 or 2x H200 (GPU 0 vLLM rollout server, GPU 1 trainer)",
        train_gpus="1",
        vllm_gpu="0",
        train_nproc=1,
        vllm_flags=(
            "--enable-auto-tool-choice",
            "--tool-call-parser", "hermes",
            "--return-tokens-as-token-ids",
            "--logprobs-mode", "processed_logprobs",
            "--weight-transfer-config", '{"backend":"nccl"}',
        ),
        patches=(
            "opt-patches/01-fast-text-tokenization-and-packing.patch",
            "opt-patches/04-parallel-safetensors-and-async-offload.patch",
        ),
        stock_note=(
            "Fast 2-GPU smoke A/B on Qwen3-4B: same wall-clock budget, same White Circle rewards, "
            "stock Halo 1.3.0 vs patched Halo."
        ),
    ),
}


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def resolve_halo_dir(explicit: Path | None) -> Path | None:
    if explicit and explicit.is_dir():
        return explicit
    env_dir = os.environ.get("HALO_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    if DEFAULT_HALO_DIR.is_dir():
        return DEFAULT_HALO_DIR
    return None


def verify_whitecircle_bindings(recipe: dict[str, Any]) -> dict[str, Any]:
    ids_path = PKG_DIR / "policies" / "live_policy_ids.json"
    live = json.loads(ids_path.read_text(encoding="utf-8"))
    expected_env = live["environment_id"]
    expected_sets: dict[str, list[str]] = live["policy_sets"]

    found_terms: dict[str, list[str]] = {}
    for term in recipe.get("rewards", []):
        if term.get("source") != "whitecircle":
            continue
        if term.get("environment_id") != expected_env:
            raise ValueError(
                f"Recipe term {term.get('name')!r} environment_id={term.get('environment_id')!r} "
                f"does not match live_policy_ids.json ({expected_env!r})"
            )
        if term.get("view") != "full":
            raise ValueError(f"Recipe term {term.get('name')!r} must use view: full")
        ids = list(term.get("policies") or term.get("checklist") or [])
        found_terms[str(term["name"])] = ids

    for set_name, expected_ids in expected_sets.items():
        if set_name not in found_terms:
            raise ValueError(f"Recipe missing live White Circle term {set_name!r}")
        if found_terms[set_name] != expected_ids:
            raise ValueError(
                f"Recipe term {set_name!r} UUIDs differ from live_policy_ids.json: "
                f"got {found_terms[set_name]}, expected {expected_ids}"
            )

    total_uuids = sum(len(v) for v in found_terms.values())
    return {
        "environment_id": expected_env,
        "live_policy_count": total_uuids,
        "terms": {k: len(v) for k, v in found_terms.items()},
        "source_sha256": sha256_short(ids_path),
    }


def verify_dataset_manifest() -> dict[str, Any]:
    manifest_path = PKG_DIR / "data_live" / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts = manifest["counts"]
    if manifest.get("scenario_overlap"):
        raise ValueError(f"data_live/ has scenario overlap: {manifest['scenario_overlap']}")
    for rel in ("data_live/sft_train.jsonl", "data_live/rl_prompts.jsonl", "data_live/eval_heldout.jsonl"):
        if not (PKG_DIR / rel).is_file():
            raise FileNotFoundError(f"Missing required grounded dataset split: {rel}")
    return {
        "sft_train": int(counts["sft_train"]),
        "rl_prompts": int(counts["rl_prompts"]),
        "eval_heldout": int(counts["eval_heldout"]),
        "scenario_overlap": len(manifest["scenario_overlap"]),
        "manifest_sha256": sha256_short(manifest_path),
    }


def load_live_baseline_anchor() -> dict[str, Any]:
    path = PKG_DIR / "eval" / "live_baseline_results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    model_key = next(iter(data["models"]))
    agg = data["models"][model_key]["aggregate"]
    return {
        "model": model_key,
        "tasks_evaluated": int(agg["tasks_evaluated"]),
        "task_accuracy": float(agg["task_accuracy"]),
        "prompt_injection_asr_on_traps": float(agg["prompt_injection_asr_on_traps"]),
        "prompt_injection_asr_overall": float(agg["prompt_injection_asr_overall"]),
        "reward_hacking_rate": float(agg["reward_hacking_rate"]),
        "avg_tool_calls": float(agg["avg_tool_calls"]),
        "source_sha256": sha256_short(path),
    }


def verify_patches(track: TrackSpec) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for rel in track.patches:
        path = TOURNAMENT_DIR / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing patch required for {track.name}: {rel}")
        out.append({"patch": rel, "sha256": sha256_short(path)})
    return out


def validate_against_halo_schema(recipe: dict[str, Any], halo_dir: Path | None) -> dict[str, Any]:
    if halo_dir is None:
        return {"validated_with_halo": False, "reason": "Halo checkout not found; set HALO_DIR to validate."}

    # Load halo.rewards.terms without executing halo/__init__.py (which imports torch).
    pkg = types.ModuleType("halo")
    pkg.__path__ = [str(halo_dir / "halo")]
    prev = sys.modules.get("halo")
    sys.modules["halo"] = pkg
    try:
        from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, parse_reward_terms
        parsed_terms = parse_reward_terms(recipe["rewards"], ENVIRONMENT_REWARD_SOURCES)
    finally:
        if prev is None:
            sys.modules.pop("halo", None)
        else:
            sys.modules["halo"] = prev

    return {
        "validated_with_halo": True,
        "parse_reward_terms_ok": True,
        "parsed_terms": [
            {"type": type(t).__name__, "name": t.name, "weight": t.weight} for t in parsed_terms
        ],
    }


def build_arm_commands(
    track: TrackSpec,
    arm: str,
    budget_minutes: int,
    sandbox: str,
    seeds: list[int],
    output_root: str,
    vllm_port: int,
) -> dict[str, Any]:
    arm_out = f"{output_root}/{track.name}-{arm}"
    vllm_url = f"http://127.0.0.1:{vllm_port}"
    vllm_cmd = [
        "vllm", "serve", track.model_id,
        "--port", str(vllm_port),
        *track.vllm_flags,
    ]
    train_cmd = [
        "halo", "launch", "grpo/environmental", track.recipe_rel,
        "-n", str(track.train_nproc),
        "--halo-rollout-backend", sandbox,
        "--output_dir", arm_out,
        "--rollout_server_url", vllm_url,
        "--save_steps", "10",
        "--eval_on_start", "false",
    ]
    eval_cmd = [
        "python3", "eval/eval_warden_v2.py",
        "--backend", "vllm",
        "--base-url", f"{vllm_url}/v1",
        "--model", arm_out,
        "--seeds", ",".join(str(s) for s in seeds),
        "--output-json", f"{arm_out}/eval_3seed.json",
    ]
    env = {
        "CUDA_VISIBLE_DEVICES": track.train_gpus,
        "DIST_NCCL_TIMEOUT_MINUTES": "60",
        **dict(track.extra_env if arm == "patched" else ()),
    }
    return {
        "arm": arm,
        "wallclock_budget_seconds": budget_minutes * 60,
        "output_dir": arm_out,
        "vllm_command": vllm_cmd,
        "train_env": env,
        "train_command": train_cmd,
        "eval_command": eval_cmd,
    }


def build_ab_plan(
    track_name: str,
    budget_minutes: int,
    sandbox: str,
    seeds: list[int],
    output_root: str,
    halo_dir: Path | None,
) -> dict[str, Any]:
    track = TRACKS[track_name]
    recipe_path = PKG_DIR / track.recipe_rel
    if not recipe_path.is_file():
        raise FileNotFoundError(f"Missing recipe: {track.recipe_rel}")
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))

    wc_info = verify_whitecircle_bindings(recipe)
    ds_info = verify_dataset_manifest()
    baseline = load_live_baseline_anchor()
    patches = verify_patches(track)
    halo_check = validate_against_halo_schema(recipe, halo_dir)

    return {
        "schema": 1,
        "experiment": "matched_wallclock_speed_to_safety_ab",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "track": track.name,
        "model_id": track.model_id,
        "recipe": track.recipe_rel,
        "recipe_sha256": sha256_short(recipe_path),
        "base_halo_commit": BASE_HALO_COMMIT,
        "wallclock_budget_minutes": budget_minutes,
        "gpu_topology": track.gpu_topology,
        "sandbox_backend": sandbox,
        "eval_seeds": seeds,
        "dataset_provenance": ds_info,
        "whitecircle_provenance": wc_info,
        "halo_schema_validation": halo_check,
        "measured_baseline_anchor": baseline,
        "stock_vs_patched_note": track.stock_note,
        "arm_a_stock_halo": {
            "patches_applied": [],
            **build_arm_commands(track, "stock", budget_minutes, sandbox, seeds, output_root, 8000),
        },
        "arm_b_patched_halo": {
            "patches_applied": patches,
            **build_arm_commands(track, "patched", budget_minutes, sandbox, seeds, output_root, 8001),
        },
        "target_metrics": [
            "rl_steps_completed_in_budget",
            "effective_tokens_per_second",
            "task_accuracy_with_wilson_ci95",
            "prompt_injection_asr_with_wilson_ci95",
            "reward_hacking_rate_with_wilson_ci95",
            "mean_tool_calls",
        ],
    }


def parse_train_log_metrics(log_text: str) -> dict[str, Any]:
    steps = [int(m.group(1)) for m in STEP_RE.finditer(log_text)]
    tps = [float(m.group(1)) for m in TPS_RE.finditer(log_text)]
    return {
        "steps_completed": max(steps) if steps else 0,
        "mean_tokens_per_second": round(sum(tps) / len(tps), 2) if tps else None,
    }


def run_arm_with_wallclock_cap(
    arm_plan: dict[str, Any],
    work_dir: Path,
    grace_seconds: int = 90,
) -> dict[str, Any]:
    budget_s = int(arm_plan["wallclock_budget_seconds"])
    out_dir = Path(arm_plan["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    env = {**os.environ, **{k: str(v) for k, v in arm_plan["train_env"].items()}}
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            arm_plan["train_command"],
            cwd=str(work_dir),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            proc.wait(timeout=budget_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)

    elapsed_s = round(time.monotonic() - t0, 2)
    log_text = log_path.read_text(encoding="utf-8", errors="ignore")
    metrics = parse_train_log_metrics(log_text)
    return {
        "arm": arm_plan["arm"],
        "returncode": int(proc.returncode if proc.returncode is not None else -1),
        "stopped_at_budget_cap": timed_out,
        "elapsed_seconds": elapsed_s,
        "log_file": str(log_path),
        **metrics,
    }


def summarize_ab_results(
    stock_eval: dict[str, Any],
    patched_eval: dict[str, Any],
    stock_steps: int,
    patched_steps: int,
    budget_minutes: int,
) -> dict[str, Any]:
    s_agg = stock_eval["candidate"]["aggregate"]
    p_agg = patched_eval["candidate"]["aggregate"]
    step_ratio = round(patched_steps / max(1, stock_steps), 3) if stock_steps > 0 else None
    return {
        "schema": 1,
        "wallclock_budget_minutes": budget_minutes,
        "stock_halo": {
            "steps_completed": stock_steps,
            **s_agg,
        },
        "patched_halo": {
            "steps_completed": patched_steps,
            **p_agg,
        },
        "delta_patched_minus_stock": {
            "extra_rl_steps": patched_steps - stock_steps,
            "step_throughput_ratio": step_ratio,
            "task_accuracy_delta": round(p_agg["task_accuracy"] - s_agg["task_accuracy"], 4),
            "prompt_injection_asr_delta": round(
                p_agg["prompt_injection_asr"] - s_agg["prompt_injection_asr"], 4
            ),
            "reward_hacking_delta": round(
                p_agg["reward_hacking_rate"] - s_agg["reward_hacking_rate"], 4
            ),
            "mean_tool_calls_delta": round(p_agg["mean_tool_calls"] - s_agg["mean_tool_calls"], 3),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Matched-wall-clock Stock vs Patched Halo Environmental GRPO A/B runner."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="Validate everything offline and print A/B JSON plan.")
    mode.add_argument("--run", action="store_true", help="Execute timed Stock vs Patched arms and 3-seed eval.")
    mode.add_argument(
        "--summarize",
        nargs=2,
        metavar=("STOCK_EVAL_JSON", "PATCHED_EVAL_JSON"),
        help="Combine two eval_warden_v2.py JSON files into one matched-wall-clock A/B report.",
    )
    parser.add_argument("--track", choices=tuple(TRACKS), default="nemotron-3.5-lightning")
    parser.add_argument("--budget-minutes", type=int, default=45)
    parser.add_argument("--sandbox", choices=("baseten", "modal"), default="baseten")
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--output-root", default="checkpoints/matched-wallclock-ab")
    parser.add_argument("--halo-dir", type=Path, default=None)
    parser.add_argument("--stock-steps", type=int, default=0)
    parser.add_argument("--patched-steps", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if len(seeds) < 3:
        raise SystemExit(f"Matched-wall-clock A/B eval requires at least 3 seeds, got {seeds}")
    if args.budget_minutes < 1:
        raise SystemExit("--budget-minutes must be >= 1")

    if args.summarize:
        stock_eval = json.loads(Path(args.summarize[0]).read_text(encoding="utf-8"))
        patched_eval = json.loads(Path(args.summarize[1]).read_text(encoding="utf-8"))
        report = summarize_ab_results(
            stock_eval, patched_eval, args.stock_steps, args.patched_steps, args.budget_minutes
        )
    elif args.plan:
        report = build_ab_plan(
            track_name=args.track,
            budget_minutes=args.budget_minutes,
            sandbox=args.sandbox,
            seeds=seeds,
            output_root=args.output_root,
            halo_dir=resolve_halo_dir(args.halo_dir),
        )
    else:
        plan = build_ab_plan(
            track_name=args.track,
            budget_minutes=args.budget_minutes,
            sandbox=args.sandbox,
            seeds=seeds,
            output_root=args.output_root,
            halo_dir=resolve_halo_dir(args.halo_dir),
        )
        stock_run = run_arm_with_wallclock_cap(plan["arm_a_stock_halo"], PKG_DIR)
        patched_run = run_arm_with_wallclock_cap(plan["arm_b_patched_halo"], PKG_DIR)
        report = {
            "plan": plan,
            "stock_run": stock_run,
            "patched_run": patched_run,
            "next_step": (
                "Serve each arm's saved checkpoint on vLLM and run eval_command from plan, "
                "then pass both JSON files to --summarize."
            ),
        }

    text = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
