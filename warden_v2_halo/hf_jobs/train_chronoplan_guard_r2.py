#!/usr/bin/env python3
"""1x H200 Stage 1 for ft-gemma-r2: streaming merge Stage-1 SFT -> 35-step On-Policy Offline GRPO -> exact r=128 fold.

Reuses out/checkpoints/stage1_sft_lora (0 SFT recompute) and Stage-0 hard-mined rollouts in
out/rollouts/offline_grpo_r2.jsonl. Uses higher KL regularization (kl_beta=0.05) and 35 steps to sharpen
power_cap/cpu_cap/mutex_cooldown near-misses without overfitting fresh-999 generalization.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from collect_r2_rollouts_chronoplan import validate_r2_dataset  # noqa: E402

BASE_MODEL = "google/gemma-4-26B-A4B-it"
HALO_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
H200_USD_PER_HOUR = 4.54
BASE_RECIPE = "warden_v2_halo/recipes/gemma4_26b_a4b_chronoplan_offline_grpo.yaml"
R2_RECIPE = "warden_v2_halo/recipes/gemma4_26b_a4b_chronoplan_offline_grpo_r2.yaml"
R2_DATASET = "warden_v2_halo/chronoplan_guard/offline_grpo_r2.jsonl"


def run_logged(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str]) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[exec] cwd={cwd} cmd={' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(k in line for k in ("loss", "step", "Saving", "ERROR", "Traceback", "merged", "folded", "parity", "epoch")):
                print(line, end="", flush=True)
        rc = proc.wait()
    wall = round(time.time() - t0, 1)
    if rc != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
        print(f"[exec] FAILED rc={rc} wall={wall}s\n" + "\n".join(tail), flush=True)
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    print(f"[exec] OK wall={wall}s log={log_path}", flush=True)
    return wall


def resolve_saved_adapter(out_dir: Path) -> Path:
    if (out_dir / "adapter_model.safetensors").exists():
        return out_dir
    ckpts = sorted(
        (int(c.name.split("-", 1)[1]), c)
        for c in out_dir.iterdir()
        if c.is_dir() and c.name.startswith("checkpoint-") and c.name.split("-", 1)[1].isdigit()
        and (c / "adapter_model.safetensors").exists()
    )
    if not ckpts:
        raise AssertionError(f"Missing LoRA adapter in {out_dir}")
    return ckpts[-1][1]


def copy_adapter_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("checkpoint-*"))


def build_r2_recipe(base_cfg: dict[str, Any], *, merged_model: str, max_steps: int, kl_beta: float, lr: float) -> dict[str, Any]:
    cfg = dict(base_cfg)
    cfg.update(
        model_name_or_path=merged_model,
        dataset=[R2_DATASET],
        output_dir="checkpoints/ft-gemma-chronoplan-guard-grpo-r2-lora",
        lora_r=64,
        lora_alpha=128,
        kl_beta=kl_beta,
        learning_rate=lr,
        max_steps=max_steps,
        warmup_steps=min(4, max(1, max_steps // 8)),
        eval_strategy="no",
        save_strategy="steps",
        save_steps=max_steps,
        save_total_limit=1,
        save_only_model=True,
        use_chunked_grpo_logprobs=True,
        generate_eval_examples=False,
    )
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ft-gemma-r2 on-policy Offline GRPO + exact r=128 fold on 1x H200.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_gemma_chronoplan_guard"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/gemma_cp_r2_train"))
    ap.add_argument("--max-steps", type=int, default=35)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--learning-rate", type=float, default=4.0e-06)
    ap.add_argument("--skip-install", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    bucket_pkg = args.root / "pkg"
    bucket_out = args.root / "out"
    stage1_src = bucket_out / "checkpoints/stage1_sft_lora"
    rollout_ds = bucket_out / "rollouts/offline_grpo_r2.jsonl"
    assert (stage1_src / "adapter_model.safetensors").is_file(), f"Missing reused Stage-1 SFT adapter: {stage1_src}"
    ds_stats = validate_r2_dataset(rollout_ds)

    halo_dir = args.work_dir / "halo_src"
    out_local = args.work_dir / "out"
    logs_dir = out_local / "logs"
    ckpts_dir = out_local / "checkpoints"
    recipes_dir = out_local / "recipes"
    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    for p in (halo_dir, logs_dir, ckpts_dir, recipes_dir):
        p.mkdir(parents=True)

    subprocess.run(["tar", "-xzf", str(bucket_pkg / "halo-db5cca3f.tar.gz"), "-C", str(halo_dir)], check=True)
    shutil.copytree(bucket_pkg / "warden_v2_halo", halo_dir / "warden_v2_halo", dirs_exist_ok=True)
    shutil.copy2(rollout_ds, halo_dir / R2_DATASET)
    copy_adapter_clean(stage1_src, ckpts_dir / "stage1_sft_lora")

    if not args.skip_install:
        pip = [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages"]
        subprocess.run([*pip, "hatchling", "editables"], check=True)
        subprocess.run([*pip, "--no-deps", "--no-build-isolation", "-e", str(halo_dir)], check=True)
    assert shutil.which("halo"), "halo CLI not found"

    env = os.environ.copy()
    env.update(
        PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        HF_HOME=str(args.work_dir / "hf_cache"), PYTHONPATH=str(halo_dir),
    )

    timings: dict[str, float] = {}
    commands: list[str] = []

    # Step 1: Streaming merge reused Stage-1 SFT LoRA into BF16 on NVMe
    sft_merged = halo_dir / "checkpoints/ft-gemma-chronoplan-guard-sft-merged"
    merge_cmd = [
        "halo", "run", "after-training/merge-peft-adapters", "--",
        "--adapter_dir", str(ckpts_dir / "stage1_sft_lora"),
        "--output_dir", str(sft_merged), "--streaming",
    ]
    commands.append(" ".join(merge_cmd))
    timings["stage1_merge_seconds"] = run_logged(
        merge_cmd, cwd=halo_dir, log_path=logs_dir / "ft-gemma-r2_stage1_merge.log", env=env
    )
    assert (sft_merged / "config.json").is_file(), f"Missing merged config.json in {sft_merged}"

    # Step 2: 35-step On-Policy Offline GRPO on merged Stage-1 SFT
    base_cfg = yaml.safe_load((halo_dir / BASE_RECIPE).read_text(encoding="utf-8"))
    r2_cfg = build_r2_recipe(base_cfg, merged_model=str(sft_merged), max_steps=args.max_steps, kl_beta=args.kl_beta, lr=args.learning_rate)
    (halo_dir / R2_RECIPE).write_text(yaml.safe_dump(r2_cfg, sort_keys=False), encoding="utf-8")
    pub_cfg = dict(r2_cfg)
    pub_cfg["model_name_or_path"] = "checkpoints/ft-gemma-chronoplan-guard-sft-merged"
    (recipes_dir / Path(R2_RECIPE).name).write_text(yaml.safe_dump(pub_cfg, sort_keys=False), encoding="utf-8")

    grpo_cmd = ["halo", "launch", "grpo/offline", R2_RECIPE]
    commands.append(" ".join(grpo_cmd))
    timings["offline_grpo_r2_seconds"] = run_logged(
        grpo_cmd, cwd=halo_dir, log_path=logs_dir / "ft-gemma-r2_halo_launch_offline_grpo.log", env=env
    )

    if sft_merged.exists():
        shutil.rmtree(sft_merged)

    grpo_final = resolve_saved_adapter(halo_dir / "checkpoints/ft-gemma-chronoplan-guard-grpo-r2-lora")
    copy_adapter_clean(grpo_final, ckpts_dir / "stage2_grpo_r2_lora")

    # Step 3: Exact rank fold (stage1 r=64 + stage2_r2 r=64 -> folded r=128 alpha=128)
    folded_r2 = ckpts_dir / "folded_r128_r2_lora"
    parity_r2 = out_local / "fold_parity_receipt_r2.json"
    fold_cmd = [
        sys.executable, "warden_v2_halo/tools/fold_two_stage_lora.py",
        "--stage1", str(ckpts_dir / "stage1_sft_lora"),
        "--stage2", str(ckpts_dir / "stage2_grpo_r2_lora"),
        "--output", str(folded_r2),
        "--verify-parity", "--parity-json", str(parity_r2),
    ]
    commands.append(" ".join(fold_cmd))
    timings["fold_seconds"] = run_logged(
        fold_cmd, cwd=halo_dir, log_path=logs_dir / "ft-gemma-r2_fold_lora.log", env=env
    )

    total_wall = round(time.time() - t_all, 1)
    manifest: dict[str, Any] = {
        "track": "ft-gemma-r2",
        "suite": "chronoplan_guard",
        "pipeline": "onpolicy_r2_offline_grpo_fold",
        "base_model": BASE_MODEL,
        "halo_base_commit": HALO_COMMIT,
        "reused_stage1_adapter": "stage1_sft_lora",
        "grpo_recipe": R2_RECIPE,
        "max_steps": args.max_steps,
        "kl_beta": args.kl_beta,
        "learning_rate": args.learning_rate,
        "dataset": ds_stats,
        "commands_executed": commands,
        "timings_seconds": timings,
        "total_wall_seconds": total_wall,
        "estimated_cost_usd": round(total_wall * H200_USD_PER_HOUR / 3600.0, 4),
        "parity": json.loads(parity_r2.read_text(encoding="utf-8")),
        "saved_adapters": sorted(p.name for p in ckpts_dir.iterdir() if p.is_dir()),
        "folded_size_mb": round((folded_r2 / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
    }
    (out_local / "train_manifest_r2.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    bucket_out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out_local, bucket_out, dirs_exist_ok=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
