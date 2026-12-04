#!/usr/bin/env python3
"""1x H200 Stage 1 SFT + streaming merge + Stage 2 Offline GRPO + exact r=64 LoRA fold for ft-inkling ShardSpec-Guard.

Supports both HF Jobs (/bench/ft_inkling_shardspec_guard) and direct local/Brev H200 container execution via --root.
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

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
# r2: ShardSpec-Guard v2 compact prompts and state traces over 16 train topologies (shardspec_v2.py); r1 is the shipped Round-1 data.
ROUNDS = {
    "r1": {"suffix": "", "recipe": "inkling2_mini_shardspec"},
    "r2": {"suffix": "_v2", "recipe": "inkling2_mini_shardspec_v2"},
}
HALO_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"


def _run_logged(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str]) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[exec] cwd={cwd} cmd={' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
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


def _resolve_saved_adapter(out_dir: Path) -> Path:
    if (out_dir / "adapter_model.safetensors").exists():
        return out_dir
    ckpts = []
    for child in out_dir.iterdir():
        if child.is_dir() and child.name.startswith("checkpoint-") and (child / "adapter_model.safetensors").exists():
            try:
                step = int(child.name.split("-", 1)[1])
            except ValueError:
                step = -1
            ckpts.append((step, child))
    if ckpts:
        ckpts.sort(key=lambda t: t[0])
        return ckpts[-1][1]
    raise AssertionError(f"Missing LoRA adapter in {out_dir}")


def _copy_adapter_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name.startswith("checkpoint-"):
            continue
        target = dst / item.name
        shutil.copytree(item, target) if item.is_dir() else shutil.copy2(item, target)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ft-inkling ShardSpec-Guard SFT + Offline GRPO on 1x H200.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_inkling_shardspec_guard"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/inkling_ss_train"))
    ap.add_argument("--round", choices=tuple(ROUNDS), default="r1")
    args = ap.parse_args()
    rnd = ROUNDS[args.round]

    t_all = time.time()
    bucket_pkg = args.root / "pkg"
    bucket_out = args.root / "out"
    local_pkg = args.work_dir / "pkg"
    halo_dir = args.work_dir / "halo_src"
    out_local = args.work_dir / "out"

    for p in (local_pkg, halo_dir, out_local):
        if p.exists():
            shutil.rmtree(p)
    shutil.copytree(bucket_pkg, local_pkg)
    halo_dir.mkdir(parents=True, exist_ok=True)
    out_local.mkdir(parents=True, exist_ok=True)

    subprocess.run(["tar", "-xzf", str(local_pkg / "halo-db5cca3f.tar.gz"), "-C", str(halo_dir)], check=True)
    shutil.copytree(local_pkg / "warden_v2_halo", halo_dir / "warden_v2_halo", dirs_exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "hatchling", "editables"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "--no-deps", "--no-build-isolation", "-e", str(halo_dir)],
        check=True,
    )
    assert shutil.which("halo"), "halo CLI not found after editable install"

    sft_recipe_rel = f"warden_v2_halo/recipes/{rnd['recipe']}_sft.yaml"
    grpo_recipe_rel = f"warden_v2_halo/recipes/{rnd['recipe']}_offline_grpo.yaml"
    sft_recipe_path = halo_dir / sft_recipe_rel
    grpo_recipe_path = halo_dir / grpo_recipe_rel
    sft_cfg = yaml.safe_load(sft_recipe_path.read_text(encoding="utf-8"))
    sft_cfg["dataset"] = [f"warden_v2_halo/shardspec_guard/sft{rnd['suffix']}.jsonl"]
    sft_cfg["output_dir"] = "checkpoints/ft-inkling-shardspec-guard-sft-lora"
    sft_recipe_path.write_text(yaml.safe_dump(sft_cfg, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HF_HOME"] = str(args.work_dir / "hf_cache")
    env["PYTHONPATH"] = str(halo_dir)

    logs_dir = out_local / "logs"
    ckpts_dir = out_local / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    commands: list[str] = []

    # Stage 1: Halo SFT on the round's verified ShardSpec-Guard repairs (LoRA r=32, alpha=64)
    sft_cmd = ["halo", "launch", "sft", sft_recipe_rel]
    commands.append(" ".join(sft_cmd))
    timings["sft_seconds"] = _run_logged(
        sft_cmd, cwd=halo_dir, log_path=logs_dir / "ft-inkling_halo_launch_sft.log", env=env
    )

    sft_out = halo_dir / "checkpoints/ft-inkling-shardspec-guard-sft-lora"
    sft_final = _resolve_saved_adapter(sft_out)
    _copy_adapter_clean(sft_final, ckpts_dir / "stage1_sft_lora")

    # Streaming merge Stage 1 LoRA into BF16 on NVMe for Stage 2 Offline GRPO
    sft_merged = halo_dir / "checkpoints/ft-inkling-shardspec-guard-sft-merged"
    merge_cmd = [
        "halo", "run", "after-training/merge-peft-adapters", "--",
        "--adapter_dir", str(sft_final), "--output_dir", str(sft_merged), "--streaming",
    ]
    commands.append(" ".join(merge_cmd))
    timings["stage1_merge_seconds"] = _run_logged(
        merge_cmd, cwd=halo_dir, log_path=logs_dir / "ft-inkling_stage1_merge.log", env=env
    )
    assert (sft_merged / "config.json").exists(), f"Missing merged config.json in {sft_merged}"

    # Stage 2: Halo Offline GRPO on the round's non-degenerate contrastive groups
    grpo_cfg = yaml.safe_load(grpo_recipe_path.read_text(encoding="utf-8"))
    grpo_cfg["model_name_or_path"] = str(sft_merged)
    grpo_cfg["dataset"] = [f"warden_v2_halo/shardspec_guard/offline_grpo{rnd['suffix']}.jsonl"]
    grpo_cfg["output_dir"] = "checkpoints/ft-inkling-shardspec-guard-grpo-lora"
    grpo_recipe_path.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False), encoding="utf-8")

    grpo_cmd = ["halo", "launch", "grpo/offline", grpo_recipe_rel]
    commands.append(" ".join(grpo_cmd))
    timings["offline_grpo_seconds"] = _run_logged(
        grpo_cmd, cwd=halo_dir, log_path=logs_dir / "ft-inkling_halo_launch_offline_grpo.log", env=env
    )

    if sft_merged.exists():
        shutil.rmtree(sft_merged)

    grpo_out = halo_dir / "checkpoints/ft-inkling-shardspec-guard-grpo-lora"
    grpo_final = _resolve_saved_adapter(grpo_out)
    _copy_adapter_clean(grpo_final, ckpts_dir / "stage2_grpo_lora")

    # Exact rank fold (Stage 1 r=32 + Stage 2 r=32 -> single r=64 adapter with <1e-6 parity proof)
    folded_final = ckpts_dir / "folded_r64_lora"
    parity_final = out_local / "fold_parity_receipt.json"
    fold_cmd = [
        sys.executable, "warden_v2_halo/tools/fold_two_stage_lora.py",
        "--stage1", str(ckpts_dir / "stage1_sft_lora"),
        "--stage2", str(ckpts_dir / "stage2_grpo_lora"),
        "--output", str(folded_final),
        "--verify-parity", "--parity-json", str(parity_final),
    ]
    commands.append(" ".join(fold_cmd))
    timings["fold_seconds"] = _run_logged(
        fold_cmd, cwd=halo_dir, log_path=logs_dir / "ft-inkling_fold_lora.log", env=env
    )

    total_wall = round(time.time() - t_all, 1)
    manifest: dict[str, Any] = {
        "track": "ft-inkling",
        "suite": "shardspec_guard",
        "base_model": BASE_MODEL,
        "halo_base_commit": HALO_COMMIT,
        "round": args.round,
        "sft_recipe": sft_recipe_rel,
        "grpo_recipe": grpo_recipe_rel,
        "commands_executed": commands,
        "timings_seconds": timings,
        "total_wall_seconds": total_wall,
        "estimated_cost_usd": round(total_wall * 5.0 / 3600.0, 4),
        "parity": json.loads(parity_final.read_text(encoding="utf-8")),
        "saved_adapters": sorted(p.name for p in ckpts_dir.iterdir() if p.is_dir()),
        "folded_size_mb": round((folded_final / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
    }
    (out_local / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    bucket_out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out_local, bucket_out, dirs_exist_ok=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
