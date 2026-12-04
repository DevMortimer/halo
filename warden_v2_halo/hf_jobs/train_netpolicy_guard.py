#!/usr/bin/env python3
"""HF Jobs Step 1 for ft-nemotron NetPolicy-Guard: Stage 1 SFT -> streaming merge -> Stage 2 Offline GRPO -> exact rank fold.

Runs in public.ecr.aws/whitecircle/halo:hopper-1.3.0 on 1x H200 with bucket mounted at /bench:
  python3 /bench/ft_nemotron_netpolicy_guard/pkg/warden_v2_halo/hf_jobs/train_netpolicy_guard.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BUCKET_ROOT = Path("/bench/ft_nemotron_netpolicy_guard")
BUCKET_PKG = BUCKET_ROOT / "pkg"
BUCKET_OUT = BUCKET_ROOT / "out"
LOCAL_PKG = Path("/tmp/ng_pkg")
HALO_DIR = Path("/tmp/halo_src")
OUT_LOCAL = Path("/tmp/ng_out")


def _run_logged(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str]) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[exec] cwd={cwd} cmd={' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(
                k in line
                for k in ("loss", "step", "Saving", "ERROR", "Traceback", "merged", "folded", "parity", "epoch", "Streaming")
            ):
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
    ckpts: list[tuple[int, Path]] = []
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
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def main() -> int:
    t_all = time.time()
    for p in (LOCAL_PKG, HALO_DIR, OUT_LOCAL):
        if p.exists():
            shutil.rmtree(p)
    shutil.copytree(BUCKET_PKG, LOCAL_PKG)
    HALO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    subprocess.run(["tar", "-xzf", str(LOCAL_PKG / "halo-db5cca3f.tar.gz"), "-C", str(HALO_DIR)], check=True)
    shutil.copytree(LOCAL_PKG / "warden_v2_halo", HALO_DIR / "warden_v2_halo", dirs_exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "hatchling", "editables"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "--no-deps", "--no-build-isolation", "-e", str(HALO_DIR)],
        check=True,
    )
    assert shutil.which("halo"), "halo CLI not found after editable install"

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HF_HOME"] = "/tmp/hf_cache"
    env["PYTHONPATH"] = str(HALO_DIR)

    logs_dir = OUT_LOCAL / "logs"
    ckpts_dir = OUT_LOCAL / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    commands: list[str] = []

    # Stage 1: Halo SFT on 600 verified NetPolicy-Guard train repairs
    sft_recipe = "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft.yaml"
    sft_cmd = ["halo", "launch", "sft", sft_recipe]
    commands.append(" ".join(sft_cmd))
    timings["sft_seconds"] = _run_logged(
        sft_cmd, cwd=HALO_DIR, log_path=logs_dir / "ft-nemotron_halo_launch_sft.log", env=env
    )

    sft_out = HALO_DIR / "checkpoints/ft-nemotron-netpolicy-guard-sft-lora"
    sft_final = _resolve_saved_adapter(sft_out)
    _copy_adapter_clean(sft_final, ckpts_dir / "stage1_sft_lora")
    for ckpt in sorted(sft_out.glob("checkpoint-*")):
        if (ckpt / "adapter_model.safetensors").exists():
            _copy_adapter_clean(ckpt, ckpts_dir / f"stage1_sft_lora_step{ckpt.name.split('-', 1)[1]}")

    # Streaming merge Stage 1 LoRA into BF16 on NVMe for Stage 2 Offline GRPO
    sft_merged = HALO_DIR / "checkpoints/ft-nemotron-netpolicy-guard-sft-merged"
    merge_cmd = [
        "halo",
        "run",
        "after-training/merge-peft-adapters",
        "--",
        "--adapter_dir",
        str(sft_final),
        "--output_dir",
        str(sft_merged),
        "--streaming",
    ]
    commands.append(" ".join(merge_cmd))
    timings["stage1_merge_seconds"] = _run_logged(
        merge_cmd, cwd=HALO_DIR, log_path=logs_dir / "ft-nemotron_stage1_merge.log", env=env
    )
    assert (sft_merged / "config.json").exists(), f"Missing merged config.json in {sft_merged}"

    # Stage 2: Halo Offline GRPO on 250 real Nemotron-3.5-Lightning rollout contrastive groups
    grpo_recipe = "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_offline_grpo.yaml"
    grpo_cmd = ["halo", "launch", "grpo/offline", grpo_recipe]
    commands.append(" ".join(grpo_cmd))
    timings["offline_grpo_seconds"] = _run_logged(
        grpo_cmd, cwd=HALO_DIR, log_path=logs_dir / "ft-nemotron_halo_launch_offline_grpo.log", env=env
    )

    # Free 63 GB merged BF16 dir immediately after Stage 2 finishes
    if sft_merged.exists():
        shutil.rmtree(sft_merged)

    grpo_out = HALO_DIR / "checkpoints/ft-nemotron-netpolicy-guard-grpo-lora"
    grpo_final = _resolve_saved_adapter(grpo_out)
    _copy_adapter_clean(grpo_final, ckpts_dir / "stage2_grpo_lora")
    mid_grpo_dir: Path | None = None
    for ckpt in sorted(grpo_out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-", 1)[1])):
        if (ckpt / "adapter_model.safetensors").exists():
            step_num = ckpt.name.split("-", 1)[1]
            dst = ckpts_dir / f"stage2_grpo_lora_step{step_num}"
            _copy_adapter_clean(ckpt, dst)
            if mid_grpo_dir is None and ckpt != grpo_final:
                mid_grpo_dir = dst

    # Exact rank fold (Stage 1 r=32 + Stage 2 r=32 -> single r=64 alpha=64 adapter) with <1e-6 parity proof
    folded_final = ckpts_dir / "folded_r64_lora"
    parity_final = OUT_LOCAL / "fold_parity_receipt.json"
    fold_cmd = [
        sys.executable,
        "warden_v2_halo/tools/fold_two_stage_lora.py",
        "--stage1",
        str(ckpts_dir / "stage1_sft_lora"),
        "--stage2",
        str(ckpts_dir / "stage2_grpo_lora"),
        "--output",
        str(folded_final),
        "--verify-parity",
        "--parity-json",
        str(parity_final),
    ]
    commands.append(" ".join(fold_cmd))
    timings["fold_seconds"] = _run_logged(
        fold_cmd, cwd=HALO_DIR, log_path=logs_dir / "ft-nemotron_fold_lora.log", env=env
    )

    if mid_grpo_dir is not None:
        folded_mid = ckpts_dir / "folded_r64_mid_lora"
        parity_mid = OUT_LOCAL / "fold_parity_mid_receipt.json"
        _run_logged(
            [
                sys.executable,
                "warden_v2_halo/tools/fold_two_stage_lora.py",
                "--stage1",
                str(ckpts_dir / "stage1_sft_lora"),
                "--stage2",
                str(mid_grpo_dir),
                "--output",
                str(folded_mid),
                "--verify-parity",
                "--parity-json",
                str(parity_mid),
            ],
            cwd=HALO_DIR,
            log_path=logs_dir / "ft-nemotron_fold_mid_lora.log",
            env=env,
        )

    total_wall = round(time.time() - t_all, 1)
    manifest: dict[str, Any] = {
        "track": "ft-nemotron",
        "suite": "netpolicy_guard",
        "base_model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "halo_base_commit": "db5cca3f2f529557a50dc9c76d116469dfbbdb32",
        "sft_recipe": sft_recipe,
        "grpo_recipe": grpo_recipe,
        "commands_executed": commands,
        "timings_seconds": timings,
        "total_wall_seconds": total_wall,
        "estimated_cost_usd": round(total_wall * 5.0 / 3600.0, 4),
        "parity": json.loads(parity_final.read_text(encoding="utf-8")),
        "saved_adapters": sorted(p.name for p in ckpts_dir.iterdir() if p.is_dir()),
        "folded_size_mb": round((folded_final / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
    }
    (OUT_LOCAL / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    BUCKET_OUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(OUT_LOCAL, BUCKET_OUT, dirs_exist_ok=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
