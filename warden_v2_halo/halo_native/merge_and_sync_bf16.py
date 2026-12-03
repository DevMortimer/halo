#!/usr/bin/env python3
"""Run Halo native streaming PEFT merge on CPU and sync full merged_bf16 atomically to HF Bucket."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _bootstrap_halo(pkg_dir: Path) -> Path:
    halo_dir = Path("/tmp/halo_src")
    if halo_dir.exists():
        shutil.rmtree(halo_dir)
    halo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(pkg_dir / "halo-db5cca3f.tar.gz"), "-C", str(halo_dir)], check=True)
    subprocess.run(["git", "init", "-q"], cwd=str(halo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "halo-ci"], cwd=str(halo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "ci"], cwd=str(halo_dir), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(halo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base db5cca3f"], cwd=str(halo_dir), check=True)
    patch_src = pkg_dir / "warden_v2_halo" / "halo_warden_swe_env.patch"
    subprocess.run(["git", "apply", "--check", str(patch_src)], cwd=str(halo_dir), check=True)
    subprocess.run(["git", "apply", str(patch_src)], cwd=str(halo_dir), check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "hatchling", "editables"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "--no-deps", "--no-build-isolation", "-e", str(halo_dir)],
        check=True,
    )
    return halo_dir


def _sync_to_bucket(local_dir: Path, bucket_uri: str) -> None:
    hf_bin = shutil.which("hf")
    if hf_bin:
        res = subprocess.run([hf_bin, "buckets", "sync", str(local_dir), bucket_uri])
        if res.returncode == 0:
            return
    # Ensure modern huggingface_hub CLI is present for synchronous bucket upload.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "--upgrade", "huggingface_hub"],
        check=True,
    )
    subprocess.run(["hf", "buckets", "sync", str(local_dir), bucket_uri], check=True)


def _merge_track(track: str, halo_dir: Path, out_root: Path, bucket_root: str, env: dict[str, str]) -> None:
    t0 = time.time()
    ckpt_dir = out_root / "checkpoints" / track
    stage1 = ckpt_dir / "stage1_sft_lora"
    stage2 = ckpt_dir / "stage2_grpo_lora"
    assert (stage2 / "adapter_model.safetensors").exists(), f"Missing stage2 adapter for {track}"

    work_dir = Path(f"/tmp/halo_work_{track}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Copy adapters to local NVMe first to avoid FUSE latency during safetensors reads.
    if (stage1 / "adapter_model.safetensors").exists():
        local_s1 = work_dir / "stage1_sft_lora"
        shutil.copytree(stage1, local_s1)
        # Keep exact path `/tmp/halo_work_<track>/stage1_sft_merged` referenced in stage2 adapter_config.json.
        s1_merged = work_dir / "stage1_sft_merged"
        print(f"[merge-cpu] {track}: streaming merge Stage 1 -> {s1_merged}", flush=True)
        subprocess.run(
            [
                "halo",
                "run",
                "after-training/merge-peft-adapters",
                "--",
                "--adapter_dir",
                str(local_s1),
                "--output_dir",
                str(s1_merged),
                "--streaming",
            ],
            cwd=str(halo_dir),
            env=env,
            check=True,
        )

    local_s2 = work_dir / "stage2_grpo_lora"
    shutil.copytree(stage2, local_s2)
    s2_merged = work_dir / "merged_bf16"
    print(f"[merge-cpu] {track}: streaming merge Stage 2 -> {s2_merged}", flush=True)
    subprocess.run(
        [
            "halo",
            "run",
            "after-training/merge-peft-adapters",
            "--",
            "--adapter_dir",
            str(local_s2),
            "--output_dir",
            str(s2_merged),
            "--streaming",
        ],
        cwd=str(halo_dir),
        env=env,
        check=True,
    )
    assert (s2_merged / "config.json").exists(), f"Missing config.json in {s2_merged}"

    dst_uri = f"{bucket_root.rstrip('/')}/checkpoints/{track}/merged_bf16"
    print(f"[merge-cpu] {track}: uploading merged_bf16 synchronously to {dst_uri}", flush=True)
    _sync_to_bucket(s2_merged, dst_uri)
    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[merge-cpu] {track}: DONE in {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkg-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--bucket-root", required=True)
    parser.add_argument("--tracks", required=True)
    args = parser.parse_args()

    halo_dir = _bootstrap_halo(args.pkg_dir)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HOME"] = "/tmp/hf_cache"
    env["PYTHONPATH"] = str(halo_dir)

    for track in [t.strip() for t in args.tracks.split(",") if t.strip()]:
        _merge_track(track, halo_dir, args.out_root, args.bucket_root, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
