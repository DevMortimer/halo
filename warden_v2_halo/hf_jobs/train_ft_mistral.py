#!/usr/bin/env python3
"""Hugging Face Jobs step 1 for ft-mistral: direct Halo offline GRPO, no SFT stage.

Runs in public.ecr.aws/whitecircle/halo:hopper-1.3.0 with a bucket mounted at /bench:
  python3 /bench/ft_mistral_direct/pkg/warden_v2_halo/hf_jobs/train_ft_mistral.py
Saves the compact LoRA adapters (steps 15 and 30) and the run manifest under /bench/ft_mistral_direct/out.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

BUCKET_PKG = Path("/bench/ft_mistral_direct/pkg")
BUCKET_OUT = Path("/bench/ft_mistral_direct/out")
PKG = Path("/tmp/ft_mistral_pkg")
OUT = Path("/tmp/ft_mistral_out")
TRACK = "ft-mistral"
DATASETS = ("offline_grpo_wc_scored.jsonl", "sft_train_replay.jsonl", "sft_train_gentle.jsonl")


def main() -> int:
    t0 = time.time()
    if PKG.exists():
        shutil.rmtree(PKG)
    shutil.copytree(BUCKET_PKG, PKG)
    data = OUT / "data"
    data.mkdir(parents=True, exist_ok=True)
    live = PKG / "warden_v2_halo" / "data_live"
    for name in DATASETS:
        shutil.copy2(live / name, data / name)
    for name in ("wc_live_scoring_receipt.json", "whitecircle_receipt.json"):
        shutil.copy2(PKG / "warden_v2_halo" / "wc_live_scoring_receipt.json", data / name)

    rc = subprocess.run(
        [sys.executable, str(PKG / "warden_v2_halo/halo_native/run_halo_native_train.py"),
         "--pkg-dir", str(PKG), "--out-root", str(OUT), "--tracks", TRACK],
        cwd="/tmp",
    ).returncode
    wall = round(time.time() - t0, 1)

    dst = BUCKET_OUT
    dst.mkdir(parents=True, exist_ok=True)
    for sub in ("checkpoints", "logs"):
        if (OUT / sub).exists():
            shutil.copytree(OUT / sub, dst / sub, dirs_exist_ok=True)
    (dst / "train_job_receipt.json").write_text(json.dumps({"rc": rc, "wall_seconds": wall}, indent=2) + "\n")
    print(f"[train_job] rc={rc} wall={wall}s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
