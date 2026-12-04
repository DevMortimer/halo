#!/usr/bin/env python3
"""1x H200 train job for ft-hf TemplateGuard: stock Halo SFT (halo launch sft) on Qwen/Qwen3-4B-Instruct-2507.

Reads <root>/pkg (Halo source tarball, warden_v2_halo with the recipe and the TemplateGuard splits) and writes the LoRA
adapter, the launch log, the recipe as run and a manifest to <root>/out.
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

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
HALO_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
RECIPE = "warden_v2_halo/recipes/qwen3_4b_template_guard_sft.yaml"
SFT_OUT = "checkpoints/ft-hf-template-guard-sft-lora"
LOG_KEYS = ("loss", "step", "Saving", "ERROR", "Traceback", "epoch")


def run_logged(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str]) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[exec] cwd={cwd} cmd={' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(k in line for k in LOG_KEYS):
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


def trainer_summary(saved: Path, out_dir: Path) -> dict[str, Any]:
    """Steps, epochs and the last train and eval losses, from the trainer state next to the adapter."""
    states = [p for p in (saved / "trainer_state.json", *sorted(out_dir.glob("checkpoint-*/trainer_state.json"))) if p.is_file()]
    if not states:
        return {}
    state = max((json.loads(p.read_text(encoding="utf-8")) for p in states), key=lambda s: s.get("global_step", 0))
    history = state.get("log_history", [])
    train = [h for h in history if "loss" in h]
    evals = [h for h in history if "eval_loss" in h]
    return {
        "global_step": state.get("global_step"), "epoch": state.get("epoch"),
        "first_train_loss": train[0]["loss"] if train else None, "last_train_loss": train[-1]["loss"] if train else None,
        "eval_loss": [{"step": h.get("step"), "eval_loss": h["eval_loss"]} for h in evals],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ft-hf TemplateGuard (Halo SFT) on 1x H200.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_hf_template_guard"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/hf_tg_train"))
    ap.add_argument("--skip-install", action="store_true", help="halo is already installed from the packaged source")
    args = ap.parse_args()

    t_all = time.time()
    halo_dir = args.work_dir / "halo_src"
    out = args.root / "out"
    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    for p in (halo_dir, out / "logs", out / "checkpoints", out / "recipes"):
        p.mkdir(parents=True, exist_ok=True)

    pkg = args.root / "pkg"
    subprocess.run(["tar", "-xzf", str(pkg / "halo-db5cca3f.tar.gz"), "-C", str(halo_dir)], check=True)
    shutil.copytree(pkg / "warden_v2_halo", halo_dir / "warden_v2_halo", dirs_exist_ok=True)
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
    cmd = ["halo", "launch", "sft", RECIPE]
    sft_seconds = run_logged(cmd, cwd=halo_dir, log_path=out / "logs/ft-hf_halo_launch_sft.log", env=env)

    saved = resolve_saved_adapter(halo_dir / SFT_OUT)
    adapter = out / "checkpoints/sft_lora"
    if adapter.exists():
        shutil.rmtree(adapter)
    shutil.copytree(saved, adapter, ignore=shutil.ignore_patterns("checkpoint-*"))
    shutil.copy2(halo_dir / RECIPE, out / "recipes" / Path(RECIPE).name)

    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    total_wall = round(time.time() - t_all, 1)
    manifest: dict[str, Any] = {
        "track": "ft-hf", "suite": "template_guard", "base_model": BASE_MODEL, "halo_base_commit": HALO_COMMIT,
        "sft_recipe": RECIPE, "commands_executed": [" ".join(cmd)],
        "timings_seconds": {"sft_seconds": sft_seconds}, "total_wall_seconds": total_wall,
        "adapter": {
            "r": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"), "target_modules": sorted(cfg.get("target_modules") or []),
            "size_mb": round((adapter / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
        },
        "trainer": trainer_summary(saved, halo_dir / SFT_OUT),
    }
    (out / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
