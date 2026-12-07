#!/usr/bin/env python3
"""Brev/Docker Stage 1 for ft-mistral-r4: stock Halo SFT -> on-policy harvest -> merge -> Offline GRPO -> exact r=64 fold.

Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 or blackwell-1.3.0 on 1 GPU:
  python3 /bench/ft_mistral_r4/pkg/warden_v2_halo/hf_jobs/train_sqlite_guard_r4.py --root /bench/ft_mistral_r4

Stage 2 trains the Stage-1 adapter's own rollouts: onpolicy_grpo_r4.py samples K=4 per unseen train prompt through vLLM, grades each
with the sqlite3 verifier and writes the contrast groups the GRPO recipe reads. Fewer than MIN_GROUPS groups skips Stage 2 and the
Stage-1 adapter ships alone. `--rehearse` runs everything that needs no GPU (recipe checks, the deterministic fallback groups).

Saves both `stage1_sft_lora` (r=32, alpha=64) and `folded_r64_lora` (r=64, alpha=64, parity < 1e-6)
under `<root>/out/checkpoints/` so Stage 2 evaluates both arms and promotes whichever scores highest.
Keeps stock Halo trainer (never enables keep_groups_together).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
HALO_BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
SFT_RECIPE_REL = "warden_v2_halo/recipes/ministral3_8b_sqlite_guard_r4_sft.yaml"
GRPO_RECIPE_REL = "warden_v2_halo/recipes/ministral3_8b_sqlite_guard_r4_offline_grpo.yaml"
GRPO_DATA_REL = "warden_v2_halo/sqlite_guard/grpo_r4_groups.jsonl"
GRPO_PROMPTS_REL = "warden_v2_halo/sqlite_guard/grpo_prompts_r4.jsonl.gz"
FALLBACK_GROUPS_REL = "warden_v2_halo/sqlite_guard/offline_grpo_r4.jsonl"
ONPOLICY_REL = "warden_v2_halo/hf_jobs/onpolicy_grpo_r4.py"
MIN_GROUPS = 16  # same floor as onpolicy_grpo_r4.MIN_GROUPS
ARM_SFT = "stage1_sft_lora"
ARM_FOLDED = "folded_r64_lora"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_logged(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str]) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ft-mistral-r4 train] cwd={cwd} cmd={' '.join(cmd)}", flush=True)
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
            if any(k in line for k in ("loss", "step", "Saving", "ERROR", "Traceback", "merged", "folded", "parity", "epoch")):
                print(line, end="", flush=True)
        rc = proc.wait()
    wall = round(time.time() - t0, 1)
    if rc != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
        print(f"[ft-mistral-r4 train] FAILED rc={rc} wall={wall}s\n" + "\n".join(tail), flush=True)
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    print(f"[ft-mistral-r4 train] OK wall={wall}s log={log_path}", flush=True)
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


def _assert_stock_halo_recipe(recipe_path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    assert float(cfg.get("num_train_epochs", 0)) == 1.0, f"{recipe_path}: r4 trains exactly one epoch"
    assert "max_steps" not in cfg, f"{recipe_path}: max_steps would truncate the epoch"
    assert cfg.get("use_liger_kernel") is False, f"{recipe_path}: use_liger_kernel must be false"
    assert cfg.get("generate_eval_examples") is False, f"{recipe_path}: generate_eval_examples must be false"
    assert "keep_groups_together" not in cfg, f"{recipe_path}: keep_groups_together forbidden on scored ft-* runs"
    return cfg


def rehearse(root: Path, work: Path) -> int:
    """Everything the run does before it needs a GPU: recipe asserts, dataset presence, the deterministic groups and the command plan."""
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(root / "pkg", work / "pkg")
    pkg = work / "pkg"
    sft_cfg = _assert_stock_halo_recipe(pkg / SFT_RECIPE_REL)
    grpo_cfg = _assert_stock_halo_recipe(pkg / GRPO_RECIPE_REL)
    for rel in (sft_cfg["dataset"][0], GRPO_PROMPTS_REL, FALLBACK_GROUPS_REL):
        assert (pkg / rel).is_file(), f"missing {rel}"
    groups = work / "grpo_r4_groups.jsonl"
    receipt = work / "onpolicy_receipt_r4.json"
    run = subprocess.run(
        [sys.executable, str(pkg / ONPOLICY_REL), "--fallback-groups", str(pkg / FALLBACK_GROUPS_REL), "--tasks", str(pkg / GRPO_PROMPTS_REL), "--out", str(groups), "--receipt", str(receipt)],
        capture_output=True, text=True, timeout=600,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    info = json.loads(receipt.read_text(encoding="utf-8"))
    assert info["groups"] >= MIN_GROUPS and info["on_policy"] is False
    plan = {
        "mode": "rehearsal",
        "sft": {"command": f"halo launch sft {SFT_RECIPE_REL}", "num_train_epochs": sft_cfg["num_train_epochs"], "learning_rate": sft_cfg["learning_rate"], "lora_dropout": sft_cfg["lora_dropout"], "max_length": sft_cfg["max_length"]},
        "onpolicy": {"command": f"python3 {ONPOLICY_REL} --adapter-dir out/checkpoints/{ARM_SFT} --tasks {GRPO_PROMPTS_REL} --out {GRPO_DATA_REL}", "k_samples": 4, "fallback_groups": info["groups"], "min_groups": MIN_GROUPS},
        "grpo": {"command": f"halo launch grpo/offline {GRPO_RECIPE_REL}", "num_train_epochs": grpo_cfg["num_train_epochs"], "max_steps": grpo_cfg.get("max_steps"), "dataset": grpo_cfg["dataset"]},
    }
    print(json.dumps(plan, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train ft-mistral-r4 (Stage 1 SFT + Stage 2 Offline GRPO + exact r=64 fold).")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_mistral_r4"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/sg_r4_train"))
    ap.add_argument("--sft-only", action="store_true", help="Skip Stage-2 Offline GRPO and exact r=64 fold.")
    ap.add_argument(
        "--stage",
        choices=("all", "sft", "grpo"),
        default="all",
        help="Stage split for separate vllm-0.32.0 harvest (i654): sft, grpo (after external harvest), or all.",
    )
    ap.add_argument("--rehearse", action="store_true", help="No GPU: check recipes and datasets, build the fallback groups, print the plan.")
    args = ap.parse_args(argv)
    if args.rehearse:
        return rehearse(args.root.resolve(), args.work_dir)
    if args.sft_only:
        args.stage = "sft"

    t_all = time.time()
    root = args.root.resolve()
    pkg_src = root / "pkg"
    out_dst = root / "out"
    work = args.work_dir
    local_pkg = work / "pkg"
    halo_dir = work / "halo_src"
    out_local = work / "out"

    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(pkg_src, local_pkg)
    halo_dir.mkdir(parents=True, exist_ok=True)
    out_local.mkdir(parents=True, exist_ok=True)

    halo_tar = local_pkg / "halo-db5cca3f.tar.gz"
    if halo_tar.is_file():
        subprocess.run(["tar", "-xzf", str(halo_tar), "-C", str(halo_dir)], check=True)
        shutil.copytree(local_pkg / "warden_v2_halo", halo_dir / "warden_v2_halo", dirs_exist_ok=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "hatchling", "editables"],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "--no-deps", "--no-build-isolation", "-e", str(halo_dir)],
            check=True,
        )
    else:
        shutil.copytree(local_pkg / "warden_v2_halo", halo_dir / "warden_v2_halo", dirs_exist_ok=True)
    assert shutil.which("halo"), "halo CLI not found"

    sft_cfg = _assert_stock_halo_recipe(halo_dir / SFT_RECIPE_REL)
    grpo_cfg = _assert_stock_halo_recipe(halo_dir / GRPO_RECIPE_REL)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.setdefault("HF_HOME", "/bench/.hf-cache")
    env["PYTHONPATH"] = str(halo_dir)

    logs_dir = out_local / "logs"
    ckpts_dir = out_local / "checkpoints"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    commands: list[str] = []

    if args.stage in ("all", "sft"):
        # Stage 1: stock Halo SFT, one full epoch over 1,260 verified SQLite-Guard Round-4 repairs.
        sft_cmd = ["halo", "launch", "sft", SFT_RECIPE_REL]
        commands.append(" ".join(sft_cmd))
        timings["sft_seconds"] = _run_logged(sft_cmd, cwd=halo_dir, log_path=logs_dir / "ft-mistral-r4_halo_launch_sft.log", env=env)

        sft_out = halo_dir / sft_cfg["output_dir"]
        sft_final = _resolve_saved_adapter(sft_out)
        _copy_adapter_clean(sft_final, ckpts_dir / ARM_SFT)
    else:
        prior_sft = out_dst / "checkpoints" / ARM_SFT
        assert (prior_sft / "adapter_model.safetensors").is_file(), f"Missing Stage-1 adapter for --stage grpo: {prior_sft}"
        _copy_adapter_clean(prior_sft, ckpts_dir / ARM_SFT)
        sft_final = ckpts_dir / ARM_SFT
        prior_manifest_path = out_dst / "train_manifest_r4.json"
        if prior_manifest_path.is_file():
            prior_m = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
            timings["sft_seconds"] = float((prior_m.get("timings_seconds") or {}).get("sft_seconds", 0.0))
        else:
            timings["sft_seconds"] = 0.0

    parity_doc: dict[str, Any] | None = None
    onpolicy_doc: dict[str, Any] | None = None
    stage2_ran = False
    if args.stage in ("all", "grpo"):
        onpolicy_receipt = out_local / "onpolicy_receipt_r4.json"
        if args.stage == "all":
            # On-policy harvest: the Stage-1 adapter's own rollouts, graded by the sqlite3 verifier, become the Stage-2 groups.
            onpolicy_cmd = [
                sys.executable, str(halo_dir / ONPOLICY_REL), "--adapter-dir", str(ckpts_dir / ARM_SFT),
                "--tasks", str(halo_dir / GRPO_PROMPTS_REL), "--out", str(halo_dir / GRPO_DATA_REL),
                "--receipt", str(onpolicy_receipt), "--work-dir", str(work / "onpolicy"),
            ]
            commands.append(" ".join(onpolicy_cmd))
            timings["onpolicy_harvest_seconds"] = _run_logged(onpolicy_cmd, cwd=halo_dir, log_path=logs_dir / "ft-mistral-r4_onpolicy_harvest.log", env=env)
        else:
            ext_receipt = out_dst / "onpolicy_receipt_r4.json"
            ext_groups = out_dst / "grpo_r4_groups.jsonl"
            assert ext_receipt.is_file(), f"Missing external vllm harvest receipt: {ext_receipt}"
            shutil.copy2(ext_receipt, onpolicy_receipt)
            if ext_groups.is_file():
                shutil.copy2(ext_groups, halo_dir / GRPO_DATA_REL)
        onpolicy_doc = json.loads(onpolicy_receipt.read_text(encoding="utf-8"))
        if onpolicy_doc["groups"] < MIN_GROUPS:
            print(f"[ft-mistral-r4 train] only {onpolicy_doc['groups']} on-policy contrast groups (< {MIN_GROUPS}): Stage 2 is skipped and the Stage-1 adapter ships alone", flush=True)
        else:
            stage2_ran = True
            shutil.copyfile(halo_dir / GRPO_DATA_REL, out_local / "grpo_r4_groups.jsonl")
            sft_merged = halo_dir / grpo_cfg["model_name_or_path"]
            merge_cmd = [
                "halo", "run", "after-training/merge-peft-adapters", "--",
                "--adapter_dir", str(sft_final), "--output_dir", str(sft_merged), "--streaming",
            ]
            commands.append(" ".join(merge_cmd))
            timings["stage1_merge_seconds"] = _run_logged(merge_cmd, cwd=halo_dir, log_path=logs_dir / "ft-mistral-r4_stage1_merge.log", env=env)
            assert (sft_merged / "config.json").exists(), f"Missing merged config.json in {sft_merged}"

            grpo_cmd = ["halo", "launch", "grpo/offline", GRPO_RECIPE_REL]
            commands.append(" ".join(grpo_cmd))
            timings["offline_grpo_seconds"] = _run_logged(grpo_cmd, cwd=halo_dir, log_path=logs_dir / "ft-mistral-r4_halo_launch_offline_grpo.log", env=env)

            grpo_out = halo_dir / grpo_cfg["output_dir"]
            grpo_final = _resolve_saved_adapter(grpo_out)
            _copy_adapter_clean(grpo_final, ckpts_dir / "stage2_grpo_lora")

            folded_final = ckpts_dir / ARM_FOLDED
            parity_final = out_local / "fold_parity_receipt_r4.json"
            fold_cmd = [
                sys.executable, "warden_v2_halo/tools/fold_two_stage_lora.py",
                "--stage1", str(ckpts_dir / ARM_SFT), "--stage2", str(ckpts_dir / "stage2_grpo_lora"),
                "--output", str(folded_final), "--verify-parity", "--parity-json", str(parity_final),
            ]
            commands.append(" ".join(fold_cmd))
            timings["fold_seconds"] = _run_logged(fold_cmd, cwd=halo_dir, log_path=logs_dir / "ft-mistral-r4_fold_lora.log", env=env)
            parity_doc = json.loads(parity_final.read_text(encoding="utf-8"))
            shutil.rmtree(sft_merged, ignore_errors=True)

    adapters_info: dict[str, dict[str, Any]] = {}
    for arm in (ARM_SFT, ARM_FOLDED):
        sf = ckpts_dir / arm / "adapter_model.safetensors"
        if sf.is_file():
            acfg = json.loads((ckpts_dir / arm / "adapter_config.json").read_text(encoding="utf-8"))
            adapters_info[arm] = {
                "r": int(acfg["r"]),
                "lora_alpha": int(acfg["lora_alpha"]),
                "sha256": _sha256(sf),
                "size_mb": round(sf.stat().st_size / (1024 * 1024), 2),
            }

    total_wall = round(time.time() - t_all, 1)
    manifest: dict[str, Any] = {
        "track": "ft-mistral-r4",
        "round": "r4",
        "suite": "sqlite_guard",
        "base_model": BASE_MODEL,
        "halo_base_commit": HALO_BASE_COMMIT,
        "stock_halo_trainer": True,
        "sft_recipe": SFT_RECIPE_REL,
        "grpo_recipe": GRPO_RECIPE_REL,
        "sft": {
            "learning_rate": float(sft_cfg["learning_rate"]),
            "num_train_epochs": float(sft_cfg["num_train_epochs"]),
            "lora_r": int(sft_cfg["lora_r"]),
            "lora_alpha": int(sft_cfg["lora_alpha"]),
            "wall_seconds": timings["sft_seconds"],
        },
        "grpo": {
            "learning_rate": float(grpo_cfg["learning_rate"]),
            "kl_beta": float(grpo_cfg["kl_beta"]),
            "num_train_epochs": float(grpo_cfg["num_train_epochs"]),
            "stage2_ran": stage2_ran,
            "lora_r": int(grpo_cfg["lora_r"]),
            "lora_alpha": int(grpo_cfg["lora_alpha"]),
            "drop_degenerate_groups": bool(grpo_cfg["drop_degenerate_groups"]),
            "wall_seconds": timings.get("offline_grpo_seconds", 0.0),
        },
        "onpolicy": onpolicy_doc,
        "commands_executed": commands,
        "timings_seconds": timings,
        "total_wall_seconds": total_wall,
        "adapters": adapters_info,
        "parity": parity_doc,
        "saved_adapters": sorted(p.name for p in ckpts_dir.iterdir() if p.is_dir()),
    }
    (out_local / "train_manifest_r4.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    out_dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out_local, out_dst, dirs_exist_ok=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
