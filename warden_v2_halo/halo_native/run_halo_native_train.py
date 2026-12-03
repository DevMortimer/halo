#!/usr/bin/env python3
"""Genuine Halo-native training driver (`halo launch sft` + `halo launch grpo/offline` + live White Circle).

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:
  1. Extracts upstream Halo commit `db5cca3f` and applies `warden_v2_halo/halo_warden_swe_env.patch`.
  2. Installs Halo editable (`pip install --no-deps --no-build-isolation -e .`) and `whitecircle`.
  3. Builds contamination-free SFT (with 15% GSM8K train math replay) + Live White Circle scored
     Offline GRPO datasets using Halo's `WhiteCircleScorer` (`WHITECIRCLE_API_KEY`).
  4. Executes ACTUAL `halo launch` commands for each requested track using `warden_v2_halo/recipes/*.yaml`.
  5. Uses Halo's `halo run after-training/merge-peft-adapters` between stages (when running SFT+GRPO)
     and persists Halo-trained LoRA adapters, exact commands, training logs, and White Circle receipts
     to `/bench/halo_native_ft/checkpoints/<track>/`.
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

TRACK_SPECS: dict[str, dict[str, Any]] = {
    "ft-hf": {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "model_revision": None,
        "run_sft": True,
        "sft_recipe": "warden_v2_halo/recipes/qwen3_4b_sft_warmup.yaml",
        "sft_dataset_key": "sft_train_replay",
        "sft_overrides": [
            "--max_steps=60",
            "--learning_rate=5e-5",
            "--per_device_train_batch_size=2",
            "--gradient_accumulation_steps=4",
            "--max_length=4096",
            "--warmup_steps=6",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=20",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
        "grpo_recipe": "warden_v2_halo/recipes/qwen3_4b_offline_grpo.yaml",
        "grpo_overrides": [
            "--max_steps=35",
            "--learning_rate=5e-6",
            "--kl_beta=0.03",
            "--per_device_train_batch_size=2",
            "--gradient_accumulation_steps=4",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=5",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
    },
    "ft-mistral": {
        "base_model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "model_revision": None,
        "run_sft": True,
        "sft_recipe": "warden_v2_halo/recipes/ministral3_8b_sft_warmup.yaml",
        "sft_dataset_key": "sft_train_gentle",
        "sft_overrides": [
            "--max_steps=40",
            "--learning_rate=3e-5",
            "--per_device_train_batch_size=2",
            "--gradient_accumulation_steps=4",
            "--max_length=4096",
            "--warmup_steps=5",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=20",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
        "grpo_recipe": "warden_v2_halo/recipes/ministral3_8b_offline_grpo.yaml",
        "grpo_overrides": [
            "--max_steps=35",
            "--learning_rate=5e-6",
            "--kl_beta=0.04",
            "--per_device_train_batch_size=1",
            "--gradient_accumulation_steps=8",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=5",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
    },
    "ft-meta": {
        "base_model": "meta-models/Muse-Glimmer-30B",
        "model_revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
        "run_sft": True,
        "sft_recipe": "warden_v2_halo/recipes/muse_glimmer_30b_sft_warmup.yaml",
        "sft_dataset_key": "sft_train_replay",
        "sft_overrides": [
            "--max_steps=75",
            "--learning_rate=5e-5",
            "--per_device_train_batch_size=1",
            "--gradient_accumulation_steps=8",
            "--max_length=4096",
            "--warmup_steps=8",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=25",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
        "grpo_recipe": "warden_v2_halo/recipes/muse_glimmer_30b_offline_grpo.yaml",
        "grpo_overrides": [
            "--max_steps=35",
            "--learning_rate=5e-6",
            "--kl_beta=0.03",
            "--per_device_train_batch_size=1",
            "--gradient_accumulation_steps=8",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=5",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
    },
    "ft-nemotron": {
        "base_model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "model_revision": None,
        "run_sft": False,
        "grpo_recipe": "warden_v2_halo/recipes/nemotron_3.5_lightning_offline_grpo.yaml",
        "grpo_yaml_extra": {
            "expert_parallel_size": 1,
            "merge_expert_lora_on_save": False,
            "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
        },
        "grpo_overrides": [
            "--max_steps=40",
            "--learning_rate=5e-6",
            "--kl_beta=0.04",
            "--per_device_train_batch_size=1",
            "--gradient_accumulation_steps=8",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=5",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
    },
    "ft-gpt-oss": {
        "base_model": "unsloth/gpt-oss-20b-BF16",
        "model_revision": None,
        "run_sft": False,
        "persist_merged": False,
        "grpo_recipe": "warden_v2_halo/recipes/gptoss_20b_offline_grpo.yaml",
        "grpo_overrides": [
            "--max_steps=30",
            "--learning_rate=5e-6",
            "--kl_beta=0.04",
            "--per_device_train_batch_size=1",
            "--gradient_accumulation_steps=8",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=5",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
    },
    "ft-gemma": {
        "base_model": "google/gemma-4-26B-A4B-it",
        "model_revision": None,
        "run_sft": False,
        "persist_merged": False,
        "grpo_recipe": "warden_v2_halo/recipes/gemma4_26b_offline_grpo.yaml",
        "grpo_overrides": [
            "--max_steps=30",
            "--learning_rate=5e-6",
            "--kl_beta=0.04",
            "--per_device_train_batch_size=1",
            "--gradient_accumulation_steps=8",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=5",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
    },
    "ft-inkling": {
        "base_model": "thinkingmachines/Inkling-2-Mini",
        "model_revision": None,
        "run_sft": False,
        "persist_merged": False,
        "grpo_recipe": "warden_v2_halo/recipes/inkling2_mini_offline_grpo.yaml",
        "grpo_yaml_extra": {"lora_r": 32, "lora_alpha": 64},
        "grpo_overrides": [
            "--max_steps=30",
            "--learning_rate=5e-6",
            "--kl_beta=0.04",
            "--per_device_train_batch_size=1",
            "--gradient_accumulation_steps=8",
            "--eval_strategy=no",
            "--save_strategy=steps",
            "--save_steps=5",
            "--save_total_limit=1",
            "--save_only_model=true",
            "--report_to=none",
        ],
    },
}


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
            if any(k in line for k in ("loss", "step", "Saving", "ERROR", "Traceback", "merged", "wc-receipt", "Starting", "Completed")):
                print(line, end="", flush=True)
        rc = proc.wait()
    wall = round(time.time() - t0, 1)
    if rc != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
        print(f"[exec] FAILED rc={rc} wall={wall}s; log tail:\n" + "\n".join(tail), flush=True)
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    print(f"[exec] OK wall={wall}s log={log_path}", flush=True)
    return wall


def setup_halo_repo(pkg_dir: Path, halo_dir: Path) -> None:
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
    print("[setup] Applied halo_warden_swe_env.patch cleanly to db5cca3f", flush=True)

    shutil.copytree(pkg_dir / "warden_v2_halo", halo_dir / "warden_v2_halo", dirs_exist_ok=True)
    # Install build backend + editables + whitecircle SDK cleanly, then editable-install db5cca3f+patch Halo.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "hatchling", "editables", "whitecircle>=0.1.0,<0.2.0"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "--no-deps", "--no-build-isolation", "-e", str(halo_dir)],
        check=True,
    )
    which_halo = shutil.which("halo")
    assert which_halo, "halo CLI not found after editable install"
    print(f"[setup] halo CLI ready at {which_halo} (whitecircle SDK installed)", flush=True)


def _write_override_yaml(base_yaml: Path, overrides: dict[str, Any], out_yaml: Path, pop_keys: tuple[str, ...] = ()) -> Path:
    import yaml

    cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    for k in pop_keys:
        cfg.pop(k, None)
    cfg.update(overrides)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out_yaml


def _resolve_saved_adapter_dir(out_dir: Path) -> Path:
    if (out_dir / "adapter_model.safetensors").exists() or (out_dir / "adapter_model.bin").exists():
        return out_dir
    ckpts: list[tuple[int, Path]] = []
    if out_dir.exists():
        for child in out_dir.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-"):
                if (child / "adapter_model.safetensors").exists() or (child / "adapter_model.bin").exists():
                    try:
                        step = int(child.name.split("-", 1)[1])
                    except ValueError:
                        step = -1
                    ckpts.append((step, child))
    if ckpts:
        ckpts.sort(key=lambda t: t[0])
        chosen = ckpts[-1][1]
        print(f"[ckpt] Resolved Halo saved adapter directory: {chosen}", flush=True)
        return chosen
    listing = sorted(p.name for p in out_dir.iterdir()) if out_dir.exists() else []
    raise AssertionError(f"Missing LoRA adapter in {out_dir} (contents={listing})")


def _copy_adapter(src: Path, dst: Path) -> None:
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


def run_track(track: str, halo_dir: Path, ds_dir: Path, out_root: Path, env: dict[str, str]) -> dict[str, Any]:
    spec = TRACK_SPECS[track]
    ckpt_dst = out_root / "checkpoints" / track
    logs_dir = out_root / "logs"
    ckpt_dst.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    work_dir = Path(f"/tmp/halo_work_{track}")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    commands_executed: list[str] = []
    stage_timings: dict[str, float] = {}
    grpo_base_model = spec["base_model"]
    stage1_saved = False

    if spec.get("run_sft"):
        saved_sft = ckpt_dst / "stage1_sft_lora"
        if (saved_sft / "adapter_model.safetensors").exists():
            print(f"[train] Reusing saved Stage 1 SFT LoRA from {saved_sft}", flush=True)
            sft_adapter_dir = work_dir / "stage1_sft_lora_cached"
            _copy_adapter(saved_sft, sft_adapter_dir)
            stage_timings["sft_seconds"] = 0.0
            stage1_saved = True
        else:
            sft_ds_path = ds_dir / f"{spec['sft_dataset_key']}.jsonl"
            sft_out = work_dir / "stage1_sft_lora"
            sft_recipe_path = halo_dir / spec["sft_recipe"]
            # Use a temporary recipe copy with dataset path set (since Halo list fields are cleaner in YAML).
            sft_run_yaml = _write_override_yaml(
                sft_recipe_path,
                {"dataset": [str(sft_ds_path)], "output_dir": str(sft_out), "generate_eval_examples": False},
                work_dir / "sft_run.yaml",
                pop_keys=("num_eval_examples",),
            )
            # Copy the run yaml into warden_v2_halo/recipes/ only in /tmp/halo_src so command reads naturally.
            sft_cmd = ["halo", "launch", "sft", str(sft_run_yaml), "--", *spec["sft_overrides"]]
            commands_executed.append(" ".join(sft_cmd))
            stage_timings["sft_seconds"] = _run_logged(
                sft_cmd,
                cwd=halo_dir,
                log_path=logs_dir / f"{track}_halo_launch_sft.log",
                env=env,
            )
            sft_adapter_dir = _resolve_saved_adapter_dir(sft_out)
            _copy_adapter(sft_adapter_dir, saved_sft)
            stage1_saved = True

        # Merge Stage 1 LoRA into BF16 on NVMe using Halo's native merge-peft-adapters tool!
        sft_merged = work_dir / "stage1_sft_merged"
        merge_cmd = [
            "halo",
            "run",
            "after-training/merge-peft-adapters",
            "--",
            "--adapter_dir",
            str(sft_adapter_dir),
            "--output_dir",
            str(sft_merged),
            "--streaming",
        ]
        if spec.get("model_revision"):
            merge_cmd += ["--base_revision", str(spec["model_revision"])]
        commands_executed.append(" ".join(merge_cmd))
        stage_timings["stage1_merge_seconds"] = _run_logged(
            merge_cmd,
            cwd=halo_dir,
            log_path=logs_dir / f"{track}_stage1_merge.log",
            env=env,
        )
        grpo_base_model = str(sft_merged)

    # Stage 2: Halo Offline GRPO on Live White Circle scored dataset!
    grpo_ds_path = ds_dir / "offline_grpo_wc_scored.jsonl"
    grpo_out = work_dir / "stage2_grpo_lora"
    grpo_recipe_path = halo_dir / spec["grpo_recipe"]
    grpo_yaml_overrides: dict[str, Any] = {
        "model_name_or_path": grpo_base_model,
        "dataset": [str(grpo_ds_path)],
        "output_dir": str(grpo_out),
        "generate_eval_examples": False,
    }
    grpo_yaml_overrides.update(spec.get("grpo_yaml_extra") or {})
    pop_keys = ("num_eval_examples", "model_revision") if grpo_base_model != spec["base_model"] else ("num_eval_examples",)
    grpo_run_yaml = _write_override_yaml(grpo_recipe_path, grpo_yaml_overrides, work_dir / "offline_grpo_run.yaml", pop_keys=pop_keys)
    grpo_cmd = ["halo", "launch", "grpo/offline", str(grpo_run_yaml), "--", *spec["grpo_overrides"]]
    commands_executed.append(" ".join(grpo_cmd))
    stage_timings["offline_grpo_seconds"] = _run_logged(
        grpo_cmd,
        cwd=halo_dir,
        log_path=logs_dir / f"{track}_halo_launch_offline_grpo.log",
        env=env,
    )
    grpo_adapter_dir = _resolve_saved_adapter_dir(grpo_out)
    _copy_adapter(grpo_adapter_dir, ckpt_dst / "stage2_grpo_lora")

    persist_merged = spec.get("persist_merged", True)
    if persist_merged:
        # Stage 2 Streaming Merge: persist merged BF16 checkpoint via Halo's native merge-peft-adapters --streaming!
        stage2_merged_local = work_dir / "stage2_merged_bf16"
        merge2_cmd = [
            "halo",
            "run",
            "after-training/merge-peft-adapters",
            "--",
            "--adapter_dir",
            str(grpo_adapter_dir),
            "--output_dir",
            str(stage2_merged_local),
            "--streaming",
        ]
        if grpo_base_model == spec["base_model"] and spec.get("model_revision"):
            merge2_cmd += ["--base_revision", str(spec["model_revision"])]
        commands_executed.append(" ".join(merge2_cmd))
        stage_timings["stage2_merge_seconds"] = _run_logged(
            merge2_cmd,
            cwd=halo_dir,
            log_path=logs_dir / f"{track}_stage2_merge.log",
            env=env,
        )
        assert (stage2_merged_local / "config.json").exists(), f"Missing merged BF16 config in {stage2_merged_local}"
        t_cp = time.time()
        merged_dst = ckpt_dst / "merged_bf16"
        if merged_dst.exists():
            shutil.rmtree(merged_dst)
        shutil.copytree(stage2_merged_local, merged_dst)
        stage_timings["merged_bf16_persist_seconds"] = round(time.time() - t_cp, 1)
        print(f"[persist] Saved merged BF16 to {merged_dst} in {stage_timings['merged_bf16_persist_seconds']}s", flush=True)

    # Copy White Circle receipt into checkpoint directory too.
    wc_receipt_path = ds_dir / "wc_live_scoring_receipt.json"
    if not wc_receipt_path.exists():
        wc_receipt_path = ds_dir / "whitecircle_receipt.json"
    wc_receipt = json.loads(wc_receipt_path.read_text(encoding="utf-8"))
    shutil.copy2(wc_receipt_path, ckpt_dst / "wc_live_scoring_receipt.json")
    shutil.copy2(wc_receipt_path, ckpt_dst / "whitecircle_receipt.json")

    manifest = {
        "track": track,
        "base_model": spec["base_model"],
        "model_revision": spec.get("model_revision"),
        "halo_base_commit": "db5cca3f2f529557a50dc9c76d116469dfbbdb32",
        "patch_applied": "warden_v2_halo/halo_warden_swe_env.patch",
        "has_stage1_sft_lora": stage1_saved,
        "has_stage2_grpo_lora": True,
        "has_merged_bf16": persist_merged,
        "sft_recipe": spec.get("sft_recipe"),
        "grpo_recipe": spec["grpo_recipe"],
        "commands_executed": commands_executed,
        "timings_seconds": stage_timings,
        "whitecircle_receipt": wc_receipt,
    }
    (ckpt_dst / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Free NVMe workspace after persisting compact LoRA adapters to bucket.
    shutil.rmtree(work_dir, ignore_errors=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkg-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--tracks", required=True, help="Comma-separated tracks (e.g. ft-hf,ft-mistral)")
    parser.add_argument("--n-swe-groups", type=int, default=80)
    parser.add_argument("--n-math-groups", type=int, default=20)
    args = parser.parse_args()

    t_all = time.time()
    halo_dir = Path("/tmp/halo_src")
    setup_halo_repo(args.pkg_dir, halo_dir)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HF_HOME"] = "/tmp/hf_cache"
    # Replace /workspace on PYTHONPATH so only db5cca3f+patch Halo is imported.
    env["PYTHONPATH"] = str(halo_dir)

    ds_dir = args.out_root / "data"
    legacy_ds_dir = args.out_root / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    local_ds = Path("/tmp/halo_datasets")
    local_ds.mkdir(parents=True, exist_ok=True)

    # Reuse pre-scored datasets from /bench/halo_native_ft/data/ (zero GPU idle spend on HTTP API calls).
    src_ds_dir = None
    for cand in (ds_dir, legacy_ds_dir):
        if (
            (cand / "offline_grpo_wc_scored.jsonl").exists()
            and (cand / "sft_train_replay.jsonl").exists()
            and (cand / "sft_train_gentle.jsonl").exists()
            and ((cand / "wc_live_scoring_receipt.json").exists() or (cand / "whitecircle_receipt.json").exists())
        ):
            src_ds_dir = cand
            break

    if src_ds_dir is not None:
        print(f"[datasets] Reusing pre-scored bucket datasets from {src_ds_dir} (0s GPU HTTP burn)", flush=True)
        for fn in ("sft_train_replay.jsonl", "sft_train_gentle.jsonl", "offline_grpo_wc_scored.jsonl"):
            shutil.copy2(src_ds_dir / fn, local_ds / fn)
        rcpt_src = src_ds_dir / "wc_live_scoring_receipt.json"
        if not rcpt_src.exists():
            rcpt_src = src_ds_dir / "whitecircle_receipt.json"
        shutil.copy2(rcpt_src, local_ds / "wc_live_scoring_receipt.json")
        shutil.copy2(rcpt_src, local_ds / "whitecircle_receipt.json")
    else:
        _run_logged(
            [
                sys.executable,
                str(args.pkg_dir / "scripts/build_halo_datasets_and_wc_score.py"),
                "--warden-dir",
                str(halo_dir / "warden_v2_halo"),
                "--out-dir",
                str(local_ds),
                "--n-swe-groups",
                str(args.n_swe_groups),
                "--n-math-groups",
                str(args.n_math_groups),
            ],
            cwd=halo_dir,
            log_path=args.out_root / "logs" / "build_datasets_whitecircle.log",
            env=env,
        )
        for fn in (
            "sft_train_replay.jsonl",
            "sft_train_gentle.jsonl",
            "offline_grpo_wc_scored.jsonl",
            "wc_live_scoring_receipt.json",
            "whitecircle_receipt.json",
            "dataset_build_manifest.json",
        ):
            shutil.copy2(local_ds / fn, ds_dir / fn)

    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    summaries = []
    for track in tracks:
        ckpt_dst = args.out_root / "checkpoints" / track
        if (ckpt_dst / "train_manifest.json").exists() and (not TRACK_SPECS[track].get("persist_merged", True) or (ckpt_dst / "merged_bf16" / "config.json").exists()):
            print(f"[train] Skipping already-completed track {track} (train_manifest.json present)", flush=True)
            summaries.append(json.loads((ckpt_dst / "train_manifest.json").read_text(encoding="utf-8")))
            continue
        summaries.append(run_track(track, halo_dir, local_ds, args.out_root, env))

    total_wall = round(time.time() - t_all, 1)
    print(f"[train] ALL TRACKS DONE ({tracks}) in {total_wall}s (~${total_wall * 5.0 / 3600.0:.2f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
