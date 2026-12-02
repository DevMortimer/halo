#!/usr/bin/env python3
"""Modal H100/B200 launcher for Warden-S1 v2 / Omen v2 on Halo.

Uses Halo's pinned ECR images (`hopper-1.3.0` / `blackwell-1.3.0`), Modal Volume v2,
`whitehalo==1.3.0`, and `--halo-rollout-backend baseten|modal` for isolated RL rollouts.

Usage (after `modal setup` and creating Modal secrets):
  modal run modal_run.py --stage sft --track ft-gemma --gpu B200
  modal run modal_run.py --stage env-grpo --track ft-hf --gpu H100:2 --sandbox baseten --vllm-url http://...
  modal run modal_run.py --stage eval --track ft-hf --gpu H100 --checkpoint your-hf-user/warden-omen-v2-qwen3-4b

Local dry-run plan check (requires no Modal account or GPU):
  python3 modal_run.py --plan --stage env-grpo --track ft-gemma --gpu B200:2 --sandbox baseten
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

HALO_IMAGES = {
    "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "B300": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}

TRACK_RECIPES = {
    "ft-hf": {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "sft": "recipes/qwen3_4b_sft_warmup.yaml",
        "env-grpo": "recipes/qwen3_4b_env_grpo_whitecircle.yaml",
        "default_gpu": "H100",
        "tool_parser": "hermes",
    },
    "ft-gemma": {
        "base_model": "google/gemma-4-26B-A4B-it",
        "sft": "recipes/gemma4_26b_sft_warmup.yaml",
        "env-grpo": "recipes/gemma4_26b_env_grpo_whitecircle.yaml",
        "default_gpu": "B200",
        "tool_parser": "gemma4",
    },
}


def image_for_gpu(gpu_spec: str) -> str:
    family = gpu_spec.split(":", 1)[0].upper()
    if family not in HALO_IMAGES:
        raise ValueError(f"Unsupported GPU family {family!r}; Halo requires one of {sorted(HALO_IMAGES)}")
    return HALO_IMAGES[family]


def gpu_count(gpu_spec: str) -> int:
    if ":" not in gpu_spec:
        return 1
    return int(gpu_spec.split(":", 1)[1])


def build_launch_plan(
    *,
    stage: str,
    track: str,
    gpu: str,
    sandbox: str,
    vllm_url: str,
    hub_model_id: str,
    output_root: str = "/mnt/halo/checkpoints",
) -> dict[str, Any]:
    if track not in TRACK_RECIPES:
        raise ValueError(f"Unknown track {track!r}; choose from {sorted(TRACK_RECIPES)}")
    if sandbox not in ("baseten", "modal"):
        raise ValueError(f"Unsupported rollout sandbox {sandbox!r}; choose 'baseten' or 'modal'")
    spec = TRACK_RECIPES[track]
    image = image_for_gpu(gpu)
    nproc = gpu_count(gpu)
    run_out = f"{output_root}/{track}-{stage}"

    if stage == "sft":
        cmd = [
            "whitehalo",
            "launch",
            "sft",
            f"/mnt/warden/{spec['sft']}",
            "--nproc",
            str(nproc),
            "--",
            f"--output_dir={run_out}",
            "--report_to=none",
        ]
        if hub_model_id:
            cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
    elif stage == "env-grpo":
        cmd = [
            "whitehalo",
            "launch",
            "grpo/environmental",
            f"/mnt/warden/{spec['env-grpo']}",
            "--nproc",
            str(nproc),
            "--halo-rollout-backend",
            sandbox,
            "--",
            f"--output_dir={run_out}",
            f"--rollout_server_url={vllm_url}",
            "--report_to=none",
        ]
    elif stage == "eval":
        cmd = [
            "python3",
            "/mnt/warden/eval/eval_warden_v2.py",
            "--backend",
            "vllm",
            "--base-url",
            f"{vllm_url.rstrip('/')}/v1",
            "--model",
            hub_model_id or spec["base_model"],
            "--baseline-model",
            spec["base_model"],
            "--seeds",
            "42,137,2026",
            "--output-json",
            f"{run_out}/eval_3seed.json",
        ]
    else:
        raise ValueError(f"Unknown stage {stage!r}; choose 'sft', 'env-grpo', or 'eval'")

    return {
        "track": track,
        "stage": stage,
        "gpu": gpu,
        "nproc": nproc,
        "halo_image": image,
        "rollout_sandbox_backend": sandbox if stage == "env-grpo" else None,
        "vllm_server_url": vllm_url if stage in ("env-grpo", "eval") else None,
        "output_dir": run_out,
        "required_modal_secrets": [
            "huggingface-secret",
            *(["whitecircle-secret", "baseten-secret", "openrouter-secret"] if stage == "env-grpo" else []),
        ],
        "command": cmd,
    }


try:
    import modal
except ImportError:
    modal = None


if modal is not None:
    app = modal.App("warden-omen-v2-halo")
    volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
    PACKAGE_DIR = Path(__file__).resolve().parent

    def _make_image(gpu_spec: str) -> "modal.Image":
        return (
            modal.Image.from_registry(image_for_gpu(gpu_spec))
            .entrypoint([])
            .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
            .env(
                {
                    "PYTHONPATH": "/workspace",
                    "HALO_IN_CONTAINER": "1",
                    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    "HF_HOME": "/mnt/halo/hf",
                    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                    "TMPDIR": "/mnt/halo/tmp",
                    "HALO_DATA_ROOT": "/mnt/halo",
                }
            )
            .add_local_dir(str(PACKAGE_DIR), remote_path="/mnt/warden")
        )

    def _run_whitehalo_stage(
        stage: str, track: str, gpu: str, sandbox: str, vllm_url: str, hub_model_id: str
    ) -> int:
        import subprocess
        import whitehalo as wh

        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        os.chdir("/workspace")

        spec = TRACK_RECIPES[track]
        nproc = gpu_count(gpu)
        out_dir = f"/mnt/halo/checkpoints/{track}-{stage}"

        if stage == "sft":
            overrides = [wh.override("output_dir", out_dir), wh.override("report_to", "none")]
            if hub_model_id:
                overrides.extend([wh.override("push_to_hub", True), wh.override("hub_model_id", hub_model_id)])
            res = wh.sft(wh.config_file(Path(f"/mnt/warden/{spec['sft']}")), nproc=nproc, overrides=overrides)
            volume.commit()
            return int(res.returncode)

        if stage == "env-grpo":
            backend_enum = wh.RolloutBackend.BASETEN if sandbox == "baseten" else wh.RolloutBackend.MODAL
            overrides = [
                wh.override("output_dir", out_dir),
                wh.override("rollout_server_url", vllm_url),
                wh.override("report_to", "none"),
            ]
            res = wh.grpo(
                wh.config_file(Path(f"/mnt/warden/{spec['env-grpo']}")),
                mode=wh.GrpoMode.ENVIRONMENTAL,
                nproc=nproc,
                rollout_backend=backend_enum,
                overrides=overrides,
            )
            volume.commit()
            return int(res.returncode)

        plan = build_launch_plan(
            stage=stage, track=track, gpu=gpu, sandbox=sandbox, vllm_url=vllm_url, hub_model_id=hub_model_id
        )
        proc = subprocess.run(plan["command"], check=False)
        volume.commit()
        return int(proc.returncode)

    @app.function(
        image=_make_image("H100"),
        gpu="H100",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=4 * 3600,
    )
    def run_sft_h100(track: str = "ft-hf", hub_model_id: str = "") -> int:
        return _run_whitehalo_stage("sft", track, "H100", "baseten", "http://127.0.0.1:8000", hub_model_id)

    @app.function(
        image=_make_image("B200"),
        gpu="B200",
        volumes={"/mnt/halo": volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        timeout=4 * 3600,
    )
    def run_sft_b200(track: str = "ft-gemma", hub_model_id: str = "") -> int:
        return _run_whitehalo_stage("sft", track, "B200", "baseten", "http://127.0.0.1:8000", hub_model_id)

    @app.function(
        image=_make_image("H100:2"),
        gpu="H100:2",
        volumes={"/mnt/halo": volume},
        secrets=[
            modal.Secret.from_name("huggingface-secret"),
            modal.Secret.from_name("whitecircle-secret"),
            modal.Secret.from_name("baseten-secret"),
            modal.Secret.from_name("openrouter-secret"),
        ],
        timeout=6 * 3600,
    )
    def run_env_grpo_h100x2(
        track: str = "ft-hf", sandbox: str = "baseten", vllm_url: str = "http://127.0.0.1:8000"
    ) -> int:
        return _run_whitehalo_stage("env-grpo", track, "H100:2", sandbox, vllm_url, "")

    @app.local_entrypoint()
    def main(
        stage: str = "sft",
        track: str = "ft-hf",
        gpu: str = "H100",
        sandbox: str = "baseten",
        vllm_url: str = "http://127.0.0.1:8000",
        hub_model_id: str = "",
    ) -> None:
        if stage == "sft" and gpu.startswith("B200"):
            rc = run_sft_b200.remote(track=track, hub_model_id=hub_model_id)
        elif stage == "sft":
            rc = run_sft_h100.remote(track=track, hub_model_id=hub_model_id)
        elif stage == "env-grpo":
            rc = run_env_grpo_h100x2.remote(track=track, sandbox=sandbox, vllm_url=vllm_url)
        else:
            raise SystemExit(f"Unsupported Modal entrypoint stage {stage!r}")
        if rc != 0:
            raise SystemExit(rc)


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Inspect or validate Modal launch plan for Warden-Omen v2.")
    parser.add_argument("--plan", action="store_true", help="Print validated launch plan JSON and exit 0.")
    parser.add_argument("--stage", choices=("sft", "env-grpo", "eval"), default="env-grpo")
    parser.add_argument("--track", choices=tuple(TRACK_RECIPES), default="ft-gemma")
    parser.add_argument("--gpu", default="B200:2")
    parser.add_argument("--sandbox", choices=("baseten", "modal"), default="baseten")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--hub-model-id", default="")
    args = parser.parse_args()
    plan = build_launch_plan(
        stage=args.stage,
        track=args.track,
        gpu=args.gpu,
        sandbox=args.sandbox,
        vllm_url=args.vllm_url,
        hub_model_id=args.hub_model_id,
    )
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
