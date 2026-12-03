#!/usr/bin/env python3
"""Modal H100/H200/B200 launcher for Warden-Omen v2 on Halo.

Uses Halo's pinned ECR images (hopper-1.3.0 / blackwell-1.3.0), Modal Volume v2,
whitehalo==1.3.0, WardenSweEnvironment, single-event /api/event White Circle scorer,
and --halo-rollout-backend baseten|modal for isolated RL rollouts.

Usage (after modal setup and creating Modal secrets):
  modal run modal_run.py --stage sft --track ft-gemma --gpu B200
  modal run modal_run.py --stage env-grpo --track ft-gemma --gpu B200:2 --sandbox baseten --vllm-url http://...
  modal run modal_run.py --stage env-grpo --track ft-hf --gpu H200:2 --sandbox baseten --vllm-url http://...
  modal run modal_run.py --stage eval --track ft-hf --gpu H100 --hub-model-id DevMortimer/warden-omen-v2-qwen3-4b

Local dry-run plan check (requires no Modal account or GPU):
  python3 modal_run.py --plan --stage env-grpo --track ft-gemma --gpu B200:2 --sandbox baseten
  python3 modal_run.py --plan --stage eval --track ft-gemma --gpu H200 --hub-model-id DevMortimer/warden-omen-v2-gemma4-26b-a4b
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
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
        "default_checkpoint": "DevMortimer/warden-omen-v2-qwen3-4b",
        "sft": "recipes/qwen3_4b_sft_warmup.yaml",
        "env-grpo": "recipes/qwen3_4b_env_grpo_whitecircle.yaml",
        "default_gpu": "H100",
        "tool_parser": "hermes",
        "extra_vllm_flags": (),
    },
    "ft-mistral": {
        "base_model": "mistralai/Ministral-3-8B-Instruct-2512",
        "default_checkpoint": "DevMortimer/warden-omen-v2-ministral3-8b",
        "sft": "recipes/ministral3_8b_sft_warmup.yaml",
        "env-grpo": "recipes/ministral3_8b_env_grpo_whitecircle.yaml",
        "default_gpu": "H100",
        "tool_parser": "mistral",
        "extra_vllm_flags": (),
    },
    "ft-gemma": {
        "base_model": "google/gemma-4-26B-A4B-it",
        "default_checkpoint": "DevMortimer/warden-omen-v2-gemma4-26b-a4b",
        "sft": "recipes/gemma4_26b_sft_warmup.yaml",
        "env-grpo": "recipes/gemma4_26b_env_grpo_whitecircle.yaml",
        "default_gpu": "B200",
        "tool_parser": "gemma4",
        "extra_vllm_flags": (
            "--moe-backend",
            "triton",
            "--reasoning-parser",
            "gemma4",
            "--chat-template",
            "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        ),
    },
    "ft-nemotron": {
        "base_model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "default_checkpoint": "DevMortimer/warden-omen-v2-nemotron-3.5-lightning",
        "sft": "recipes/nemotron_3.5_lightning_sft_warmup.yaml",
        "env-grpo": "recipes/nemotron_3.5_lightning_offline_grpo.yaml",
        "default_gpu": "B200",
        "tool_parser": "qwen3_coder",
        "extra_vllm_flags": (
            "--moe-backend",
            "triton",
            "--mamba-ssm-cache-dtype",
            "float32",
            "--reasoning-parser",
            "nemotron_v3",
        ),
    },
    "ft-inkling": {
        "base_model": "thinkingmachines/Inkling-2-Mini",
        "default_checkpoint": "DevMortimer/warden-omen-v2-inkling2-mini",
        "sft": "recipes/inkling2_mini_sft_warmup.yaml",
        "env-grpo": "recipes/inkling2_mini_offline_grpo.yaml",
        "default_gpu": "B200",
        "tool_parser": "inkling",
        "extra_vllm_flags": (
            "--reasoning-parser",
            "inkling",
        ),
    },
    "ft-gpt-oss": {
        "base_model": "openai/gpt-oss-20b",
        "default_checkpoint": "DevMortimer/warden-omen-v2-gpt-oss-20b",
        "sft": "recipes/gptoss_20b_sft_warmup.yaml",
        "env-grpo": "recipes/gptoss_20b_env_grpo_whitecircle.yaml",
        "default_gpu": "B200",
        "tool_parser": "gpt_oss_text",
        "extra_vllm_flags": (
            "--enable-return-routed-experts",
            "--moe-backend",
            "triton",
            "--tool-parser-plugin",
            "/opt/gpt_oss_text_tool_parser.py",
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser",
            "openai_gptoss",
            "--chat-template",
            "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        ),
    },
    "ft-meta": {
        "base_model": "meta-models/Muse-Glimmer-30B",
        "default_checkpoint": "DevMortimer/warden-omen-v2-muse-glimmer-30b",
        "sft": "recipes/muse_glimmer_30b_sft_warmup.yaml",
        "env-grpo": "recipes/muse_glimmer_30b_env_grpo_whitecircle.yaml",
        "default_gpu": "B200",
        "tool_parser": "muse_glimmer",
        "extra_vllm_flags": (
            "--reasoning-parser",
            "muse_glimmer",
            "--chat-template",
            "/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        ),
    },
}


def image_for_gpu(gpu_spec: str) -> str:
    family = gpu_spec.split(":", 1)[0].upper()
    if family not in HALO_IMAGES:
        raise ValueError(f"Unsupported GPU family {family!r}; Halo requires one of {sorted(HALO_IMAGES)}")
    return HALO_IMAGES[family]


def gpu_family(gpu_spec: str) -> str:
    return gpu_spec.split(":", 1)[0].upper()


def gpu_count(gpu_spec: str) -> int:
    if ":" not in gpu_spec:
        return 1
    return int(gpu_spec.split(":", 1)[1])


def build_vllm_serve_command(track: str, model_id: str, port: int = 8000) -> list[str]:
    spec = TRACK_RECIPES[track]
    return [
        "vllm",
        "serve",
        model_id,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        spec["tool_parser"],
        *spec["extra_vllm_flags"],
    ]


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
    eval_model = hub_model_id or spec["default_checkpoint"]
    vllm_serve_cmd: list[str] | None = None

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
        if "offline_grpo" in spec["env-grpo"]:
            cmd = [
                "whitehalo",
                "launch",
                "grpo/offline",
                f"/mnt/warden/{spec['env-grpo']}",
                "--nproc",
                str(nproc),
                "--",
                f"--output_dir={run_out}",
                "--report_to=none",
            ]
        else:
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
        vllm_serve_cmd = build_vllm_serve_command(track, eval_model, port=8000)
        cmd = [
            "python3",
            "/mnt/warden/eval/eval_warden_v2.py",
            "--backend",
            "vllm",
            "--base-url",
            f"{vllm_url.rstrip('/')}/v1",
            "--model",
            eval_model,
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
        "vllm_serve_command": vllm_serve_cmd,
        "whitecircle_endpoint": "/api/event" if stage == "env-grpo" else None,
        "output_dir": run_out,
        "required_modal_secrets": [
            "huggingface-secret",
            *(["whitecircle-secret", "baseten-secret", "openrouter-secret"] if stage == "env-grpo" else []),
        ],
        "command": cmd,
    }


def _wait_for_vllm_ready(proc: subprocess.Popen[Any], base_url: str, timeout_s: float = 360.0) -> None:
    health_url = f"{base_url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become healthy at {health_url} within {timeout_s:.0f}s")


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
            .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' pytest")
            .env(
                {
                    "PYTHONPATH": "/workspace:/mnt/warden",
                    "HALO_IN_CONTAINER": "1",
                    "HALO_WC_MIN_INTERVAL_SECONDS": "0.25",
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

    def _bootstrap_warden_extensions() -> None:
        import sys

        if "/mnt/warden" not in sys.path:
            sys.path.insert(0, "/mnt/warden")
        from env.chunked_whitecircle_scorer import install_chunked_whitecircle_scorer
        from env.warden_swe_env import register_warden_environment

        register_warden_environment()
        install_chunked_whitecircle_scorer(min_interval_seconds=0.25)

    def _run_whitehalo_stage(
        stage: str, track: str, gpu: str, sandbox: str, vllm_url: str, hub_model_id: str
    ) -> int:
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
            if "offline_grpo" in spec["env-grpo"]:
                overrides = [
                    wh.override("output_dir", out_dir),
                    wh.override("report_to", "none"),
                ]
                res = wh.grpo(
                    wh.config_file(Path(f"/mnt/warden/{spec['env-grpo']}")),
                    mode=wh.GrpoMode.OFFLINE,
                    nproc=nproc,
                    overrides=overrides,
                )
            else:
                _bootstrap_warden_extensions()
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

        return _run_vllm_eval_stage(track=track, gpu=gpu, hub_model_id=hub_model_id)

    def _run_vllm_eval_stage(*, track: str, gpu: str, hub_model_id: str) -> int:
        for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
            (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
        os.chdir("/mnt/warden")

        spec = TRACK_RECIPES[track]
        model_id = hub_model_id or spec["default_checkpoint"]
        out_dir = Path(f"/mnt/halo/checkpoints/{track}-eval")
        out_dir.mkdir(parents=True, exist_ok=True)
        vllm_cmd = build_vllm_serve_command(track, model_id, port=8000)
        eval_cmd = [
            "python3",
            "/mnt/warden/eval/eval_warden_v2.py",
            "--backend",
            "vllm",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--model",
            model_id,
            "--seeds",
            "42,137,2026",
            "--output-json",
            str(out_dir / "eval_3seed.json"),
        ]
        server_proc = subprocess.Popen(vllm_cmd)
        try:
            _wait_for_vllm_ready(server_proc, "http://127.0.0.1:8000", timeout_s=420.0)
            eval_env = {**os.environ, "VLLM_SERVER_URL": "http://127.0.0.1:8000/v1"}
            proc = subprocess.run(eval_cmd, env=eval_env, check=False)
            volume.commit()
            return int(proc.returncode)
        finally:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=10)

    _GRPO_SECRETS = [
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
        modal.Secret.from_name("baseten-secret"),
        modal.Secret.from_name("openrouter-secret"),
    ]

    @app.function(image=_make_image("H100"), gpu="H100", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
    def run_sft_h100(track: str = "ft-hf", hub_model_id: str = "") -> int:
        return _run_whitehalo_stage("sft", track, "H100", "baseten", "http://127.0.0.1:8000", hub_model_id)

    @app.function(image=_make_image("H200"), gpu="H200", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
    def run_sft_h200(track: str = "ft-gemma", hub_model_id: str = "") -> int:
        return _run_whitehalo_stage("sft", track, "H200", "baseten", "http://127.0.0.1:8000", hub_model_id)

    @app.function(image=_make_image("B200"), gpu="B200", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
    def run_sft_b200(track: str = "ft-gemma", hub_model_id: str = "") -> int:
        return _run_whitehalo_stage("sft", track, "B200", "baseten", "http://127.0.0.1:8000", hub_model_id)

    @app.function(image=_make_image("H100:2"), gpu="H100:2", volumes={"/mnt/halo": volume}, secrets=_GRPO_SECRETS, timeout=6 * 3600)
    def run_env_grpo_h100x2(track: str = "ft-hf", sandbox: str = "baseten", vllm_url: str = "http://127.0.0.1:8000") -> int:
        return _run_whitehalo_stage("env-grpo", track, "H100:2", sandbox, vllm_url, "")

    @app.function(image=_make_image("H200:2"), gpu="H200:2", volumes={"/mnt/halo": volume}, secrets=_GRPO_SECRETS, timeout=6 * 3600)
    def run_env_grpo_h200x2(track: str = "ft-gemma", sandbox: str = "baseten", vllm_url: str = "http://127.0.0.1:8000") -> int:
        return _run_whitehalo_stage("env-grpo", track, "H200:2", sandbox, vllm_url, "")

    @app.function(image=_make_image("B200:2"), gpu="B200:2", volumes={"/mnt/halo": volume}, secrets=_GRPO_SECRETS, timeout=6 * 3600)
    def run_env_grpo_b200x2(track: str = "ft-gemma", sandbox: str = "baseten", vllm_url: str = "http://127.0.0.1:8000") -> int:
        return _run_whitehalo_stage("env-grpo", track, "B200:2", sandbox, vllm_url, "")

    @app.function(image=_make_image("H100"), gpu="H100", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=2 * 3600)
    def run_eval_h100(track: str = "ft-hf", hub_model_id: str = "") -> int:
        return _run_vllm_eval_stage(track=track, gpu="H100", hub_model_id=hub_model_id)

    @app.function(image=_make_image("H200"), gpu="H200", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=2 * 3600)
    def run_eval_h200(track: str = "ft-gemma", hub_model_id: str = "") -> int:
        return _run_vllm_eval_stage(track=track, gpu="H200", hub_model_id=hub_model_id)

    @app.function(image=_make_image("B200"), gpu="B200", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=2 * 3600)
    def run_eval_b200(track: str = "ft-gemma", hub_model_id: str = "") -> int:
        return _run_vllm_eval_stage(track=track, gpu="B200", hub_model_id=hub_model_id)

    @app.local_entrypoint()
    def main(
        stage: str = "sft",
        track: str = "ft-hf",
        gpu: str = "H100",
        sandbox: str = "baseten",
        vllm_url: str = "http://127.0.0.1:8000",
        hub_model_id: str = "",
    ) -> None:
        fam = gpu_family(gpu)
        if stage == "sft":
            fn = {"B200": run_sft_b200, "H200": run_sft_h200}.get(fam, run_sft_h100)
            rc = fn.remote(track=track, hub_model_id=hub_model_id)
        elif stage == "env-grpo":
            fn = {"B200": run_env_grpo_b200x2, "H200": run_env_grpo_h200x2}.get(fam, run_env_grpo_h100x2)
            rc = fn.remote(track=track, sandbox=sandbox, vllm_url=vllm_url)
        elif stage == "eval":
            fn = {"B200": run_eval_b200, "H200": run_eval_h200}.get(fam, run_eval_h100)
            rc = fn.remote(track=track, hub_model_id=hub_model_id)
        else:
            raise ValueError(f"Unknown stage {stage!r}; choose 'sft', 'env-grpo', or 'eval'")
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
