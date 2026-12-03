#!/usr/bin/env python3
"""Modal H200 driver for the remaining ft-* tracks: Halo offline GRPO, adapter serving on vLLM, 3-seed eval.

Run with MODAL_IMAGE_BUILDER_VERSION=2025.06 (Halo's guide):
  modal run modal_ft_14of14.py::smoke_meta
  modal run modal_ft_14of14.py::train --track ft-gpt-oss
  modal run modal_ft_14of14.py::evaluate --track ft-gpt-oss
Receipts land in ./receipts. Everything a track writes lives under /mnt/halo/ft14/<track>/ on the volume.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
STAGE = HERE / "stage"
RECEIPTS = HERE / "receipts"
TAG = "1.3.0"
HOPPER = f"public.ecr.aws/whitecircle/halo:hopper-{TAG}"
VLLM = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
VROOT = "/mnt/halo/ft14"
HF_ENV = {"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TOKENIZERS_PARALLELISM": "false"}
SEEDS = "42,137,2026"

app = modal.App("halo-ft-14of14")
volume = modal.Volume.from_name("halo-tournament-vol", create_if_missing=True, version=2)

# Per track vLLM flags. gpt-oss parsers are plugins shipped in the vLLM image under /opt.
EVAL_SPECS = {
    "ft-gpt-oss": {
        "base": "openai/gpt-oss-20b",
        "revision": None,
        "tool_parser": "gpt_oss_text",
        "args": [
            "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser", "openai_gptoss",
            "--chat-template", "/mnt/stage/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
            "--max-model-len", "12288", "--gpu-memory-utilization", "0.88",
        ],
    },
    "ft-gemma": {
        "base": "google/gemma-4-26B-A4B-it",
        "revision": None,
        "tool_parser": "gemma4",
        "args": [
            "--moe-backend", "triton",
            "--reasoning-parser", "gemma4",
            "--chat-template", "/mnt/stage/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
            "--max-model-len", "12288", "--gpu-memory-utilization", "0.88",
        ],
    },
    "ft-inkling": {
        "base": "thinkingmachines/Inkling-2-Mini",
        "revision": None,
        "server": "hf",
        "workers": 48,
        "tool_parser": None,
        "args": [],
    },
    "ft-meta": {
        "base": "meta-models/Muse-Glimmer-30B",
        "revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
        "tool_parser": "muse_glimmer",
        "args": [
            "--reasoning-parser", "muse_glimmer",
            "--chat-template", "/mnt/stage/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
            "--max-model-len", "12288", "--gpu-memory-utilization", "0.88",
        ],
    },
}


def _train_image() -> modal.Image:
    return (
        modal.Image.from_registry(HOPPER)
        .entrypoint([])
        .run_commands("pip install -q pytest hatchling editables 'whitecircle>=0.1.0,<0.2.0'")
        .env(
            {
                **HF_ENV,
                "HALO_IN_CONTAINER": "1",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
        .add_local_dir(str(STAGE), remote_path="/mnt/stage", ignore=lambda p: "__pycache__" in p.parts)
    )


def _vllm_image() -> modal.Image:
    # The vLLM image's python is not on PATH where Modal looks: add a clean one for the Modal client,
    # leave vllm and its deps in /usr/bin/python3 untouched.
    return (
        modal.Image.from_registry(VLLM, add_python="3.12")
        .entrypoint([])
        .run_commands("python -m pip install -q modal")
        .env(HF_ENV)
        .add_local_dir(str(STAGE), remote_path="/mnt/stage", ignore=lambda p: "__pycache__" in p.parts)
    )


SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _sh(cmd, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=isinstance(cmd, str), text=True, **kw)


def _tail(path: Path, n: int = 40) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-n:]) if path.exists() else ""


def _wait_health(server: subprocess.Popen, log: Path, timeout: int) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited rc={server.returncode}\n{_tail(log, 60)}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"vllm not healthy after {timeout}s\n{_tail(log, 60)}")


def _stop(server: subprocess.Popen) -> None:
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


def _train_impl(track: str) -> dict:
    out_dir = Path(VROOT) / track
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(f"/tmp/ft14_{track}")
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    live = STAGE_REMOTE / "warden_v2_halo" / "data_live"
    for name in ("offline_grpo_wc_scored.jsonl", "sft_train_replay.jsonl", "sft_train_gentle.jsonl"):
        shutil.copy2(live / name, data / name)
    for name in ("wc_live_scoring_receipt.json", "whitecircle_receipt.json"):
        shutil.copy2(STAGE_REMOTE / "warden_v2_halo" / "wc_live_scoring_receipt.json", data / name)
    t0 = time.time()
    rc = _sh(
        [
            sys.executable, str(STAGE_REMOTE / "warden_v2_halo/halo_native/run_halo_native_train.py"),
            "--pkg-dir", str(STAGE_REMOTE), "--out-root", str(root), "--tracks", track,
        ],
        cwd="/tmp",
    ).returncode
    wall = round(time.time() - t0, 1)
    for sub in ("checkpoints", "logs"):
        src = root / sub
        if src.exists():
            shutil.copytree(src, out_dir / sub, dirs_exist_ok=True)
    volume.commit()
    manifest = out_dir / "checkpoints" / track / "train_manifest.json"
    adapter = out_dir / "checkpoints" / track / "stage2_grpo_lora"
    return {
        "track": track,
        "rc": rc,
        "wall_seconds": wall,
        "manifest": json.loads(manifest.read_text()) if manifest.exists() else None,
        "adapter_files": sorted(p.name for p in adapter.iterdir()) if adapter.exists() else [],
        "adapter_bytes": sum(p.stat().st_size for p in adapter.iterdir()) if adapter.exists() else 0,
        "log_tail": _tail(out_dir / "logs" / f"{track}_halo_launch_offline_grpo.log", 25),
    }


STAGE_REMOTE = Path("/mnt/stage")


@app.function(image=_train_image(), gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=2 * 3600)
def train_h200(track: str) -> dict:
    return _train_impl(track)


def _warden_tmp() -> Path:
    dst = Path("/tmp/warden_v2_halo")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(STAGE_REMOTE / "warden_v2_halo", dst)
    return dst


def _ensure_eval_deps() -> None:
    probe = _sh(["/usr/bin/python3", "-c", "import datasets, pytest"], capture_output=True)
    if probe.returncode != 0:
        _sh(["/usr/bin/python3", "-m", "pip", "install", "-q", "--break-system-packages", "datasets", "pytest"], check=True)


def _serve(track: str, adapter: str | None, log: Path, extra_lora: bool = True) -> subprocess.Popen:
    spec = EVAL_SPECS[track]
    if spec.get("server") == "hf":
        cmd = ["/usr/bin/python3", "/mnt/stage/warden_v2_halo/eval/hf_inkling_server.py", spec["base"], "--port", "8000"]
        if adapter:
            cmd += ["--enable-lora", "--max-lora-rank", "128", "--lora-modules", f"warden_adapter={adapter}"]
        print("[serve]", " ".join(cmd), flush=True)
        return subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    cmd = [
        "vllm", "serve", spec["base"], "--host", "127.0.0.1", "--port", "8000",
        "--enable-auto-tool-choice", "--tool-call-parser", spec["tool_parser"],
    ]
    if spec["revision"]:
        cmd += ["--revision", spec["revision"]]
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", "128", "--lora-modules", f"warden_adapter={adapter}"]
    cmd += spec["args"]
    print("[serve]", " ".join(cmd), flush=True)
    lf = log.open("w")
    return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)


def _run_eval(
    track: str, warden: Path, res: Path, label: str, adapter: bool, extra: list[str], env: dict[str, str]
) -> dict:
    spec = EVAL_SPECS[track]
    out = res / f"{track}_{label}_vllm_3seed.json"
    cmd = [
        "bash", str(warden / "eval/run_vllm_and_eval.sh"), "--model", spec["base"],
        "--seeds", SEEDS, "--workers", str(spec.get("workers", 16)), "--output-json", str(out), *extra,
    ]
    if adapter:
        cmd += ["--adapter", "warden_adapter"]
    t0 = time.time()
    rc = _sh(cmd, env={**env, "PYTHON_BIN": "/usr/bin/python3"}).returncode
    return {"label": label, "rc": rc, "seconds": round(time.time() - t0, 1), "json": str(out)}


def _run_gsm8k(
    track: str, warden: Path, res: Path, label: str, model: str, baseline: Path | None, env: dict[str, str], items: int = 200
) -> dict:
    out = res / f"{track}_{label}_gsm8k_{items}.json"
    cmd = [
        "/usr/bin/python3", str(warden / "eval/eval_gsm8k_retention.py"), "--backend", "vllm",
        "--base-url", "http://127.0.0.1:8000/v1", "--model", model, "--n-items", str(items),
        "--max-tokens", "1536", "--workers", str(EVAL_SPECS[track].get("workers", 32)), "--label", f"{track}_{label}", "--output-json", str(out),
    ]
    if baseline:
        cmd += ["--compare-baseline-json", str(baseline)]
    t0 = time.time()
    rc = _sh(cmd, env=env).returncode
    return {"label": f"gsm8k_{label}", "rc": rc, "seconds": round(time.time() - t0, 1), "json": str(out)}


def _eval_impl(track: str, max_tasks: int = 0, smoke: bool = False, gsm_only: int = 0) -> dict:
    """One vLLM server hosts base and adapter, so both arms see the same engine, GPU and seeds."""
    _ensure_eval_deps()
    volume.reload()
    spec = EVAL_SPECS[track]
    adapter = Path(VROOT) / track / "checkpoints" / track / "stage2_grpo_lora"
    assert (adapter / "adapter_model.safetensors").exists(), f"missing adapter {adapter}"
    res = Path(VROOT) / track / ("results_smoke" if smoke else "results")
    logs = Path(VROOT) / track / "logs"
    res.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    warden = _warden_tmp()
    vlog = logs / f"{track}_eval_vllm_server.log"
    server = _serve(track, str(adapter), vlog)
    steps: list[dict] = []
    env = {**os.environ, "VLLM_SERVER_URL": "http://127.0.0.1:8000"}
    t0 = time.time()
    try:
        healthy = _wait_health(server, vlog, 1800)
        loaded = [l for l in vlog.read_text(errors="replace").splitlines() if "lora" in l.lower() or "adapter" in l.lower()][-6:]
        cap = ["--max-tasks", str(max_tasks)] if max_tasks else []
        if not gsm_only:  # gsm_only resumes a run whose SWE arms are already on the volume
            steps.append(_run_eval(track, warden, res, "base", False, cap, env))
            volume.commit()
            steps.append(_run_eval(track, warden, res, "trained", True, cap, env))
            volume.commit()
        if not smoke:
            items = gsm_only or 200
            steps.append(_run_gsm8k(track, warden, res, "base", spec["base"], None, env, items))
            steps.append(
                _run_gsm8k(track, warden, res, "trained", "warden_adapter", res / f"{track}_base_gsm8k_{items}.json", env, items)
            )
        ab = res / f"{track}_ab_vllm_3seed.json"
        steps.append(
            {
                "label": "ab",
                "rc": _sh(
                    [
                        "/usr/bin/python3", str(warden / "eval/eval_warden_v2.py"), "--compare-json",
                        str(res / f"{track}_base_vllm_3seed.json"), str(res / f"{track}_trained_vllm_3seed.json"),
                        "--output-json", str(ab),
                    ]
                ).returncode,
                "json": str(ab),
            }
        )
    finally:
        _stop(server)
        volume.commit()
    return {
        "track": track,
        "server_healthy_seconds": healthy,
        "lora_log_lines": loaded,
        "steps": steps,
        "eval_wall_seconds": round(time.time() - t0, 1),
        "results": {p.name: json.loads(p.read_text()) for p in res.glob(f"{track}_*.json")},
    }


@app.function(image=_vllm_image(), gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3 * 3600)
def eval_h200(track: str) -> dict:
    return _eval_impl(track)


@app.function(image=_train_image(), gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3 * 3600)
def eval_hf_h200(track: str, max_tasks: int = 0, smoke: bool = False, gsm_only: int = 0) -> dict:
    return _eval_impl(track, max_tasks, smoke, gsm_only)


@app.function(image=_vllm_image(), gpu="H200", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3600)
def smoke_meta_h200(max_tasks: int) -> dict:
    """Serve the folded r=128 ft-meta adapter on the raw base in one step and run a short slice."""
    _ensure_eval_deps()
    volume.reload()
    track = "ft-meta"
    adapter = Path(VROOT) / "meta_smoke" / "adapter"
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    res = Path(VROOT) / "meta_smoke"
    warden = _warden_tmp()
    vlog = res / "vllm_server.log"
    server = _serve(track, str(adapter), vlog)
    env = {**os.environ, "VLLM_SERVER_URL": "http://127.0.0.1:8000"}
    t0 = time.time()
    try:
        healthy = _wait_health(server, vlog, 1800)
        loaded = [l for l in vlog.read_text(errors="replace").splitlines() if "lora" in l.lower()][-8:]
        out = res / "smoke_trained_slice.json"
        rc = _sh(
            [
                "bash", str(warden / "eval/run_vllm_and_eval.sh"), "--model", EVAL_SPECS[track]["base"],
                "--adapter", "warden_adapter", "--seed", "42", "--max-tasks", str(max_tasks), "--workers", "16",
                "--include-episodes", "--output-json", str(out),
            ],
            env={**env, "PYTHON_BIN": "/usr/bin/python3"},
        ).returncode
        models = json.loads(urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=10).read())
    finally:
        _stop(server)
        volume.commit()
    return {
        "adapter_rank": cfg["r"],
        "adapter_alpha": cfg["lora_alpha"],
        "adapter_targets": cfg["target_modules"],
        "server_healthy_seconds": healthy,
        "lora_log_lines": loaded,
        "served_models": [m["id"] for m in models["data"]],
        "eval_rc": rc,
        "eval_seconds": round(time.time() - t0, 1),
        "result": json.loads(out.read_text()) if out.exists() else None,
    }


def _write(name: str, payload: dict) -> Path:
    RECEIPTS.mkdir(exist_ok=True)
    path = RECEIPTS / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return path


def _billing() -> str:
    return _sh([str(Path.home() / ".local/bin/modal"), "billing", "summary"], capture_output=True).stdout.strip()


@app.local_entrypoint()
def smoke_meta(max_tasks: int = 20) -> None:
    src = HERE.parent / "hf-release-kit/staged_private_hf/warden-omen-v2-muse-glimmer-30b"
    with volume.batch_upload(force=True) as up:
        up.put_directory(str(src), f"{VROOT.removeprefix('/mnt/halo')}/meta_smoke/adapter")
    before = _billing()
    result = smoke_meta_h200.remote(max_tasks)
    _write("folded_r128_vllm_smoke_receipt.json", {"billing_before": before, "billing_after": _billing(), **result})


@app.local_entrypoint()
def train(track: str) -> None:
    before = _billing()
    result = train_h200.remote(track)
    print(_write(f"train_{track}.json", {"billing_before": before, "billing_after": _billing(), **result}))
    if result["rc"] != 0:
        raise SystemExit(result["rc"])


@app.local_entrypoint()
def evaluate(track: str, max_tasks: int = 0, smoke: bool = False, gsm_only: int = 0) -> None:
    before = _billing()
    result = eval_hf_h200.remote(track, max_tasks, smoke, gsm_only) if EVAL_SPECS[track].get("server") == "hf" else eval_h200.remote(track)
    print(_write(f"eval_{track}.json", {"billing_before": before, "billing_after": _billing(), **result}))
