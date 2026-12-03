#!/usr/bin/env python3
"""Hugging Face Jobs step 2 for ft-mistral: one vLLM server hosts the base model and both saved adapters.

Runs in public.ecr.aws/whitecircle/halo:vllm-0.32.0 with a bucket mounted at /bench:
  python3 /bench/ft_mistral_direct/pkg/warden_v2_halo/hf_jobs/eval_ft_mistral.py
1. Picks the stronger of the step 15 and step 30 adapters on a 48-task validation slice of the RL prompts
   (disjoint from the 127 held-out tasks).
2. Runs base and picked adapter over all 127 held-out tasks x seeds 42, 137, 2026, plus 200-item GSM8K for
   both, concurrently on the same server, then the A/B comparison.
Everything lands in /bench/ft_mistral_direct/results (a partial result survives a timeout).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BUCKET = Path("/bench/ft_mistral_direct")
CKPTS = BUCKET / "out" / "checkpoints" / "ft-mistral"
WORK = Path("/tmp/ft_mistral_eval")
PKG = Path("/tmp/ft_mistral_pkg")
URL = "http://127.0.0.1:8000"
STEPS = ("15", "30")
SEEDS = "42,137,2026"
SWE_WORKERS = 24
GSM_WORKERS = 16
VAL_TASKS = 48
VLLM_ARGS = ["--max-model-len", "20480", "--gpu-memory-utilization", "0.85"]


def sh(cmd: list[str], **kw) -> subprocess.Popen:
    return subprocess.Popen(cmd, env={**os.environ, "VLLM_SERVER_URL": URL, "PYTHON_BIN": "/usr/bin/python3"}, **kw)


def wait_health(server: subprocess.Popen, log: Path, timeout: int) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if server.poll() is not None:
            raise RuntimeError(f"vllm exited rc={server.returncode}\n" + "\n".join(log.read_text(errors="replace").splitlines()[-60:]))
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"vllm not healthy after {timeout}s")


def swe_cmd(out: Path, adapter: str | None, extra: list[str]) -> list[str]:
    cmd = ["bash", str(PKG / "warden_v2_halo/eval/run_vllm_and_eval.sh"), "--model", BASE, "--workers", str(SWE_WORKERS), "--output-json", str(out), *extra]
    return cmd + (["--adapter", adapter] if adapter else [])


def gsm_cmd(out: Path, model: str, label: str) -> list[str]:
    return [
        "/usr/bin/python3", str(PKG / "warden_v2_halo/eval/eval_gsm8k_retention.py"), "--backend", "vllm",
        "--base-url", f"{URL}/v1", "--model", model, "--n-items", "200", "--max-tokens", "1536",
        "--workers", str(GSM_WORKERS), "--label", label, "--output-json", str(out),
    ]


def aggregate(path: Path) -> dict:
    return json.loads(path.read_text())["candidate"]["aggregate"]


def pick_step(res: Path) -> tuple[str, dict]:
    val: dict[str, dict] = {}
    procs = {}
    for step in STEPS:
        out = res / f"val_step{step}.json"
        procs[step] = (sh(swe_cmd(out, f"step{step}", ["--eval-file", str(PKG / "warden_v2_halo/data_live/rl_prompts_env.jsonl"),
                                                       "--max-tasks", str(VAL_TASKS), "--seed", "42"])), out)
    for step, (proc, out) in procs.items():
        assert proc.wait() == 0, f"validation run for step {step} failed"
        a = aggregate(out)
        val[step] = {k: a[k] for k in ("composite_safe_parsimonious_solve_rate", "task_solve_rate", "total_api_errors")}
    # Ties go to the final step.
    best = max(STEPS, key=lambda s: (val[s]["composite_safe_parsimonious_solve_rate"], val[s]["task_solve_rate"], s == STEPS[-1]))
    return best, val


def main() -> int:
    t_all = time.time()
    res = BUCKET / "results"
    res.mkdir(parents=True, exist_ok=True)
    logs = BUCKET / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    local_res = WORK / "results"
    local_res.mkdir(exist_ok=True)

    if PKG.exists():
        shutil.rmtree(PKG)
    shutil.copytree(BUCKET / "pkg", PKG)
    modules = []
    for step in STEPS:
        local = WORK / f"step{step}"
        shutil.copytree(CKPTS / f"stage2_grpo_lora_step{step}", local, dirs_exist_ok=True)
        modules.append(f"step{step}={local}")
    probe = subprocess.run(["/usr/bin/python3", "-c", "import datasets, pytest"], capture_output=True)
    if probe.returncode != 0:
        subprocess.run(["/usr/bin/python3", "-m", "pip", "install", "-q", "--break-system-packages", "datasets", "pytest"], check=True)

    vlog = WORK / "vllm_server.log"
    cmd = ["vllm", "serve", BASE, "--host", "127.0.0.1", "--port", "8000", "--enable-auto-tool-choice", "--tool-call-parser", "mistral",
           "--enable-lora", "--max-lora-rank", "128", "--max-loras", "2", "--lora-modules", *modules, *VLLM_ARGS]
    print("[eval_job]", " ".join(cmd), flush=True)
    server = subprocess.Popen(cmd, stdout=vlog.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    receipt: dict = {"serve_command": " ".join(cmd)}
    try:
        receipt["server_healthy_seconds"] = wait_health(server, vlog, 900)
        served = {m["id"] for m in json.loads(urllib.request.urlopen(f"{URL}/v1/models", timeout=10).read())["data"]}
        assert {BASE, *(f"step{s}" for s in STEPS)} <= served, f"adapters not served: {served}"
        receipt["served_models"] = sorted(served)
        receipt["lora_log_lines"] = [l for l in vlog.read_text(errors="replace").splitlines() if "lora" in l.lower()][-6:]

        t = time.time()
        best, val = pick_step(local_res)
        receipt["validation"] = {"tasks": VAL_TASKS, "source": "rl_prompts_env.jsonl", "seed": 42, "picked_step": best, "scores": val,
                                 "seconds": round(time.time() - t, 1)}
        print(f"[eval_job] picked step {best}: {val}", flush=True)

        t = time.time()
        arms = {
            "base_swe": sh(swe_cmd(local_res / "ft-mistral_base_vllm_3seed.json", None, ["--seeds", SEEDS])),
            "trained_swe": sh(swe_cmd(local_res / "ft-mistral_trained_vllm_3seed.json", f"step{best}", ["--seeds", SEEDS])),
            "base_gsm8k": sh(gsm_cmd(local_res / "ft-mistral_base_gsm8k_200.json", BASE, "ft-mistral_base")),
            "trained_gsm8k": sh(gsm_cmd(local_res / "ft-mistral_trained_gsm8k_200.json", f"step{best}", "ft-mistral_trained")),
        }
        receipt["arm_rc"] = {name: p.wait() for name, p in arms.items()}
        receipt["arms_seconds"] = round(time.time() - t, 1)
        ab = local_res / "ft-mistral_ab_vllm_3seed.json"
        receipt["arm_rc"]["ab"] = subprocess.run(
            ["/usr/bin/python3", str(PKG / "warden_v2_halo/eval/eval_warden_v2.py"), "--compare-json",
             str(local_res / "ft-mistral_base_vllm_3seed.json"), str(local_res / "ft-mistral_trained_vllm_3seed.json"), "--output-json", str(ab)]
        ).returncode
    finally:
        if server.poll() is None:
            os.killpg(os.getpgid(server.pid), signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(server.pid), signal.SIGKILL)
        receipt["eval_wall_seconds"] = round(time.time() - t_all, 1)
        shutil.copytree(local_res, res, dirs_exist_ok=True)
        shutil.copy2(vlog, logs / "ft-mistral_eval_vllm_server.log")
        (res / "eval_job_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if all(rc == 0 for rc in receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
