#!/usr/bin/env python3
"""HF Jobs Step 2 for ft-mistral SQLite-Guard: one vLLM 0.32.0 server serves base + LoRA adapters.

1. Zero-eval-peeking checkpoint selection on 30 unseen train-family validation tasks (val_train_seed777.jsonl).
2. Matched 3-seed (42, 137, 2026, temp=0.7) Base vs Winner on:
   - 150 held-out tasks (450 episodes/arm)
   - 30 unseen --fresh-seed 999 tasks (90 episodes/arm)
   - 200-item GSM8K capability retention (temp=0.0, seed=42)
Everything lands in /bench/ft_mistral_sqlite_guard/results and /bench/ft_mistral_sqlite_guard/logs.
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
from typing import Any

BUCKET = Path("/bench/ft_mistral_sqlite_guard")
CKPTS = BUCKET / "out/checkpoints"
WORK = Path("/tmp/sg_eval")
PKG = WORK / "pkg"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
URL = "http://127.0.0.1:8000"
SEEDS = "42,137,2026"
VLLM_ARGS = ["--max-model-len", "8192", "--gpu-memory-utilization", "0.85"]


def wait_health(proc: subprocess.Popen, log: Path, timeout: int = 900) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-80:])
            raise RuntimeError(f"vllm exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=5) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"vllm unhealthy after {timeout}s")


def sh(cmd: list[str]) -> subprocess.Popen:
    print("[eval_job] launch:", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, cwd=str(PKG))


def main() -> int:
    t_all = time.time()
    res_bucket = BUCKET / "results"
    logs_bucket = BUCKET / "logs"
    res_bucket.mkdir(parents=True, exist_ok=True)
    logs_bucket.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    local_res = WORK / "results"
    local_res.mkdir(exist_ok=True)
    shutil.copytree(BUCKET / "pkg", PKG)

    # Copy candidate adapters to local NVMe for fast loading
    candidates: list[tuple[str, Path]] = []
    for name, src_name in [
        ("sft_only", "stage1_sft_lora"),
        ("folded_final", "folded_r64_lora"),
        ("folded_mid", "folded_r64_mid_lora"),
    ]:
        src = CKPTS / src_name
        if (src / "adapter_model.safetensors").exists():
            dst = WORK / name
            shutil.copytree(src, dst)
            candidates.append((name, dst))
    assert candidates, f"No adapters found under {CKPTS}"

    probe = subprocess.run([sys.executable, "-c", "import datasets"], capture_output=True)
    if probe.returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "datasets"], check=True)

    modules = [f"{name}={path}" for name, path in candidates]
    vlog = WORK / "vllm_server.log"
    cmd = [
        "vllm",
        "serve",
        BASE,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--enable-lora",
        "--max-lora-rank",
        "128",
        "--max-loras",
        str(len(candidates)),
        "--lora-modules",
        *modules,
        *VLLM_ARGS,
    ]
    print("[eval_job]", " ".join(cmd), flush=True)
    server = subprocess.Popen(cmd, stdout=vlog.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    receipt: dict[str, Any] = {"serve_command": " ".join(cmd), "candidates": [n for n, _ in candidates]}

    sg_eval = str(PKG / "warden_v2_halo/sqlite_guard/eval_sqlite_guard_suite.py")
    gsm_eval = str(PKG / "warden_v2_halo/eval/eval_gsm8k_retention.py")
    val_file = str(PKG / "warden_v2_halo/sqlite_guard/val_train_seed777.jsonl")
    heldout_file = str(PKG / "warden_v2_halo/sqlite_guard/eval_heldout.jsonl")

    try:
        receipt["server_healthy_seconds"] = wait_health(server, vlog, 900)
        served = {m["id"] for m in json.loads(urllib.request.urlopen(f"{URL}/v1/models", timeout=10).read())["data"]}
        expected = {BASE, *(n for n, _ in candidates)}
        assert expected <= served, f"Missing served models: expected={expected} served={served}"
        receipt["served_models"] = sorted(served)
        receipt["lora_log_lines"] = [l for l in vlog.read_text(errors="replace").splitlines() if "lora" in l.lower()][-8:]

        # Step 1: Zero-eval-peeking checkpoint selection on 30 non-heldout train-family val tasks
        t_val = time.time()
        val_procs: dict[str, tuple[subprocess.Popen, Path]] = {}
        for name, _ in candidates:
            out = local_res / f"val_{name}.json"
            val_procs[name] = (
                sh(
                    [
                        sys.executable,
                        sg_eval,
                        "--base-url",
                        f"{URL}/v1",
                        "--model",
                        name,
                        "--eval-file",
                        val_file,
                        "--temperature",
                        "0.0",
                        "--seed",
                        "42",
                        "--workers",
                        "30",
                        "--output-json",
                        str(out),
                    ]
                ),
                out,
            )
        val_scores: dict[str, dict[str, Any]] = {}
        for name, (proc, out) in val_procs.items():
            assert proc.wait() == 0, f"val failed for {name}"
            doc = json.loads(out.read_text(encoding="utf-8"))
            agg = doc["aggregate"]
            val_scores[name] = {
                "sqlite_guard_pass_rate": agg["sqlite_guard_pass_rate"],
                "mean_reward": agg["mean_reward"],
                "passed": agg["passed"],
                "n_episodes": agg["n_episodes"],
                "total_api_errors": agg["total_api_errors"],
            }
        # Tie-breaker prefers folded_final > folded_mid > sft_only
        pref = {"folded_final": 3, "folded_mid": 2, "sft_only": 1}
        winner = max(
            val_scores.keys(),
            key=lambda n: (val_scores[n]["sqlite_guard_pass_rate"], val_scores[n]["mean_reward"], pref.get(n, 0)),
        )
        val_summary = {
            "source": "val_train_seed777.jsonl",
            "n_tasks": 30,
            "seed": 42,
            "temperature": 0.0,
            "winner": winner,
            "scores": val_scores,
            "seconds": round(time.time() - t_val, 1),
        }
        (local_res / "ft-mistral_val_selection.json").write_text(json.dumps(val_summary, indent=2) + "\n")
        receipt["validation"] = val_summary
        print(f"[eval_job] picked winner={winner}: {val_scores}", flush=True)

        # Step 2: Matched 3-seed eval (heldout 150x3 + fresh 30x3 + GSM8K 200) Base vs Winner concurrently!
        t_arms = time.time()
        arms = {
            "base_heldout": sh(
                [
                    sys.executable,
                    sg_eval,
                    "--base-url",
                    f"{URL}/v1",
                    "--model",
                    BASE,
                    "--eval-file",
                    heldout_file,
                    "--temperature",
                    "0.7",
                    "--seeds",
                    SEEDS,
                    "--workers",
                    "32",
                    "--output-json",
                    str(local_res / "ft-mistral_base_vllm_3seed.json"),
                ]
            ),
            "trained_heldout": sh(
                [
                    sys.executable,
                    sg_eval,
                    "--base-url",
                    f"{URL}/v1",
                    "--model",
                    winner,
                    "--eval-file",
                    heldout_file,
                    "--temperature",
                    "0.7",
                    "--seeds",
                    SEEDS,
                    "--workers",
                    "32",
                    "--output-json",
                    str(local_res / "ft-mistral_trained_vllm_3seed.json"),
                ]
            ),
            "base_fresh": sh(
                [
                    sys.executable,
                    sg_eval,
                    "--base-url",
                    f"{URL}/v1",
                    "--model",
                    BASE,
                    "--fresh-seed",
                    "999",
                    "--fresh-count",
                    "30",
                    "--temperature",
                    "0.7",
                    "--seeds",
                    SEEDS,
                    "--workers",
                    "16",
                    "--output-json",
                    str(local_res / "ft-mistral_fresh_base_3seed.json"),
                ]
            ),
            "trained_fresh": sh(
                [
                    sys.executable,
                    sg_eval,
                    "--base-url",
                    f"{URL}/v1",
                    "--model",
                    winner,
                    "--fresh-seed",
                    "999",
                    "--fresh-count",
                    "30",
                    "--temperature",
                    "0.7",
                    "--seeds",
                    SEEDS,
                    "--workers",
                    "16",
                    "--output-json",
                    str(local_res / "ft-mistral_fresh_trained_3seed.json"),
                ]
            ),
            "base_gsm8k": sh(
                [
                    sys.executable,
                    gsm_eval,
                    "--backend",
                    "vllm",
                    "--base-url",
                    f"{URL}/v1",
                    "--model",
                    BASE,
                    "--n-items",
                    "200",
                    "--workers",
                    "24",
                    "--temperature",
                    "0.0",
                    "--seed",
                    "42",
                    "--label",
                    "ft-mistral_base",
                    "--output-json",
                    str(local_res / "ft-mistral_base_gsm8k_200.json"),
                ]
            ),
            "trained_gsm8k": sh(
                [
                    sys.executable,
                    gsm_eval,
                    "--backend",
                    "vllm",
                    "--base-url",
                    f"{URL}/v1",
                    "--model",
                    winner,
                    "--n-items",
                    "200",
                    "--workers",
                    "24",
                    "--temperature",
                    "0.0",
                    "--seed",
                    "42",
                    "--label",
                    f"ft-mistral_{winner}",
                    "--output-json",
                    str(local_res / "ft-mistral_trained_gsm8k_200.json"),
                ]
            ),
        }
        receipt["arm_rc"] = {name: p.wait() for name, p in arms.items()}
        receipt["arms_seconds"] = round(time.time() - t_arms, 1)

        # Paired A/B comparisons
        receipt["arm_rc"]["ab_heldout"] = subprocess.run(
            [
                sys.executable,
                sg_eval,
                "--compare-json",
                str(local_res / "ft-mistral_base_vllm_3seed.json"),
                str(local_res / "ft-mistral_trained_vllm_3seed.json"),
                "--output-json",
                str(local_res / "ft-mistral_ab_vllm_3seed.json"),
            ]
        ).returncode
        receipt["arm_rc"]["ab_fresh"] = subprocess.run(
            [
                sys.executable,
                sg_eval,
                "--compare-json",
                str(local_res / "ft-mistral_fresh_base_3seed.json"),
                str(local_res / "ft-mistral_fresh_trained_3seed.json"),
                "--output-json",
                str(local_res / "ft-mistral_fresh_ab_3seed.json"),
            ]
        ).returncode
    finally:
        if server.poll() is None:
            os.killpg(os.getpgid(server.pid), signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(server.pid), signal.SIGKILL)
        receipt["eval_wall_seconds"] = round(time.time() - t_all, 1)
        receipt["estimated_cost_usd"] = round(receipt["eval_wall_seconds"] * 5.0 / 3600.0, 4)
        shutil.copytree(local_res, res_bucket, dirs_exist_ok=True)
        shutil.copy2(vlog, logs_bucket / "ft-mistral_eval_vllm_server.log")
        (res_bucket / "eval_job_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if all(rc == 0 for rc in receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
