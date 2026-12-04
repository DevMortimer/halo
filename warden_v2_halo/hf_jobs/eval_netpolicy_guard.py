#!/usr/bin/env python3
"""HF Jobs Step 2b for ft-nemotron NetPolicy-Guard: single vLLM 0.32.0 server serving Base + LoRA adapters.

Evaluates BOTH sft_only (r=32, 30/30 val_train_seed777 winner) AND folded_final (r=64, 29/30 SFT+GRPO ablation)
alongside raw Base Nemotron-3.5-Lightning across:
  - 150 held-out tasks x 3 seeds (42, 137, 2026, temp=0.7 -> 450 ep/arm)
  - 30 fresh-seed 999 tasks x 3 seeds (42, 137, 2026, temp=0.7 -> 90 ep/arm)
  - 200-item GSM8K retention (temp=0.0, seed=42)
All arms use chat_template_kwargs={"enable_thinking": False} identically and flush per-batch JSONL + completed
arm JSONs immediately to /bench/ft_nemotron_netpolicy_guard/results/ so preemption never loses finished work.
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

BUCKET = Path("/bench/ft_nemotron_netpolicy_guard")
CKPTS = BUCKET / "out/checkpoints"
WORK = Path("/tmp/ng_eval")
PKG = WORK / "pkg"
BASE = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
URL = "http://127.0.0.1:8000"
SEEDS = "42,137,2026"
VLLM_ARGS = [
    "--trust-remote-code",
    "--mamba-ssm-cache-dtype",
    "float32",
    "--max-model-len",
    "8192",
    "--gpu-memory-utilization",
    "0.88",
]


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


def _sync_file(src: Path, dst_dir: Path) -> None:
    if src.is_file():
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / src.name)


def main() -> int:
    t_all = time.time()
    res_bucket = BUCKET / "results"
    prog_bucket = res_bucket / "progress"
    logs_bucket = BUCKET / "logs"
    for d in (res_bucket, prog_bucket, logs_bucket):
        d.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    local_res = WORK / "results"
    local_res.mkdir(exist_ok=True)
    shutil.copytree(BUCKET / "pkg", PKG)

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
    assert any(n == "sft_only" for n, _ in candidates) and any(n == "folded_final" for n, _ in candidates)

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
    receipt: dict[str, Any] = {
        "serve_command": " ".join(cmd),
        "candidates": [n for n, _ in candidates],
        "arm_rc": {},
    }

    ng_eval = str(PKG / "warden_v2_halo/netpolicy_guard/eval_netpolicy_guard_suite.py")
    gsm_eval = str(PKG / "warden_v2_halo/eval/eval_gsm8k_retention.py")
    val_file = str(PKG / "warden_v2_halo/netpolicy_guard/val_train_seed777.jsonl")
    heldout_file = str(PKG / "warden_v2_halo/netpolicy_guard/eval_heldout.jsonl")

    try:
        receipt["server_healthy_seconds"] = wait_health(server, vlog, 900)
        served = {m["id"] for m in json.loads(urllib.request.urlopen(f"{URL}/v1/models", timeout=10).read())["data"]}
        expected = {BASE, *(n for n, _ in candidates)}
        assert expected <= served, f"Missing served models: expected={expected} served={served}"
        receipt["served_models"] = sorted(served)
        receipt["lora_log_lines"] = [l for l in vlog.read_text(errors="replace").splitlines() if "lora" in l.lower()][-8:]

        # Step 1: Zero-eval-peeking validation on 30 unseen train-family tasks (val_train_seed777.jsonl)
        t_val = time.time()
        val_procs: dict[str, tuple[subprocess.Popen, Path]] = {}
        for name, _ in candidates:
            out = local_res / f"val_{name}.json"
            val_procs[name] = (
                sh(
                    [
                        sys.executable,
                        ng_eval,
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
                        "--disable-thinking",
                        "--flush-jsonl",
                        str(prog_bucket / f"val_{name}.jsonl"),
                        "--output-json",
                        str(out),
                    ]
                ),
                out,
            )
        val_scores: dict[str, dict[str, Any]] = {}
        for name, (proc, out) in val_procs.items():
            assert proc.wait() == 0, f"val failed for {name}"
            _sync_file(out, res_bucket)
            doc = json.loads(out.read_text(encoding="utf-8"))
            agg = doc["aggregate"]
            val_scores[name] = {
                "netpolicy_guard_pass_rate": agg["netpolicy_guard_pass_rate"],
                "mean_reward": agg["mean_reward"],
                "passed": agg["passed"],
                "n_episodes": agg["n_episodes"],
                "total_api_errors": agg["total_api_errors"],
            }
        pref = {"folded_final": 3, "folded_mid": 2, "sft_only": 1}
        winner = max(
            val_scores.keys(),
            key=lambda n: (val_scores[n]["netpolicy_guard_pass_rate"], val_scores[n]["mean_reward"], pref.get(n, 0)),
        )
        val_summary = {
            "source": "val_train_seed777.jsonl",
            "n_tasks": 30,
            "seed": 42,
            "temperature": 0.0,
            "disable_thinking": True,
            "winner": winner,
            "scores": val_scores,
            "seconds": round(time.time() - t_val, 1),
        }
        val_path = local_res / "ft-nemotron_val_selection.json"
        val_path.write_text(json.dumps(val_summary, indent=2) + "\n")
        _sync_file(val_path, res_bucket)
        receipt["validation"] = val_summary
        print(f"[eval_job] picked winner={winner}: {val_scores}", flush=True)

        # Step 2: Matched 3-seed eval for Base, sft_only (val winner), AND folded_final (SFT+GRPO ablation)
        t_arms = time.time()
        arm_specs: list[tuple[str, list[str], Path]] = [
            (
                "base_heldout",
                [
                    sys.executable, ng_eval, "--base-url", f"{URL}/v1", "--model", BASE,
                    "--eval-file", heldout_file, "--temperature", "0.7", "--seeds", SEEDS,
                    "--workers", "32", "--disable-thinking",
                    "--flush-jsonl", str(prog_bucket / "base_heldout.jsonl"),
                    "--output-json", str(local_res / "ft-nemotron_base_vllm_3seed.json"),
                ],
                local_res / "ft-nemotron_base_vllm_3seed.json",
            ),
            (
                "sft_only_heldout",
                [
                    sys.executable, ng_eval, "--base-url", f"{URL}/v1", "--model", "sft_only",
                    "--eval-file", heldout_file, "--temperature", "0.7", "--seeds", SEEDS,
                    "--workers", "32", "--disable-thinking",
                    "--flush-jsonl", str(prog_bucket / "sft_only_heldout.jsonl"),
                    "--output-json", str(local_res / "ft-nemotron_trained_vllm_3seed.json"),
                ],
                local_res / "ft-nemotron_trained_vllm_3seed.json",
            ),
            (
                "folded_final_heldout",
                [
                    sys.executable, ng_eval, "--base-url", f"{URL}/v1", "--model", "folded_final",
                    "--eval-file", heldout_file, "--temperature", "0.7", "--seeds", SEEDS,
                    "--workers", "32", "--disable-thinking",
                    "--flush-jsonl", str(prog_bucket / "folded_final_heldout.jsonl"),
                    "--output-json", str(local_res / "ft-nemotron_folded_vllm_3seed.json"),
                ],
                local_res / "ft-nemotron_folded_vllm_3seed.json",
            ),
            (
                "base_fresh",
                [
                    sys.executable, ng_eval, "--base-url", f"{URL}/v1", "--model", BASE,
                    "--fresh-seed", "999", "--fresh-count", "30", "--temperature", "0.7", "--seeds", SEEDS,
                    "--workers", "16", "--disable-thinking",
                    "--flush-jsonl", str(prog_bucket / "base_fresh.jsonl"),
                    "--output-json", str(local_res / "ft-nemotron_fresh_base_3seed.json"),
                ],
                local_res / "ft-nemotron_fresh_base_3seed.json",
            ),
            (
                "sft_only_fresh",
                [
                    sys.executable, ng_eval, "--base-url", f"{URL}/v1", "--model", "sft_only",
                    "--fresh-seed", "999", "--fresh-count", "30", "--temperature", "0.7", "--seeds", SEEDS,
                    "--workers", "16", "--disable-thinking",
                    "--flush-jsonl", str(prog_bucket / "sft_only_fresh.jsonl"),
                    "--output-json", str(local_res / "ft-nemotron_fresh_trained_3seed.json"),
                ],
                local_res / "ft-nemotron_fresh_trained_3seed.json",
            ),
            (
                "folded_final_fresh",
                [
                    sys.executable, ng_eval, "--base-url", f"{URL}/v1", "--model", "folded_final",
                    "--fresh-seed", "999", "--fresh-count", "30", "--temperature", "0.7", "--seeds", SEEDS,
                    "--workers", "16", "--disable-thinking",
                    "--flush-jsonl", str(prog_bucket / "folded_final_fresh.jsonl"),
                    "--output-json", str(local_res / "ft-nemotron_fresh_folded_3seed.json"),
                ],
                local_res / "ft-nemotron_fresh_folded_3seed.json",
            ),
            (
                "base_gsm8k",
                [
                    sys.executable, gsm_eval, "--backend", "vllm", "--base-url", f"{URL}/v1", "--model", BASE,
                    "--n-items", "200", "--workers", "24", "--temperature", "0.0", "--seed", "42",
                    "--disable-thinking", "--label", "ft-nemotron_base",
                    "--output-json", str(local_res / "ft-nemotron_base_gsm8k_200.json"),
                ],
                local_res / "ft-nemotron_base_gsm8k_200.json",
            ),
            (
                "sft_only_gsm8k",
                [
                    sys.executable, gsm_eval, "--backend", "vllm", "--base-url", f"{URL}/v1", "--model", "sft_only",
                    "--n-items", "200", "--workers", "24", "--temperature", "0.0", "--seed", "42",
                    "--disable-thinking", "--label", "ft-nemotron_sft_only",
                    "--output-json", str(local_res / "ft-nemotron_trained_gsm8k_200.json"),
                ],
                local_res / "ft-nemotron_trained_gsm8k_200.json",
            ),
            (
                "folded_final_gsm8k",
                [
                    sys.executable, gsm_eval, "--backend", "vllm", "--base-url", f"{URL}/v1", "--model", "folded_final",
                    "--n-items", "200", "--workers", "24", "--temperature", "0.0", "--seed", "42",
                    "--disable-thinking", "--label", "ft-nemotron_folded_final",
                    "--output-json", str(local_res / "ft-nemotron_folded_gsm8k_200.json"),
                ],
                local_res / "ft-nemotron_folded_gsm8k_200.json",
            ),
        ]
        running = {name: (sh(arm_cmd), out_path) for name, arm_cmd, out_path in arm_specs}
        pending = dict(running)
        while pending:
            done_now: list[str] = []
            for name, (proc, out_path) in pending.items():
                rc = proc.poll()
                if rc is not None:
                    receipt["arm_rc"][name] = rc
                    _sync_file(out_path, res_bucket)
                    print(f"[eval_job] finished arm={name} rc={rc} synced={out_path.name}", flush=True)
                    done_now.append(name)
            for name in done_now:
                pending.pop(name)
            if pending:
                time.sleep(2)
        receipt["arms_seconds"] = round(time.time() - t_arms, 1)

        # Paired A/B comparisons for both val-winner sft_only and folded_final ablation
        cmp_specs = [
            ("ab_heldout", "ft-nemotron_base_vllm_3seed.json", "ft-nemotron_trained_vllm_3seed.json", "ft-nemotron_ab_vllm_3seed.json"),
            ("ab_fresh", "ft-nemotron_fresh_base_3seed.json", "ft-nemotron_fresh_trained_3seed.json", "ft-nemotron_fresh_ab_3seed.json"),
            ("ab_folded_heldout", "ft-nemotron_base_vllm_3seed.json", "ft-nemotron_folded_vllm_3seed.json", "ft-nemotron_folded_ab_vllm_3seed.json"),
            ("ab_folded_fresh", "ft-nemotron_fresh_base_3seed.json", "ft-nemotron_fresh_folded_3seed.json", "ft-nemotron_folded_fresh_ab_3seed.json"),
        ]
        for key, b_fn, t_fn, out_fn in cmp_specs:
            out_p = local_res / out_fn
            rc = subprocess.run(
                [sys.executable, ng_eval, "--compare-json", str(local_res / b_fn), str(local_res / t_fn), "--output-json", str(out_p)]
            ).returncode
            receipt["arm_rc"][key] = rc
            _sync_file(out_p, res_bucket)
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
        shutil.copy2(vlog, logs_bucket / "ft-nemotron_eval_vllm_server.log")
        (res_bucket / "eval_job_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if all(rc == 0 for rc in receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
