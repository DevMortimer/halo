#!/usr/bin/env python3
"""Hugging Face Jobs entry (hopper-1.3.0, one H200) for the ft-inkling evaluation.

One transformers server hosts Inkling-2-Mini and the adapter in a single process, base and adapter rows
sharing every decode batch. Base and trained SWE arms (3 seeds x 24 held-out tasks) and the 200-item GSM8K
check run against it at the same time, so both arms see the same engine, GPU and seeds.

Bucket layout under /bench/ft_inkling_hf: pkg/warden_v2_halo (this package), adapter/ (the LoRA), results/ (output).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ADAPTER_NAME = "warden_adapter"
ROOT = Path(os.environ.get("FT_INKLING_ROOT", "/bench/ft_inkling_hf"))
RES = ROOT / "results"
WORK = Path(os.environ.get("FT_INKLING_WORK", "/tmp"))
WARDEN = WORK / "warden_v2_halo"
LOGS = WORK / "ft_inkling_logs"
TRACK = "ft-inkling"
# A batching server answers in rounds of tens of seconds: lift the eval clients' 120 s per-request wait.
ENV = {
    **os.environ,
    "VLLM_SERVER_URL": "http://127.0.0.1:8000",
    "PYTHON_BIN": sys.executable,
    "PYTHONUNBUFFERED": "1",
    "EVAL_REQUEST_TIMEOUT_S": "3600",
    "HF_HOME": os.environ.get("HF_HOME", str(WORK / "hf_cache")),
    "TOKENIZERS_PARALLELISM": "false",
}


def sh(cmd: list[str], log: Path | None = None, **kw) -> int:
    out = log.open("w") if log else None
    try:
        return subprocess.run(cmd, text=True, env=ENV, stdout=out, stderr=subprocess.STDOUT if out else None, **kw).returncode
    finally:
        if out:
            out.close()


def wait_health(server: subprocess.Popen, log: Path, timeout: int) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if server.poll() is not None:
            raise RuntimeError("server exited:\n" + "\n".join(log.read_text(errors="replace").splitlines()[-60:]))
        try:
            if urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2).status == 200:
                return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("server not healthy")


def swe(args: argparse.Namespace, label: str, adapter: bool) -> dict:
    out = RES / f"{TRACK}_{label}_vllm_3seed.json"
    cmd = [
        "bash", str(WARDEN / "eval/run_vllm_and_eval.sh"), "--model", args.base, "--seeds", args.seeds,
        "--workers", str(args.workers), "--max-tasks", str(args.max_tasks), "--max-turns", str(args.max_turns),
        "--max-tokens", str(args.max_tokens), "--include-episodes", "--output-json", str(out),
        "--checkpoint-json", str(RES / f"{TRACK}_{label}_episodes_checkpoint.json"),
    ]
    if args.allow_few_seeds:
        cmd.append("--allow-few-seeds")
    if adapter:
        cmd += ["--adapter", ADAPTER_NAME]
    t0 = time.time()
    rc = sh(cmd, LOGS / f"swe_{label}.log", cwd=WARDEN)
    return {"label": label, "rc": rc, "seconds": round(time.time() - t0, 1), "json": out.name}


def gsm8k_trained(args: argparse.Namespace) -> dict:
    """The base report from an earlier run is reused: its file in RES is the comparison baseline."""
    base_json = RES / f"{TRACK}_base_gsm8k_200.json"
    out = RES / f"{TRACK}_trained_gsm8k_200.json"
    if out.exists():  # a resumed job keeps the report an earlier run saved
        return {"label": "gsm8k_trained", "rc": 0, "seconds": 0.0, "json": out.name, "reused": True}
    cmd = [
        sys.executable, str(WARDEN / "eval/eval_gsm8k_retention.py"), "--backend", "vllm",
        "--base-url", "http://127.0.0.1:8000/v1", "--model", ADAPTER_NAME, "--n-items", str(args.gsm8k_items),
        "--max-tokens", str(args.gsm8k_max_tokens), "--workers", str(args.gsm8k_items), "--label", f"{TRACK}_trained",
        "--output-json", str(out), "--compare-baseline-json", str(base_json),
    ]
    t0 = time.time()
    rc = sh(cmd, LOGS / "gsm8k_trained.log")
    return {"label": "gsm8k_trained", "rc": rc, "seconds": round(time.time() - t0, 1), "json": out.name}


def monitor(server_log: Path, stop: threading.Event) -> None:
    while not stop.wait(60):
        lines = server_log.read_text(errors="replace").splitlines()
        print("[monitor]", lines[-1] if lines else "", flush=True)
        for p in LOGS.glob("*.log"):  # a timeout kills the job before the final copy
            shutil.copy2(p, RES / p.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--max-tasks", type=int, default=24)
    ap.add_argument("--workers", type=int, default=72)
    ap.add_argument("--allow-few-seeds", action="store_true")
    ap.add_argument("--gsm8k-items", type=int, default=200)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=512)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=768)
    args = ap.parse_args()
    t_job = time.time()
    RES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if WARDEN.exists():
        shutil.rmtree(WARDEN)
    shutil.copytree(ROOT / "pkg" / "warden_v2_halo", WARDEN)
    if sh([sys.executable, "-c", "import datasets, pytest"]) != 0:
        sh([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "datasets", "pytest"])

    server_log = LOGS / "server.log"
    server = subprocess.Popen(
        [
            sys.executable, str(WARDEN / "eval/hf_inkling_server.py"), args.base, "--port", "8000", "--enable-lora",
            "--max-lora-rank", "128", "--lora-modules", f"{ADAPTER_NAME}={ROOT / 'adapter'}",
        ],
        stdout=server_log.open("w"), stderr=subprocess.STDOUT, env=ENV, start_new_session=True,
    )
    stop = threading.Event()
    steps: list[dict] = []
    healthy = eval_seconds = None
    try:
        healthy = wait_health(server, server_log, 1500)
        print(f"[job] server healthy after {healthy}s", flush=True)
        threading.Thread(target=monitor, args=(server_log, stop), daemon=True).start()
        t_eval = time.time()
        with ThreadPoolExecutor(3) as pool:
            futs = [pool.submit(swe, args, "base", False), pool.submit(swe, args, "trained", True), pool.submit(gsm8k_trained, args)]
            for f in concurrent.futures.as_completed(futs):
                steps.append(f.result())
                write_receipt(steps, healthy, None, t_job)  # each finished arm is on the bucket before the next one ends
        ab = RES / f"{TRACK}_ab_vllm_3seed.json"
        steps.append({
            "label": "ab",
            "rc": sh([
                sys.executable, str(WARDEN / "eval/eval_warden_v2.py"), "--compare-json",
                str(RES / f"{TRACK}_base_vllm_3seed.json"), str(RES / f"{TRACK}_trained_vllm_3seed.json"), "--output-json", str(ab),
            ]),
            "json": ab.name,
        })
        eval_seconds = round(time.time() - t_eval, 1)
    finally:
        stop.set()
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
        for p in LOGS.glob("*.log"):
            shutil.copy2(p, RES / p.name)
    write_receipt(steps, healthy, eval_seconds, t_job)


def write_receipt(steps: list[dict], healthy: float | None, eval_seconds: float | None, t_job: float) -> None:
    receipt = {
        "receipt": "hf_jobs_run",
        "job_id": os.environ.get("JOB_ID"),
        "gpu": "H200",
        "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "server_healthy_seconds": healthy,
        "eval_seconds": eval_seconds,
        "job_seconds": round(time.time() - t_job, 1),
        "steps": steps,
    }
    (RES / f"hf_receipt_{TRACK}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
