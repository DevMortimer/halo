#!/usr/bin/env python3
"""1x H200 eval job for ft-hf TemplateGuard: one vllm 0.32.0 server, Base and the SFT adapter on the BF16 base.

Per arm: 150 held-out tasks x 3 seeds (450 episodes), 30 fresh-seed-999 tasks x 3 seeds (90 episodes), 200-item GSM8K.
Both arms share the server, the prompts and the seeds. Reads <root>/pkg and <root>/out/checkpoints/sft_lora, writes
<root>/results and <root>/logs. An arm whose result file is already in <root>/results is kept, so a rerun after a failed
arm runs only what is missing.
"""

from __future__ import annotations

import argparse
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

BASE = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_NAME = "template_guard_adapter"
URL = "http://127.0.0.1:8000"
SEEDS = "42,137,2026"
SUITE_DIR = "warden_v2_halo/template_guard"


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate ft-hf TemplateGuard (Base and SFT adapter) on vLLM 0.32.0.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_hf_template_guard"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/hf_tg_eval"))
    args = ap.parse_args()

    t_all = time.time()
    res, logs = args.root / "results", args.root / "logs"
    for d in (res, logs):
        d.mkdir(parents=True, exist_ok=True)
    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    pkg = args.work_dir / "pkg"
    shutil.copytree(args.root / "pkg", pkg)
    adapter = args.work_dir / ADAPTER_NAME
    shutil.copytree(args.root / "out/checkpoints/sft_lora", adapter)
    assert (adapter / "adapter_model.safetensors").exists(), f"No adapter under {adapter}"

    # eval_gsm8k_retention.py loads openai/gsm8k through datasets, which the vLLM image does not ship.
    if subprocess.run([sys.executable, "-c", "import datasets"], capture_output=True).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "datasets"], check=True)
    earlier = json.loads((res / "eval_job_receipt.json").read_text(encoding="utf-8")) if (res / "eval_job_receipt.json").is_file() else {}

    vlog = args.work_dir / "vllm_server.log"
    cmd = [
        "vllm", "serve", BASE, "--host", "127.0.0.1", "--port", "8000",
        "--enable-lora", "--max-lora-rank", "128", "--lora-modules", f"{ADAPTER_NAME}={adapter}",
        "--max-model-len", "8192", "--gpu-memory-utilization", "0.85",
    ]
    print("[eval_job]", " ".join(cmd), flush=True)
    server = subprocess.Popen(cmd, stdout=vlog.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    receipt: dict[str, Any] = {"serve_command": " ".join(cmd).replace(str(adapter), "<adapter_dir>"), "arm_rc": {}, "arms_kept_from_earlier_attempt": []}

    suite = str(pkg / SUITE_DIR / "eval_template_guard_suite.py")
    gsm_eval = str(pkg / "warden_v2_halo/eval/eval_gsm8k_retention.py")
    splits = {"heldout": (str(pkg / SUITE_DIR / "eval_heldout.jsonl"), 24), "fresh": (str(pkg / SUITE_DIR / "eval_fresh_seed999.jsonl"), 16)}

    def out_path(tag: str, kind: str) -> Path:
        return res / f"ft-hf_{tag}_{kind}.json"

    try:
        receipt["server_healthy_seconds"] = wait_health(server, vlog)
        served = {m["id"] for m in json.loads(urllib.request.urlopen(f"{URL}/v1/models", timeout=10).read())["data"]}
        assert {BASE, ADAPTER_NAME} <= served, f"Missing served models: {served}"
        receipt["served_models"] = sorted(served)

        t_arms = time.time()
        pending: dict[str, subprocess.Popen] = {}
        arms: dict[str, tuple[Path, list[str]]] = {}
        for tag, model in (("base", BASE), ("trained", ADAPTER_NAME)):
            for split, (eval_file, workers) in splits.items():
                arms[f"{tag}_{split}"] = (out_path(tag, f"{split}_3seed"), [
                    sys.executable, suite, "--base-url", f"{URL}/v1", "--model", model, "--eval-file", eval_file,
                    "--temperature", "0.7", "--seeds", SEEDS, "--workers", str(workers),
                    "--output-json", str(out_path(tag, f"{split}_3seed")),
                ])
            arms[f"{tag}_gsm8k"] = (out_path(tag, "gsm8k_200"), [
                sys.executable, gsm_eval, "--backend", "vllm", "--base-url", f"{URL}/v1", "--model", model,
                "--n-items", "200", "--workers", "16", "--max-tokens", "1024", "--temperature", "0.0", "--seed", "42",
                "--label", f"ft-hf_{tag}", "--output-json", str(out_path(tag, "gsm8k_200")),
            ])
        for name, (result, arm_cmd) in arms.items():
            if result.is_file():
                receipt["arm_rc"][name] = 0
                receipt["arms_kept_from_earlier_attempt"].append(name)
            else:
                pending[name] = subprocess.Popen(arm_cmd, cwd=str(pkg))
        while pending:
            for name in [n for n, p in pending.items() if p.poll() is not None]:
                receipt["arm_rc"][name] = pending.pop(name).returncode
                print(f"[eval_job] finished arm={name} rc={receipt['arm_rc'][name]}", flush=True)
            if pending:
                time.sleep(2)
        receipt["arms_seconds"] = round(time.time() - t_arms, 1)

        for split in splits:
            base_json, trained_json = out_path("base", f"{split}_3seed"), out_path("trained", f"{split}_3seed")
            if base_json.is_file() and trained_json.is_file():
                receipt["arm_rc"][f"compare_{split}"] = subprocess.run([
                    sys.executable, suite, "--compare-json", str(base_json), str(trained_json),
                    "--output-json", str(out_path("ab", f"{split}_3seed")),
                ]).returncode
    finally:
        if server.poll() is None:
            os.killpg(os.getpgid(server.pid), signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(server.pid), signal.SIGKILL)
        receipt["eval_wall_seconds"] = round(time.time() - t_all + float(earlier.get("eval_wall_seconds", 0.0)), 1)
        if vlog.exists():
            shutil.copy2(vlog, logs / "ft-hf_eval_vllm_server.log")
        (res / "eval_job_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    expected = {f"{t}_{k}" for t in ("base", "trained") for k in ("heldout", "fresh", "gsm8k")} | {"compare_heldout", "compare_fresh"}
    return 0 if set(receipt["arm_rc"]) == expected and all(rc == 0 for rc in receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
