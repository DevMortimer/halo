#!/usr/bin/env python3
"""1x H200 Stage 2 for ft-gemma-r2: single vLLM 0.32.0 eval for folded_r128_r2_lora with --resume Base/R1 reuse.

Reuses verified Round-1 Base and Round-1 trained (78.67%) 3-seed + GSM8K JSONs in <root>/results/, evaluates only
folded_r128_r2_lora across 150 held-out x 3 seeds (450 ep), 30 fresh-999 x 3 seeds (90 ep), and 200-item GSM8K
(identical enable_thinking=False), and emits paired McNemar A/B JSONs vs both Base and Round-1.
"""

from __future__ import annotations

import argparse
import hashlib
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

BASE = "google/gemma-4-26B-A4B-it"
URL = "http://127.0.0.1:8000"
SEEDS = "42,137,2026"
H200_USD_PER_HOUR = 4.54
CHAT_TEMPLATE_REL = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
VLLM_ARGS = (
    "--moe-backend", "triton",
    "--reasoning-parser", "gemma4",
    "--max-model-len", "8192",
    "--gpu-memory-utilization", "0.88",
)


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


def sync_file(src: Path, dst_dir: Path) -> None:
    if src.is_file():
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / src.name)


def is_valid_suite_receipt(path: Path, expected_episodes: int, expected_model: str | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        agg = doc.get("aggregate") or {}
        if expected_model and doc.get("model") != expected_model:
            return False
        return (
            int(agg.get("total_api_errors", 1)) == 0
            and int(agg.get("n_episodes", 0)) == expected_episodes
            and len(doc.get("episodes") or []) == expected_episodes
        )
    except Exception:
        return False


def is_valid_gsm8k_receipt(path: Path, expected_model: str | None = None) -> bool:
    if not path.is_file():
        return False
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if expected_model and doc.get("model") and doc.get("model") != expected_model:
            return False
        return int(doc.get("n_items", 0)) >= 200 and float(doc.get("accuracy", -1)) >= 0.0
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate ft-gemma-r2 folded_r128_r2_lora on vLLM 0.32.0.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_gemma_chronoplan_guard"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/gemma_cp_r2_eval"))
    ap.add_argument("--flush-every", type=int, default=15)
    ap.add_argument("--resume", action="store_true", default=True, help="Reuse verified Base and R1 receipts in <root>/results")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    args = ap.parse_args()

    t_all = time.time()
    ckpts = args.root / "out/checkpoints"
    res_bucket = args.root / "results"
    prog_bucket = res_bucket / "progress_r2"
    logs_bucket = args.root / "logs"
    for d in (res_bucket, prog_bucket, logs_bucket):
        d.mkdir(parents=True, exist_ok=True)

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    pkg = args.work_dir / "pkg"
    local_res = args.work_dir / "results"
    local_res.mkdir(parents=True)
    shutil.copytree(args.root / "pkg", pkg)

    halo_tpl = args.work_dir / "halo_tpl"
    halo_tpl.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", str(pkg / "halo-db5cca3f.tar.gz"), "-C", str(halo_tpl), CHAT_TEMPLATE_REL], check=True)
    chat_tpl = str(halo_tpl / CHAT_TEMPLATE_REL)

    src_r2 = ckpts / "folded_r128_r2_lora"
    assert (src_r2 / "adapter_model.safetensors").is_file(), f"Missing folded_r128_r2_lora under {ckpts}"
    r2_dir = args.work_dir / "folded_r2"
    shutil.copytree(src_r2, r2_dir)
    r2_sha = hashlib.sha256((r2_dir / "adapter_model.safetensors").read_bytes()).hexdigest()[:16]

    vlog = args.work_dir / "vllm_r2_eval.log"
    cmd = [
        "vllm", "serve", BASE,
        "--host", "127.0.0.1", "--port", "8000",
        "--enable-lora", "--max-lora-rank", "128", "--max-loras", "1",
        "--lora-modules", f"folded_r2={r2_dir}",
        "--chat-template", chat_tpl,
        *VLLM_ARGS,
    ]
    print("[eval_r2]", " ".join(cmd), flush=True)
    server = subprocess.Popen(cmd, stdout=vlog.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    receipt: dict[str, Any] = {
        "track": "ft-gemma-r2",
        "serve_command": " ".join(cmd),
        "adapter_used": "folded_r128_r2_lora",
        "adapter_sha256_prefix": r2_sha,
        "resume_base": bool(args.resume),
        "reused_receipts": [],
        "arm_rc": {},
    }

    cp_eval = str(pkg / "warden_v2_halo/chronoplan_guard/eval_chronoplan_guard_suite.py")
    gsm_eval = str(pkg / "warden_v2_halo/chronoplan_guard/eval_gsm8k_gemma4.py")
    heldout_file = str(pkg / "warden_v2_halo/chronoplan_guard/eval_heldout.jsonl")
    n_heldout_ep = sum(1 for ln in Path(heldout_file).read_text(encoding="utf-8").splitlines() if ln.strip()) * 3
    n_fresh_ep = 90

    def suite_cmd(model: str, tag: str, split: str, out_name: str, workers: int) -> tuple[list[str], Path]:
        out = local_res / out_name
        c = [
            sys.executable, cp_eval, "--base-url", f"{URL}/v1", "--model", model,
            "--temperature", "0.7", "--seeds", SEEDS, "--workers", str(workers), "--disable-thinking",
            "--flush-jsonl", str(prog_bucket / f"{tag}_{split}.jsonl"), "--flush-every", str(args.flush_every),
            "--output-json", str(out),
        ]
        if split == "heldout":
            c += ["--eval-file", heldout_file]
        else:
            c += ["--fresh-seed", "999", "--fresh-count", "30"]
        return c, out

    def gsm_cmd(model: str, out_name: str) -> tuple[list[str], Path]:
        out = local_res / out_name
        return [
            sys.executable, gsm_eval, "--base-url", f"{URL}/v1", "--model", model,
            "--n-items", "200", "--concurrency", "16", "--max-tokens", "1024",
            "--reasoning-effort", "default", "--disable-thinking", "--out", str(out),
        ], out

    try:
        receipt["server_healthy_seconds"] = wait_health(server, vlog, 900)
        served = {m["id"] for m in json.loads(urllib.request.urlopen(f"{URL}/v1/models", timeout=10).read())["data"]}
        assert {BASE, "folded_r2"} <= served, f"Missing served models: {served}"
        receipt["served_models"] = sorted(served)

        t_arms = time.time()
        arm_specs: list[tuple[str, list[str], Path]] = []

        base_reusable = {
            "base_heldout": (
                res_bucket / "ft-gemma_base_vllm_3seed.json",
                lambda p: is_valid_suite_receipt(p, n_heldout_ep, BASE),
                suite_cmd(BASE, "base", "heldout", "ft-gemma_base_vllm_3seed.json", 24),
            ),
            "base_fresh": (
                res_bucket / "ft-gemma_fresh_base_3seed.json",
                lambda p: is_valid_suite_receipt(p, n_fresh_ep, BASE),
                suite_cmd(BASE, "base", "fresh", "ft-gemma_fresh_base_3seed.json", 16),
            ),
            "base_gsm8k": (
                res_bucket / "ft-gemma_base_gsm8k_200.json",
                lambda p: is_valid_gsm8k_receipt(p, BASE),
                gsm_cmd(BASE, "ft-gemma_base_gsm8k_200.json"),
            ),
        }
        for name, (existing, validator, (c, out)) in base_reusable.items():
            if args.resume and validator(existing):
                shutil.copy2(existing, out)
                receipt["reused_receipts"].append(existing.name)
                receipt["arm_rc"][name] = 0
                print(f"[eval_r2] reusing verified receipt {existing.name}", flush=True)
            else:
                arm_specs.append((name, c, out))

        for r1_name, expected_n in (
            ("ft-gemma_trained_vllm_3seed.json", n_heldout_ep),
            ("ft-gemma_fresh_trained_3seed.json", n_fresh_ep),
        ):
            src_r1 = res_bucket / r1_name
            if is_valid_suite_receipt(src_r1, expected_n):
                shutil.copy2(src_r1, local_res / r1_name)
                receipt["reused_receipts"].append(r1_name)

        for name, (c, out) in (
            ("r2_heldout", suite_cmd("folded_r2", "r2", "heldout", "ft-gemma_r2_trained_vllm_3seed.json", 24)),
            ("r2_fresh", suite_cmd("folded_r2", "r2", "fresh", "ft-gemma_r2_fresh_trained_3seed.json", 16)),
            ("r2_gsm8k", gsm_cmd("folded_r2", "ft-gemma_r2_trained_gsm8k_200.json")),
        ):
            arm_specs.append((name, c, out))

        pending = {name: (subprocess.Popen(c, cwd=str(pkg)), out) for name, c, out in arm_specs}
        while pending:
            for name in [n for n, (p, _) in pending.items() if p.poll() is not None]:
                proc, out = pending.pop(name)
                receipt["arm_rc"][name] = proc.returncode
                sync_file(out, res_bucket)
                print(f"[eval_r2] finished arm={name} rc={proc.returncode}", flush=True)
            if pending:
                time.sleep(2)
        receipt["arms_seconds"] = round(time.time() - t_arms, 1)

        cmp_specs = [
            ("ab_r2_vs_base_heldout", "ft-gemma_base_vllm_3seed.json", "ft-gemma_r2_trained_vllm_3seed.json", "ft-gemma_r2_ab_vllm_3seed.json"),
            ("ab_r2_vs_base_fresh", "ft-gemma_fresh_base_3seed.json", "ft-gemma_r2_fresh_trained_3seed.json", "ft-gemma_r2_fresh_ab_3seed.json"),
            ("ab_r2_vs_r1_heldout", "ft-gemma_trained_vllm_3seed.json", "ft-gemma_r2_trained_vllm_3seed.json", "ft-gemma_r2_vs_r1_heldout.json"),
            ("ab_r2_vs_r1_fresh", "ft-gemma_fresh_trained_3seed.json", "ft-gemma_r2_fresh_trained_3seed.json", "ft-gemma_r2_vs_r1_fresh.json"),
        ]
        for key, b_fn, t_fn, out_fn in cmp_specs:
            src_b, src_t = local_res / b_fn, local_res / t_fn
            if not (src_b.is_file() and src_t.is_file()):
                continue
            out_p = local_res / out_fn
            rc = subprocess.run([sys.executable, cp_eval, "--compare-json", str(src_b), str(src_t), "--output-json", str(out_p)]).returncode
            receipt["arm_rc"][key] = rc
            sync_file(out_p, res_bucket)
    finally:
        if server.poll() is None:
            os.killpg(os.getpgid(server.pid), signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(server.pid), signal.SIGKILL)
        receipt["eval_wall_seconds"] = round(time.time() - t_all, 1)
        receipt["estimated_cost_usd"] = round(receipt["eval_wall_seconds"] * H200_USD_PER_HOUR / 3600.0, 4)
        shutil.copytree(local_res, res_bucket, dirs_exist_ok=True)
        if vlog.is_file():
            shutil.copy2(vlog, logs_bucket / "ft-gemma-r2_eval_vllm.log")
        (res_bucket / "eval_job_receipt_r2.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if receipt["arm_rc"] and all(rc == 0 for rc in receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
