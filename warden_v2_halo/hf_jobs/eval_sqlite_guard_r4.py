#!/usr/bin/env python3
"""Brev/Docker Stage 2 for ft-mistral-r4: pick sft_only or folded_r64 on unseen TRAIN-family tasks, then report once.

r2 picked its arm on a stratified sample drawn from eval_heldout.jsonl, so the held-out suite chose the model it later
scored (i572). Here the arm is chosen by `select_arm`, whose only input is the arms' scores on val_hard_train_r3.jsonl
(90 unseen multi-fault tasks of the train families). eval_heldout.jsonl and eval_fresh_seed999.jsonl are opened only by
`report_once`, after the winner is fixed, and each is scored once per model (Base and the winner).

  1. Serve base + stage1_sft_lora (sft_only, r=32) + folded_r64_lora (folded_r64, r=64) on one vllm-0.32.0 server.
  2. Score both arms on val_hard_train_r3.jsonl (3 seeds, temp 0.7) and pick the winner with select_arm.
  3. report_once: Base and the winner on the 150 held-out tasks (450 episodes), the 30 fresh-seed 999 tasks (90 episodes)
     and 200 GSM8K items, then paired McNemar comparisons against Base and the canonical Round-1 result.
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

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VLLM_URL = "http://127.0.0.1:8000"
SEEDS = "42,137,2026"
VLLM_ARGS = ["--max-model-len", "8192", "--gpu-memory-utilization", "0.85"]
SFT_ARM = "sft_only"
FOLDED_ARM = "folded_r64"
CANDIDATES = {SFT_ARM: "stage1_sft_lora", FOLDED_ARM: "folded_r64_lora"}
VAL_FILE = "val_hard_train_r3.jsonl"
VAL_TASKS = 90
VAL_EPISODES = VAL_TASKS * len(SEEDS.split(","))
DEFAULT_VAL_FLOOR = 0.45
EXIT_VAL_FLOOR = 2
R1_MEAN_REWARD = 0.6992


def wait_health(proc: subprocess.Popen, log: Path, timeout: int = 900) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-80:])
            raise RuntimeError(f"vllm exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"{VLLM_URL}/health", timeout=5) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(2)
    raise TimeoutError(f"vllm unhealthy after {timeout}s")


def val_verdict(doc: dict[str, Any], floor: float) -> dict[str, Any]:
    """Score of one arm on val_hard_train_r3: rc 0 usable and at the floor, 2 below it, 1 short or with API errors."""
    agg = doc.get("aggregate") or {}
    n_ep = int(agg.get("n_episodes", 0))
    unusable = n_ep != VAL_EPISODES or len(doc.get("episodes") or []) != VAL_EPISODES or int(agg.get("total_api_errors", 1)) > 0
    rew = round(float(agg.get("mean_reward", 0.0)), 4)
    passed = int(agg.get("passed", 0))
    return {
        "episodes": n_ep,
        "passed": passed,
        "pass_rate": round(passed / max(1, VAL_EPISODES), 4),
        "mean_reward": rew,
        "val_floor": floor,
        "rc": 1 if unusable else (0 if rew >= floor else EXIT_VAL_FLOOR),
    }


def select_arm(val_scores: dict[str, dict[str, Any]]) -> str:
    """The arm with the highest mean_reward on val_hard_train_r3, then the highest strict pass_rate; an exact tie keeps sft_only.

    Its only input is the validation scores of the train-family tasks."""
    if not val_scores:
        raise ValueError("val_scores must not be empty")

    def key(arm: str) -> tuple[float, float, int]:
        v = val_scores[arm]
        return (float(v.get("mean_reward", -1.0)), float(v.get("pass_rate", v.get("sqlite_guard_pass_rate", -1.0))), 1 if arm == SFT_ARM else 0)

    return max(val_scores, key=key)


def _sh(cmd: list[str], cwd: Path) -> subprocess.Popen:
    print("[ft-mistral-r4 eval] launch:", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, cwd=str(cwd))


def _suite(sg_eval: str, model: str, eval_args: list[str], out: Path, workers: int, cwd: Path) -> subprocess.Popen:
    return _sh([sys.executable, sg_eval, "--base-url", f"{VLLM_URL}/v1", "--model", model, *eval_args, "--temperature", "0.7", "--seeds", SEEDS, "--workers", str(workers), "--output-json", str(out)], cwd)


def report_once(winner: str, local_pkg: Path, local_res: Path, sg_eval: str, gsm_eval: str, heldout_file: str, r1_res_dir: Path) -> dict[str, int]:
    """Single pass over the held-out, fresh-999 and GSM8K suites for Base and the already chosen winner."""
    jobs = {
        "base_heldout": _suite(sg_eval, BASE_MODEL, ["--eval-file", heldout_file], local_res / "ft-mistral_r4_base_vllm_3seed.json", 32, local_pkg),
        "r4_heldout": _suite(sg_eval, winner, ["--eval-file", heldout_file], local_res / "ft-mistral_r4_vllm_3seed.json", 32, local_pkg),
        "base_fresh": _suite(sg_eval, BASE_MODEL, ["--fresh-seed", "999", "--fresh-count", "30"], local_res / "ft-mistral_r4_fresh_base_3seed.json", 16, local_pkg),
        "r4_fresh": _suite(sg_eval, winner, ["--fresh-seed", "999", "--fresh-count", "30"], local_res / "ft-mistral_r4_fresh_3seed.json", 16, local_pkg),
    }
    for tag, model, out in (("base", BASE_MODEL, "ft-mistral_r4_base_gsm8k_200.json"), ("r4", winner, "ft-mistral_r4_gsm8k_200.json")):
        jobs[f"{tag}_gsm8k"] = _sh(
            [sys.executable, gsm_eval, "--backend", "vllm", "--base-url", f"{VLLM_URL}/v1", "--model", model, "--n-items", "200", "--workers", "24", "--temperature", "0.0", "--seed", "42", "--label", f"ft-mistral_r4_{tag}", "--output-json", str(local_res / out)],
            local_pkg,
        )
    rcs = {name: proc.wait() for name, proc in jobs.items()}
    comparisons = [
        ("ab_r4_vs_base_heldout", local_res / "ft-mistral_r4_base_vllm_3seed.json", local_res / "ft-mistral_r4_vllm_3seed.json", local_res / "ft-mistral_r4_ab_vllm_3seed.json"),
        ("ab_r4_vs_base_fresh", local_res / "ft-mistral_r4_fresh_base_3seed.json", local_res / "ft-mistral_r4_fresh_3seed.json", local_res / "ft-mistral_r4_fresh_ab_3seed.json"),
        ("ab_r4_vs_r1_heldout", r1_res_dir / "ft-mistral_trained_vllm_3seed.json", local_res / "ft-mistral_r4_vllm_3seed.json", local_res / "ft-mistral_r4_vs_r1_heldout.json"),
        ("ab_r4_vs_r1_fresh", r1_res_dir / "ft-mistral_fresh_trained_3seed.json", local_res / "ft-mistral_r4_fresh_3seed.json", local_res / "ft-mistral_r4_vs_r1_fresh.json"),
    ]
    for key, left, right, out_p in comparisons:
        rcs[key] = subprocess.run([sys.executable, sg_eval, "--compare-json", str(left), str(right), "--output-json", str(out_p)], cwd=str(local_pkg)).returncode
    return rcs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Select the ft-mistral-r4 arm on val_hard_train_r3, then score the evaluation suites once.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_mistral_r4"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/sg_r4_eval"))
    ap.add_argument("--val-floor", type=float, default=DEFAULT_VAL_FLOOR)
    ap.add_argument("--sft-only", action="store_true", help="Evaluate stage1_sft_lora alone.")
    args = ap.parse_args(argv)

    t_all = time.time()
    root = args.root.resolve()
    ckpts, res_dir, logs_dir = root / "out/checkpoints", root / "results", root / "logs"
    res_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    work = args.work_dir
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    local_pkg, local_res = work / "pkg", work / "results"
    local_res.mkdir(exist_ok=True)
    shutil.copytree(root / "pkg", local_pkg)

    cands = {arm: folder for arm, folder in CANDIDATES.items() if not (args.sft_only and arm != SFT_ARM) and (ckpts / folder / "adapter_model.safetensors").is_file()}
    assert cands, f"No adapters found under {ckpts}"
    adapters: dict[str, Path] = {}
    shas: dict[str, str] = {}
    for arm, folder in cands.items():
        dst = work / arm
        shutil.copytree(ckpts / folder, dst)
        adapters[arm] = dst
        shas[arm] = hashlib.sha256((dst / "adapter_model.safetensors").read_bytes()).hexdigest()[:16]

    if subprocess.run([sys.executable, "-c", "import datasets"], capture_output=True).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "datasets"], check=True)

    vlog = work / "vllm_r4_eval.log"
    serve_cmd = ["vllm", "serve", BASE_MODEL, "--host", "127.0.0.1", "--port", "8000", "--enable-lora", "--max-lora-rank", "128", "--max-loras", str(len(adapters)), "--lora-modules", *[f"{arm}={path}" for arm, path in adapters.items()], *VLLM_ARGS]
    print("[ft-mistral-r4 eval]", " ".join(serve_cmd), flush=True)
    server = subprocess.Popen(serve_cmd, stdout=vlog.open("w"), stderr=subprocess.STDOUT, start_new_session=True)

    sg_dir = local_pkg / "warden_v2_halo/sqlite_guard"
    sg_eval = str(sg_dir / "eval_sqlite_guard_suite.py")
    gsm_eval = str(local_pkg / "warden_v2_halo/eval/eval_gsm8k_retention.py")
    clean_serve_cmd = " ".join(serve_cmd)
    for arm, path in adapters.items():
        clean_serve_cmd = clean_serve_cmd.replace(str(path), cands[arm])
    receipt: dict[str, Any] = {
        "track": "ft-mistral-r4",
        "round": "r4",
        "serve_command": clean_serve_cmd,
        "candidates": sorted(cands),
        "selection_data": VAL_FILE,
        "selection_inputs": [VAL_FILE],
        "adapter_used": None,
        "winner": None,
        "adapter_rank": None,
        "adapter_sha256_prefix": None,
        "arm_rc": {},
    }
    try:
        receipt["server_healthy_seconds"] = wait_health(server, vlog, 900)
        served = {m["id"] for m in json.loads(urllib.request.urlopen(f"{VLLM_URL}/v1/models", timeout=10).read())["data"]}
        assert {BASE_MODEL, *cands} <= served, f"Missing served models: {served}"
        receipt["served_models"] = sorted(served)

        t_val = time.time()
        procs = {arm: _suite(sg_eval, arm, ["--eval-file", str(sg_dir / VAL_FILE)], local_res / f"ft-mistral_r4_val_{arm}.json", 30, local_pkg) for arm in cands}
        verdicts: dict[str, dict[str, Any]] = {}
        for arm, proc in procs.items():
            proc.wait()
            out = local_res / f"ft-mistral_r4_val_{arm}.json"
            verdicts[arm] = val_verdict(json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}, args.val_floor)
        winner = select_arm(verdicts)
        gate = 1 if any(v["rc"] == 1 for v in verdicts.values()) else verdicts[winner]["rc"]
        val_doc = {"source": VAL_FILE, "n_tasks": VAL_TASKS, "seeds": SEEDS, "temperature": 0.7, "winner": winner, "scores": verdicts, "seconds": round(time.time() - t_val, 1)}
        (local_res / "ft-mistral_r4_val_selection.json").write_text(json.dumps(val_doc, indent=2) + "\n", encoding="utf-8")
        receipt["val_selection"] = val_doc
        receipt["winner"] = winner
        receipt["adapter_used"] = cands[winner]
        receipt["adapter_rank"] = 64 if winner == FOLDED_ARM else 32
        receipt["adapter_sha256_prefix"] = shas[winner]
        receipt["arm_rc"]["val_gate"] = gate
        print(f"[ft-mistral-r4 eval] val_hard winner={winner}: {json.dumps(verdicts)}", flush=True)
        if gate != 0:
            return int(gate)

        t_arms = time.time()
        receipt["arm_rc"].update(report_once(winner, local_pkg, local_res, sg_eval, gsm_eval, str(sg_dir / "eval_heldout.jsonl"), local_pkg / "warden_v2_halo/results/ft-mistral"))
        receipt["arms_seconds"] = round(time.time() - t_arms, 1)
    finally:
        if server.poll() is None:
            os.killpg(os.getpgid(server.pid), signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(server.pid), signal.SIGKILL)
        receipt["eval_wall_seconds"] = round(time.time() - t_all, 1)
        shutil.copytree(local_res, res_dir, dirs_exist_ok=True)
        if vlog.is_file():
            shutil.copy2(vlog, logs_dir / "ft-mistral-r4_eval_vllm_server.log")
        (res_dir / "eval_job_receipt_r4.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if receipt["arm_rc"] and all(rc == 0 for rc in receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
