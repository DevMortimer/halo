#!/usr/bin/env python3
"""1x H200 eval stage for ft-gpt-oss-r5: one vllm 0.32.0 server, Base vs the SFT adapter at the one reasoning effort the rows were trained at.

  1. val gate: the 32 train-family val tasks (seed 42) are scored for Base and the adapter at EFFORT, the `Reasoning:` level the SFT template
     is pinned to, the harvest sampled at and the Base headroom was measured at. No adapter lead stops the run (rc 3).
  2. canary: the first 15 held-out tasks x seeds 42,43,44 = 45 episodes for both arms. Unless the adapter leads Base by CANARY_MIN_LIFT_PP
     percentage points the run stops (rc 2) before the other 405 held-out, the 90 fresh-999 and the GSM8K episodes are paid for.
  3. on a pass, the same files are resumed to all 450 held-out episodes (the 45 are never asked twice), then 90 fresh-999 episodes
     (30 tasks x 3 seeds) and 200 matched GSM8K items per arm, then the paired Base-vs-adapter comparison files.

Requests: val 2 runs x 32 + canary 2 x 45 + remaining 2 x 405 held-out + 2 x 90 fresh + 2 x 200 GSM8K = 1,544, each asked once.
Nothing outside <root>/results and <root>/logs is written.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harmonycontract"))  # beside hf_jobs in the package
from generator import EFFORT  # noqa: E402

BASE = "unsloth/gpt-oss-20b-BF16"
ADAPTER = "harmonycontract"
URL = "http://127.0.0.1:8000"
SEEDS = "42,43,44"
EFFORTS = (EFFORT,)
CANARY_TASKS = 15
CANARY_MIN_LIFT_PP = 5.0
MAX_TOKENS = 4096
MAX_MODEL_LEN = 8192
H200_USD_PER_HOUR = 4.54
REASONING_PLUGIN = "/opt/gpt_oss_reasoning_parser.py"
HARMONY_TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
HC = "warden_v2_halo/harmonycontract"
RESULTS = {
    "base_heldout": "ft-gpt-oss_hc_base_heldout_3seed.json",
    "trained_heldout": "ft-gpt-oss_hc_trained_heldout_3seed.json",
    "base_fresh": "ft-gpt-oss_hc_base_fresh_3seed.json",
    "trained_fresh": "ft-gpt-oss_hc_trained_fresh_3seed.json",
    "ab_heldout": "ft-gpt-oss_hc_ab_heldout_3seed.json",
    "ab_fresh": "ft-gpt-oss_hc_ab_fresh_3seed.json",
    "base_gsm8k": "ft-gpt-oss_hc_base_gsm8k_200.json",
    "trained_gsm8k": "ft-gpt-oss_hc_trained_gsm8k_200.json",
}
VAL_RESULT = "ft-gpt-oss_hc_val_{arm}_{effort}.json"
FINGERPRINT = "hc_adapter_fingerprint.json"


def lock_effort(scores: dict[str, dict[str, int]], n_expected: int) -> dict[str, Any]:
    """scores[effort] = {base_passed, trained_passed, n, api_errors}. rc 0 locked, 1 unusable val run, 3 no adapter lead at the best effort."""
    for s in scores.values():
        s["lift"] = s["trained_passed"] - s["base_passed"]
    if any(s["api_errors"] or s["n"] != n_expected for s in scores.values()):
        return {"scores": scores, "effort": None, "rc": 1}
    effort = max(EFFORTS, key=lambda e: scores[e]["lift"])
    return {"scores": scores, "effort": effort, "rc": 0 if scores[effort]["lift"] > 0 else 3}


def canary_verdict(base: dict[tuple[str, int], dict[str, Any]], trained: dict[tuple[str, int], dict[str, Any]],
                   min_lift_pp: float = CANARY_MIN_LIFT_PP) -> dict[str, Any]:
    """Episode rows keyed (task_id, seed). rc 0 the adapter leads by min_lift_pp points of the episodes, 2 it does not, 1 the canary is unusable."""
    keys = sorted(set(base) & set(trained))
    api_errors = sum(1 for k in keys if base[k]["api_error"] or trained[k]["api_error"])
    unusable = not keys or api_errors or len(keys) != len(base) or len(keys) != len(trained)
    base_passed, trained_passed = (sum(1 for k in keys if rows[k]["passed"]) for rows in (base, trained))
    lift = trained_passed - base_passed
    return {
        "episodes": len(keys), "base_passed": base_passed, "trained_passed": trained_passed, "lift": lift,
        "lift_pp": round(100.0 * lift / len(keys), 2) if keys else 0.0, "min_lift_pp": min_lift_pp, "api_errors": api_errors,
        "rc": 1 if unusable else 0 if lift * 100 >= min_lift_pp * len(keys) else 2,
    }


def episode_rows(doc: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    return {(e["task_id"], int(e["seed"])): e for e in doc["episodes"]}


def drop_stale(res: Path, effort: str, fingerprint: dict[str, str]) -> list[str]:
    """Episodes flushed by an earlier attempt are resumed only for the same adapter and the same effort; anything else is deleted."""
    marker = res / FINGERPRINT
    same_adapter = marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == fingerprint
    dropped = []
    for key, name in RESULTS.items():
        path = res / name
        if not path.is_file() or "gsm8k" in key:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("effort") != effort or (not same_adapter and key.startswith(("trained", "ab"))):
            path.unlink()
            dropped.append(name)
    marker.write_text(json.dumps(fingerprint) + "\n", encoding="utf-8")
    return dropped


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


def jsonl_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="ft-gpt-oss-r5: val gate, canary, then the paired Base vs SFT adapter eval on vLLM.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_gpt_oss_harmonycontract"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/hc_eval"))
    ap.add_argument("--health-timeout", type=int, default=900)
    args = ap.parse_args()

    t_all = time.time()
    pkg, res, logs = args.root / "pkg", args.root / "results", args.root / "logs"
    for d in (res, logs):
        d.mkdir(parents=True, exist_ok=True)
    adapter_src = args.root / "out/checkpoints/sft_lora"
    assert (adapter_src / "adapter_model.safetensors").is_file(), f"no adapter at {adapter_src}"
    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    work = args.work_dir
    (work / "halo_tpl").mkdir(parents=True)
    adapter = work / "adapter"
    shutil.copytree(adapter_src, adapter)
    subprocess.run(["tar", "-xzf", str(pkg / "halo-db5cca3f.tar.gz"), "-C", str(work / "halo_tpl"), HARMONY_TEMPLATE], check=True)
    sha = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    # eval_gsm8k_retention.py loads openai/gsm8k through datasets, which the vLLM image does not ship.
    if subprocess.run([sys.executable, "-c", "import datasets"], capture_output=True).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "datasets"], check=True)

    vlog = work / "vllm_server.log"
    cmd = [
        "vllm", "serve", BASE, "--host", "127.0.0.1", "--port", "8000", "--enable-lora", "--max-lora-rank", "32", "--max-loras", "1",
        "--lora-modules", f"{ADAPTER}={adapter}", "--chat-template", str(work / "halo_tpl" / HARMONY_TEMPLATE),
        "--max-model-len", str(MAX_MODEL_LEN), "--gpu-memory-utilization", "0.88",
    ]
    if Path(REASONING_PLUGIN).is_file():
        cmd += ["--reasoning-parser-plugin", REASONING_PLUGIN, "--reasoning-parser", "openai_gptoss"]
    print("[eval_job]", " ".join(cmd), flush=True)
    server = subprocess.Popen(cmd, stdout=vlog.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    receipt: dict[str, Any] = {
        "round": "r5", "track": "ft-gpt-oss-r5", "base_model": BASE, "adapter_used": "sft_lora", "adapter_sha256_prefix": sha[:16],
        "serve_command": " ".join(cmd), "seeds": SEEDS, "max_tokens": MAX_TOKENS, "arm_rc": {},
    }

    hc = pkg / HC
    scorer = str(hc / "eval_harmonycontract.py")
    heldout, fresh, val = hc / "eval_heldout.jsonl", hc / "eval_fresh_seed999.jsonl", hc / "val_train_seed777.jsonl"
    n_val = len(jsonl_rows(val))

    def score(model: str, eval_file: Path, out: Path, effort: str, workers: int, seeds: str = SEEDS, resume: bool = False) -> subprocess.Popen:
        argv = [sys.executable, scorer, "--base-url", f"{URL}/v1", "--model", model, "--eval-file", str(eval_file), "--effort", effort, "--seeds", seeds,
                "--max-tokens", str(MAX_TOKENS), "--temperature", "0.7", "--workers", str(workers), "--output-json", str(out)]
        return subprocess.Popen(argv + (["--resume"] if resume else []), cwd=str(hc))

    def gsm(model: str, tag: str) -> subprocess.Popen:
        argv = [sys.executable, str(pkg / "warden_v2_halo/eval/eval_gsm8k_retention.py"), "--backend", "vllm", "--base-url", f"{URL}/v1", "--model", model,
                "--n-items", "200", "--workers", "16", "--max-tokens", "2048", "--temperature", "0.0", "--seed", "42", "--label", f"ft-gpt-oss_hc_{tag}",
                "--output-json", str(res / RESULTS[f"{tag}_gsm8k"])]
        return subprocess.Popen(argv)

    def run_all(procs: dict[str, subprocess.Popen]) -> dict[str, int]:
        return {name: p.wait() for name, p in procs.items()}

    try:
        receipt["server_healthy_seconds"] = wait_health(server, vlog, args.health_timeout)
        served = {m["id"] for m in json.loads(urllib.request.urlopen(f"{URL}/v1/models", timeout=10).read())["data"]}
        assert {BASE, ADAPTER} <= served, f"Missing served models: expected={[BASE, ADAPTER]} served={sorted(served)}"
        receipt["served_models"] = sorted(served)

        val_out = {(e, a): res / VAL_RESULT.format(arm=a, effort=e) for e in EFFORTS for a in ("base", "trained")}
        run_all({f"{a}_{e}": score(BASE if a == "base" else ADAPTER, val, out, e, 16, seeds="42") for (e, a), out in val_out.items()})
        val_docs = {k: json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None for k, out in val_out.items()}
        if any(d is None for d in val_docs.values()):
            receipt["validation"] = {"rc": 1, "effort": None, "scores": {}}
            receipt["arm_rc"]["val_gate"] = 1
            return 1
        scores = {e: {"base_passed": val_docs[(e, "base")]["aggregate"]["passed"], "trained_passed": val_docs[(e, "trained")]["aggregate"]["passed"],
                      "n": min(val_docs[(e, a)]["aggregate"]["n_scored"] for a in ("base", "trained")),
                      "api_errors": sum(val_docs[(e, a)]["aggregate"]["total_api_errors"] for a in ("base", "trained"))} for e in EFFORTS}
        validation = lock_effort(scores, n_val)
        receipt["validation"] = {**validation, "source": val.name, "tasks": n_val, "seed": 42}
        print(f"[eval_job] val {validation}", flush=True)
        receipt["arm_rc"]["val_gate"] = validation["rc"]
        if validation["rc"]:
            print(f"[eval_job] VAL GATE stopped the run (rc={validation['rc']}): no canary, held-out, fresh or GSM8K episode is evaluated", flush=True)
            return validation["rc"]
        effort = receipt["effort"] = validation["effort"]
        receipt["dropped_stale_results"] = drop_stale(res, effort, {"adapter_sha256": sha})

        picked = jsonl_rows(heldout)[:CANARY_TASKS]
        canary_file = work / "canary_heldout.jsonl"
        canary_file.write_text("".join(json.dumps(t) + "\n" for t in picked), encoding="utf-8")
        canary = {a: res / RESULTS[f"{a}_heldout"] for a in ("base", "trained")}
        run_all({a: score(BASE if a == "base" else ADAPTER, canary_file, out, effort, 24, resume=True) for a, out in canary.items()})
        docs = {a: json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"episodes": []} for a, out in canary.items()}
        verdict = canary_verdict(episode_rows(docs["base"]), episode_rows(docs["trained"]))
        receipt["canary"] = {**verdict, "tasks": len(picked), "families": len({t["family"] for t in picked}), "seeds": SEEDS.split(","), "effort": effort}
        receipt["arm_rc"]["canary_gate"] = verdict["rc"]
        print(f"[eval_job] canary {verdict}", flush=True)
        if verdict["rc"]:
            print(f"[eval_job] CANARY GATE stopped the run (rc={verdict['rc']}): the remaining held-out, fresh and GSM8K episodes are not evaluated", flush=True)
            return verdict["rc"]

        t_arms = time.time()
        procs = {
            "base_heldout": score(BASE, heldout, res / RESULTS["base_heldout"], effort, 24, resume=True),
            "trained_heldout": score(ADAPTER, heldout, res / RESULTS["trained_heldout"], effort, 24, resume=True),
            "base_fresh": score(BASE, fresh, res / RESULTS["base_fresh"], effort, 16, resume=True),
            "trained_fresh": score(ADAPTER, fresh, res / RESULTS["trained_fresh"], effort, 16, resume=True),
            "base_gsm8k": gsm(BASE, "base"),
            "trained_gsm8k": gsm(ADAPTER, "trained"),
        }
        receipt["arm_rc"] |= run_all(procs)
        receipt["arms_seconds"] = round(time.time() - t_arms, 1)
        for split in ("heldout", "fresh"):
            rc = subprocess.run([sys.executable, scorer, "--compare-json", str(res / RESULTS[f"base_{split}"]), str(res / RESULTS[f"trained_{split}"]),
                                 "--output-json", str(res / RESULTS[f"ab_{split}"])], cwd=str(hc)).returncode
            receipt["arm_rc"][f"compare_ab_{split}"] = rc
    finally:
        if server.poll() is None:
            os.killpg(os.getpgid(server.pid), signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(server.pid), signal.SIGKILL)
        receipt["eval_wall_seconds"] = round(time.time() - t_all, 1)
        receipt["estimated_cost_usd"] = round(receipt["eval_wall_seconds"] * H200_USD_PER_HOUR / 3600.0, 4)
        if vlog.exists():
            shutil.copy2(vlog, logs / "ft-gpt-oss_hc_eval_vllm_server.log")
        (res / "eval_job_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if all(rc == 0 for rc in receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
