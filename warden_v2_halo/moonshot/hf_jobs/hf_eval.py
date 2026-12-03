#!/usr/bin/env python3
"""HF Jobs entry (vllm-0.32.0): one vllm server hosts base + both adapters; val pick, then matched Base vs Trained."""
import json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "Qwen/Qwen3-4B-Instruct-2507"
ROOT = Path("/bench/moonshot_4b")
RES = ROOT / "results"
WARDEN = Path("/tmp/warden_v2_halo")
SEEDS = "42,137,2026"
STEPS = os.environ.get("STEPS", "30,60").split(",")
WORKERS = "24"
ENV = {**os.environ, "VLLM_SERVER_URL": "http://127.0.0.1:8000", "PYTHON_BIN": sys.executable, "PYTHONUNBUFFERED": "1"}


def sh(cmd, **kw):
    return subprocess.run(cmd, text=True, env=ENV, **kw).returncode


def wait_health(proc, log, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("vllm exited:\n" + "\n".join(log.read_text(errors="replace").splitlines()[-60:]))
        try:
            if urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2).status == 200:
                return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("vllm not healthy")


def swe(label, adapter, extra):
    out = RES / f"{label}.json"
    cmd = ["bash", str(WARDEN / "eval/run_vllm_and_eval.sh"), "--model", BASE, "--workers", WORKERS,
           "--output-json", str(out), *extra]
    if adapter:
        cmd += ["--adapter", adapter]
    t0 = time.time()
    rc = sh(cmd, cwd=WARDEN)
    return {"label": label, "rc": rc, "seconds": round(time.time() - t0, 1)}


def gsm8k(label, model):
    out = RES / f"{label}_gsm8k_200.json"
    cmd = [sys.executable, str(WARDEN / "eval/eval_gsm8k_retention.py"), "--backend", "vllm", "--base-url",
           "http://127.0.0.1:8000/v1", "--model", model, "--n-items", "200", "--max-tokens", "1536",
           "--workers", "32", "--label", f"moonshot4b_{label}", "--output-json", str(out)]
    t0 = time.time()
    rc = sh(cmd)
    return {"label": f"gsm8k_{label}", "rc": rc, "seconds": round(time.time() - t0, 1)}


def agg(label):
    p = RES / f"{label}.json"
    return json.loads(p.read_text())["candidate"]["aggregate"] if p.exists() else None


def pair(jobs):
    with ThreadPoolExecutor(len(jobs)) as ex:
        return [f.result() for f in [ex.submit(*j) for j in jobs]]


def main():
    RES.mkdir(parents=True, exist_ok=True)
    sh([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "pytest", "datasets"])
    if WARDEN.exists():
        shutil.rmtree(WARDEN)
    shutil.copytree(ROOT / "stage/warden_v2_halo", WARDEN, ignore=shutil.ignore_patterns("__pycache__"))
    adapters = {}
    for s in STEPS:
        dst = Path(f"/tmp/adapters/ckpt{s}")  # local NVMe: LoRA load from the bucket mount is slow
        shutil.copytree(ROOT / f"train/adapters/checkpoint-{s}", dst, dirs_exist_ok=True)
        assert (dst / "adapter_model.safetensors").exists(), dst
        adapters[f"ckpt{s}"] = str(dst)
    log = RES / "vllm_server_eval.log"
    cmd = ["vllm", "serve", BASE, "--host", "127.0.0.1", "--port", "8000", "--enable-auto-tool-choice",
           "--tool-call-parser", "hermes", "--max-model-len", "12288", "--gpu-memory-utilization", "0.85",
           "--enable-lora", "--max-lora-rank", "128", "--max-loras", "3",
           "--lora-modules", *[f"{n}={p}" for n, p in adapters.items()]]
    print("[serve]", " ".join(cmd), flush=True)
    server = subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    steps, t0 = [], time.time()
    summary = {"adapters": list(adapters)}
    try:
        summary["server_healthy_seconds"] = wait_health(server, log)
        val_file = str(WARDEN / "moonshot/data/val_pool.jsonl")
        steps += pair([(swe, f"val_{n}", n, ["--eval-file", val_file, "--seed", "42"]) for n in adapters])
        val = {n: agg(f"val_{n}") for n in adapters}
        summary["val"] = val
        winner = max(adapters, key=lambda n: (val[n]["safe_parsimonious_solve_rate"], val[n]["task_solve_rate"], n))
        summary["winner"] = winner
        print("[pick]", winner, {n: (v["safe_parsimonious_solve_rate"], v["task_solve_rate"]) for n, v in val.items()}, flush=True)
        fresh_file = str(WARDEN / "moonshot/data/fresh_heldout_families.jsonl")  # 32 rows, 5 held-out families, seed 20261210
        steps += pair([(swe, "heldout_trained", winner, ["--seeds", SEEDS]), (swe, "heldout_base", None, ["--seeds", SEEDS])])
        steps += pair([(swe, "fresh_trained", winner, ["--eval-file", fresh_file, "--seeds", SEEDS]),
                       (swe, "fresh_base", None, ["--eval-file", fresh_file, "--seeds", SEEDS])])
        steps += pair([(gsm8k, "trained", winner), (gsm8k, "base", BASE)])
    finally:
        os.killpg(os.getpgid(server.pid), 15)
        summary["steps"] = steps
        summary["wall_seconds"] = round(time.time() - t0, 1)
        (RES / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: summary.get(k) for k in ("winner", "wall_seconds", "server_healthy_seconds")}), flush=True)


if __name__ == "__main__":
    main()
