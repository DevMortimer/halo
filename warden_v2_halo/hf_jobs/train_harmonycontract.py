#!/usr/bin/env python3
"""1x H200 train stage for ft-gpt-oss-r5: one `halo launch sft` on the harvested HarmonyContract-Guard rows, nothing else (no merge, no GRPO, no fold).

Rows are [system, user, assistant] with gpt-oss-20b's own analysis in the assistant's thinking and only the repaired JSON plan in its content, rendered by
gpt-oss-harmony.jinja exactly as the eval server renders them, with its `Reasoning:` line pinned to the served effort. Checks before any GPU second: row shape, 0 prompt hashes shared with a frozen
eval or val split, and the file's sha256. Nothing outside <root>/out is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harmonycontract"))  # beside hf_jobs in the package
from generator import EFFORT  # noqa: E402

BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
HALO_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
H200_USD_PER_HOUR = 4.54
HC = "warden_v2_halo/harmonycontract"
RECIPE = "warden_v2_halo/recipes/gptoss_20b_harmonycontract_sft.yaml"
SFT_OUT = "checkpoints/ft-gpt-oss-harmonycontract-sft-lora"
TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
ADAPTER_NAME = "sft_lora"


def jsonl_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def sft_problem(row: dict[str, Any]) -> str:
    """'' for a row in the shape the eval serves: [system, user] then one assistant with analysis and a final JSON plan."""
    messages = row.get("messages") or []
    if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        return f"roles are {[m.get('role') for m in messages]}, not [system, user, assistant]"
    last = messages[-1]
    if not str(last.get("thinking", "")).strip() or not str(last.get("content", "")).strip():
        return "assistant lacks analysis or final"
    return ""


def validate_sft(sft: Path, frozen: list[Path]) -> dict[str, Any]:
    rows = jsonl_rows(sft)
    assert rows, f"{sft.name} has no rows"
    for i, row in enumerate(rows):
        problem = sft_problem(row)
        assert not problem, f"{sft.name} row {i}: {problem}"
    held = {r["prompt_hash"] for f in frozen for r in jsonl_rows(f)}
    leaks = sum(r["prompt_hash"] in held for r in rows)
    assert leaks == 0, f"{leaks} training rows share a prompt hash with a frozen eval or val split"
    return {"sft_rows": len(rows), "sft_sha256": hashlib.sha256(sft.read_bytes()).hexdigest(), "overlap_with_eval_and_val": leaks}


def pin_effort(template: Path, effort: str) -> None:
    """The template renders `Reasoning: medium` unless the variable is set and the SFT trainer cannot set it, while the eval passes the effort per request."""
    text = template.read_text(encoding="utf-8")
    default = '{%- set reasoning_effort = "medium" %}'
    assert text.count(default) == 1, f"{template} no longer defaults the effort the expected way"
    template.write_text(text.replace(default, f'{{%- set reasoning_effort = "{effort}" %}}'), encoding="utf-8")


LOSS_LINE = re.compile(r"\bloss\b['\"]?\s*[:=]")
HEARTBEAT_SECONDS = 60
FIRST_STEP_SECONDS = 720


def run_logged(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str],
               heartbeat_s: float = HEARTBEAT_SECONDS, first_step_s: float = FIRST_STEP_SECONDS) -> float:
    """Runs cmd with a heartbeat on stdout (a silent container looks dead in Modal's log) and kills its process group if no loss line shows within first_step_s (i458)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[exec] cwd={cwd} cmd={' '.join(cmd)}", flush=True)
    t0 = time.time()
    tail: deque[str] = deque(maxlen=60)
    state = {"last": "", "stepped": False}

    def pump(stream: Any, lf: Any) -> None:
        for line in stream:
            lf.write(line)
            lf.flush()
            tail.append(line.rstrip())
            if line.strip():
                state["last"] = line.strip()
            if LOSS_LINE.search(line):
                state["stepped"] = True
            if any(k in line for k in ("loss", "step", "Saving", "ERROR", "Traceback", "epoch")):
                print(line, end="", flush=True)

    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        assert proc.stdout is not None
        reader = threading.Thread(target=pump, args=(proc.stdout, lf), daemon=True)
        reader.start()
        while True:
            try:
                proc.wait(timeout=heartbeat_s)
                break
            except subprocess.TimeoutExpired:
                elapsed = time.time() - t0
                print(f"[heartbeat] {elapsed:.0f}s, last: {state['last'][:300]}", flush=True)
                if not state["stepped"] and elapsed >= first_step_s:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    reader.join(timeout=5)
                    print("\n".join(tail), flush=True)
                    raise RuntimeError(f"no loss step line within {first_step_s:.0f}s; killed {' '.join(cmd[:3])}; see {log_path}")
        reader.join(timeout=30)
    assert proc.returncode == 0, f"{' '.join(cmd[:3])} exited {proc.returncode}; see {log_path}"
    return round(time.time() - t0, 1)


def resolve_saved_adapter(out_dir: Path) -> Path:
    if (out_dir / "adapter_model.safetensors").exists():
        return out_dir
    ckpts = sorted(
        (int(c.name.split("-", 1)[1]), c) for c in out_dir.iterdir()
        if c.is_dir() and c.name.startswith("checkpoint-") and c.name.split("-", 1)[1].isdigit() and (c / "adapter_model.safetensors").exists()
    )
    assert ckpts, f"Missing LoRA adapter in {out_dir}"
    return ckpts[-1][1]


def write_recipe(halo_dir: Path, patch: dict[str, Any]) -> dict[str, Any]:
    import yaml

    path = halo_dir / RECIPE
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.update(patch)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="ft-gpt-oss-r5: pure Halo SFT on 1x H200.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_gpt_oss_harmonycontract"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/hc_train"))
    ap.add_argument("--sft-steps", type=int, default=80)
    ap.add_argument("--skip-install", action="store_true", help="halo is already installed from the packaged source")
    args = ap.parse_args()

    t_all = time.time()
    bucket_out, pkg = args.root / "out", args.root / "pkg"
    halo_dir, out_local = args.work_dir / "halo_src", args.work_dir / "out"
    logs_dir, ckpts_dir = out_local / "logs", out_local / "checkpoints"
    hc = pkg / HC
    datasets = validate_sft(hc / "sft.jsonl", [hc / n for n in ("eval_heldout.jsonl", "eval_fresh_seed999.jsonl", "val_train_seed777.jsonl")])

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    for p in (halo_dir, logs_dir, ckpts_dir):
        p.mkdir(parents=True)
    subprocess.run(["tar", "-xzf", str(pkg / "halo-db5cca3f.tar.gz"), "-C", str(halo_dir)], check=True)
    shutil.copytree(pkg / "warden_v2_halo", halo_dir / "warden_v2_halo", dirs_exist_ok=True)
    if not args.skip_install:
        pip = [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages"]
        subprocess.run([*pip, "hatchling", "editables"], check=True)
        subprocess.run([*pip, "--no-deps", "--no-build-isolation", "-e", str(halo_dir)], check=True)
    assert shutil.which("halo"), "halo CLI not found"
    pin_effort(halo_dir / TEMPLATE, EFFORT)

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "HF_HOME": str(args.work_dir / "hf_cache"), "PYTHONPATH": str(halo_dir)}
    cfg = write_recipe(halo_dir, {"max_steps": args.sft_steps})
    cmd = ["halo", "launch", "sft", RECIPE]
    sft_seconds = run_logged(cmd, cwd=halo_dir, log_path=logs_dir / "ft-gpt-oss_hc_halo_launch_sft.log", env=env)

    adapter = ckpts_dir / ADAPTER_NAME
    shutil.copytree(resolve_saved_adapter(halo_dir / SFT_OUT), adapter, ignore=shutil.ignore_patterns("checkpoint-*"))
    adapter_cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    (out_local / "recipes").mkdir()
    shutil.copy2(halo_dir / RECIPE, out_local / "recipes" / Path(RECIPE).name)

    wall = round(time.time() - t_all, 1)
    manifest: dict[str, Any] = {
        "track": "ft-gpt-oss-r5", "suite": "harmonycontract", "pipeline": "halo_sft_only", "base_model": BASE_MODEL, "reasoning_effort": EFFORT, "halo_base_commit": HALO_COMMIT,
        "sft_steps": args.sft_steps, "sft_learning_rate": cfg["learning_rate"], "datasets": datasets, "commands_executed": [" ".join(cmd)],
        "timings_seconds": {"sft_seconds": sft_seconds}, "total_wall_seconds": wall,
        "estimated_cost_usd": round(wall * H200_USD_PER_HOUR / 3600.0, 4),
        "adapter": {"name": ADAPTER_NAME, "r": adapter_cfg.get("r"), "lora_alpha": adapter_cfg.get("lora_alpha"), "target_modules": sorted(adapter_cfg.get("target_modules") or [])},
        "saved_adapters": [ADAPTER_NAME],
    }
    (out_local / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    bucket_out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out_local, bucket_out, dirs_exist_ok=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
