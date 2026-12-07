#!/usr/bin/env python3
"""1x H200 Stage 1 for ft-nemotron-r3: two Halo stages from the Base model and an exact r=64 fold.

Stage 1 is `halo launch sft` (r=32, alpha=64) from the Base model on Round-1's SFT rows plus the verified Stage 0 rows.
Stage 2 is `halo run after-training/merge-peft-adapters` and then `halo launch grpo/offline` (r=32, alpha=64) on the real
contrast groups Stage 0 sampled: per prompt a simulator-verified winner next to answers the simulator failed. The two
adapters fold into one r=64 adapter (fold_two_stage_lora.py, parity checked), the shape verify_submission_ready.py
expects of a two-stage submission. The Round-1 adapter only proposed the Stage 0 rows; it is not trained on.

Every Stage 0 row and group is proven against the simulator again before anything trains. Writes
out/checkpoints/{stage1_sft_r3_lora,stage2_grpo_r3_lora,folded_r64_r3_lora}, out/r3/sft_r3_curriculum.jsonl, both recipes
under out/recipes/, out/fold_parity_receipt_r3.json and out/train_manifest_r3.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from harvest_r3_winners_netpolicy import BASE_MODEL, load_forbidden_hashes, read_jsonl, validate_r3_corpus, validate_r3_grpo, write_jsonl  # noqa: E402

HALO_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
H200_USD_PER_HOUR = 4.54
BASE_RECIPE = "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft.yaml"
R3_RECIPE = "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft_r3.yaml"
BASE_GRPO_RECIPE = "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_offline_grpo.yaml"
R3_GRPO_RECIPE = "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_offline_grpo_r3.yaml"
ROUND1_DATASET = "warden_v2_halo/netpolicy_guard/sft.jsonl"
R3_DATASET = "warden_v2_halo/netpolicy_guard/sft_r3_curriculum.jsonl"
R3_GRPO_DATASET = "warden_v2_halo/netpolicy_guard/grpo_r3.jsonl"
SFT_OUTPUT = "checkpoints/ft-nemotron-netpolicy-guard-sft-r3-lora"
MERGED = "checkpoints/ft-nemotron-netpolicy-guard-sft-r3-merged"
GRPO_OUTPUT = "checkpoints/ft-nemotron-netpolicy-guard-grpo-r3-lora"
FOLDED_OUTPUT = "checkpoints/ft-nemotron-netpolicy-guard-folded-r3-lora"
STAGE1, STAGE2, ADAPTER = "stage1_sft_r3_lora", "stage2_grpo_r3_lora", "folded_r64_r3_lora"
# Round-2's offline GRPO at 5e-6 moved a r=32 LoRA by about 0.007 nats; this band is where the adapter actually changes.
GRPO_LR_BAND = (3.0e-5, 5.0e-5)
# Round-5 trains Stage 2 on the Stage-1 adapter's own samples, which are already close to the winners, so it takes a gentler step inside its own band.
GRPO_LR_BAND_R5 = (1.0e-5, 2.5e-5)
# Per-round Stage 2 defaults: (learning rate, kl_beta, epochs)
GRPO_DEFAULTS = {"r3": (4.0e-5, 0.02, 2), "r4": (4.0e-5, 0.02, 2), "r5": (1.5e-5, 0.03, 1), "r6": (1.5e-5, 0.03, 1)}

ROUND_SPECS: dict[str, dict[str, str]] = {
    "r3": {
        "track": "ft-nemotron-r3",
        "sft_recipe": R3_RECIPE,
        "grpo_recipe": R3_GRPO_RECIPE,
        "dataset": R3_DATASET,
        "grpo_dataset": R3_GRPO_DATASET,
        "sft_output": SFT_OUTPUT,
        "merged": MERGED,
        "grpo_output": GRPO_OUTPUT,
        "folded_output": FOLDED_OUTPUT,
        "stage1": STAGE1,
        "stage2": STAGE2,
        "adapter": ADAPTER,
        "manifest": "train_manifest_r3.json",
        "parity": "fold_parity_receipt_r3.json",
        "curriculum_rel": "r3/sft_r3_curriculum.jsonl",
    },
    "r4": {
        "track": "ft-nemotron-r4",
        "sft_recipe": "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft_r4.yaml",
        "grpo_recipe": "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_offline_grpo_r4.yaml",
        "dataset": "warden_v2_halo/netpolicy_guard/sft_r4_curriculum.jsonl",
        "grpo_dataset": "warden_v2_halo/netpolicy_guard/grpo_r4.jsonl",
        "sft_output": "checkpoints/ft-nemotron-netpolicy-guard-sft-r4-lora",
        "merged": "checkpoints/ft-nemotron-netpolicy-guard-sft-r4-merged",
        "grpo_output": "checkpoints/ft-nemotron-netpolicy-guard-grpo-r4-lora",
        "folded_output": "checkpoints/ft-nemotron-netpolicy-guard-folded-r4-lora",
        "stage1": "stage1_sft_r4_lora",
        "stage2": "stage2_grpo_r4_lora",
        "adapter": "folded_r64_r4_lora",
        "manifest": "train_manifest_r4.json",
        "parity": "fold_parity_receipt_r4.json",
        "curriculum_rel": "r4/sft_r4_curriculum.jsonl",
    },
    "r5": {
        "track": "ft-nemotron-r5",
        "sft_recipe": "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft_r5.yaml",
        "grpo_recipe": "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_offline_grpo_r5.yaml",
        "dataset": "warden_v2_halo/netpolicy_guard/sft_r5_curriculum.jsonl",
        "grpo_dataset": "warden_v2_halo/netpolicy_guard/grpo_r5.jsonl",
        "sft_output": "checkpoints/ft-nemotron-netpolicy-guard-sft-r5-lora",
        "merged": "checkpoints/ft-nemotron-netpolicy-guard-sft-r5-merged",
        "grpo_output": "checkpoints/ft-nemotron-netpolicy-guard-grpo-r5-lora",
        "folded_output": "checkpoints/ft-nemotron-netpolicy-guard-folded-r5-lora",
        "stage1": "stage1_sft_r5_lora",
        "stage2": "stage2_grpo_r5_lora",
        "adapter": "folded_r64_r5_lora",
        "manifest": "train_manifest_r5.json",
        "parity": "fold_parity_receipt_r5.json",
        "curriculum_rel": "r5/sft_r5_curriculum.jsonl",
    },
    "r6": {
        "track": "ft-nemotron-r6",
        "sft_recipe": "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_sft_r6.yaml",
        "grpo_recipe": "warden_v2_halo/recipes/nemotron_3.5_lightning_netpolicy_guard_offline_grpo_r6.yaml",
        "dataset": "warden_v2_halo/netpolicy_guard/sft_r6_curriculum.jsonl",
        "grpo_dataset": "warden_v2_halo/netpolicy_guard/grpo_r6.jsonl",
        "sft_output": "checkpoints/ft-nemotron-netpolicy-guard-sft-r6-lora",
        "merged": "checkpoints/ft-nemotron-netpolicy-guard-sft-r6-merged",
        "grpo_output": "checkpoints/ft-nemotron-netpolicy-guard-grpo-r6-lora",
        "folded_output": "checkpoints/ft-nemotron-netpolicy-guard-folded-r6-lora",
        "stage1": "stage1_sft_r6_lora",
        "stage2": "stage2_grpo_r6_lora",
        "adapter": "folded_r64_r6_lora",
        "manifest": "train_manifest_r6.json",
        "parity": "fold_parity_receipt_r6.json",
        "curriculum_rel": "r6/sft_r6_curriculum.jsonl",
    },
}
R5_SFT_EPOCHS, R5_SFT_WARMUP = 2.0, 8
ONPOLICY_ROUNDS = ("r5", "r6")  # Stage 2 trains on contrast groups the Stage-1 adapter sampled itself; r6 reuses r5's 240 GRPO tasks, harvest and validators
R5_GRPO_PROMPT_LENGTH, R5_GRPO_COMPLETION_LENGTH = 4096, 3072  # r5 prompts reach about 3.9k tokens and a 5-VPC gold about 2.4k


def build_curriculum(round1: list[dict[str, Any]], r3: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-1's rows once, then once more with the Round-3 rows spread evenly through them in their own (easy to hard)
    order, the hardest row last. Round-1 trained two epochs on its rows; here the second one carries the new rows."""
    first = [{"task_id": r["task_id"], "family": r["family"], "prompt_hash": r["prompt_hash"], "tier": "round1", "source": "gold", "messages": r["messages"]}
             for r in round1]
    slots = [((i + 0.5) / len(first), 0, i, row) for i, row in enumerate(first)] + [((j + 1) / len(r3), 1, j, row) for j, row in enumerate(r3)]
    return first + [slot[3] for slot in sorted(slots, key=lambda slot: slot[:3])]


# Measured with the Nemotron tokenizer on Round-1's 600 SFT rows (3,373,064 chars, 1,422,392 tokens).
CHARS_PER_TOKEN = 2.37
MAX_LENGTH = 6144  # Round-3's longest row is 5079 tokens, so 4096 would drop its tail under bfd packing


def curriculum_tokens(curriculum: list[dict[str, Any]]) -> int:
    return math.ceil(sum(len(m["content"]) for r in curriculum for m in r["messages"]) / CHARS_PER_TOKEN)


def build_r3_recipe(
    base_cfg: dict[str, Any],
    *,
    tokens: int,
    lr: float | None = None,
    dataset_path: str = R3_DATASET,
    output_dir: str = SFT_OUTPUT,
    epochs: float = 1.0,
    warmup_steps: int | None = None,
) -> dict[str, Any]:
    """Round-1's Stage 1 recipe, from the same Base model, as `epochs` passes over `tokens` curriculum tokens. Packing at
    MAX_LENGTH keeps every step one fixed [1, 6144] shape, so the Mamba-2 Triton kernels compile once; the
    unpacked 8192 run autotuned every distinct padded length and logged no step in 2700 s. Packing reorders rows, so
    the curriculum's easy-to-hard order does not reach the optimizer."""
    cfg = {k: v for k, v in base_cfg.items() if k not in ("test_size", "num_train_epochs", "eval_steps")}
    assert epochs >= 1.0, f"Stage 1 must train at least 1.0 full epoch, got epochs={epochs}"
    per_step_tokens = MAX_LENGTH * int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"])
    steps = max(math.ceil(tokens / per_step_tokens), math.ceil(tokens * epochs / per_step_tokens))
    assert steps * per_step_tokens >= tokens, f"max_steps={steps} truncates below 1.0 full epoch ({tokens} tokens)"
    cfg.update(
        dataset=[dataset_path],
        output_dir=output_dir,
        packing=True,
        max_length=MAX_LENGTH,
        max_steps=steps,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=steps,
        save_total_limit=1,
    )
    if lr is not None:
        cfg["learning_rate"] = lr
    if warmup_steps is not None:
        cfg["warmup_steps"] = warmup_steps
    return cfg


def build_grpo_recipe(
    base_cfg: dict[str, Any],
    *,
    merged_model: str,
    groups: int,
    lr: float,
    kl_beta: float,
    epochs: int,
    dataset_path: str = R3_GRPO_DATASET,
    output_dir: str = GRPO_OUTPUT,
    lr_band: tuple[float, float] = GRPO_LR_BAND,
    max_prompt_length: int = 3584,
    max_completion_length: int = 2560,
) -> dict[str, Any]:
    """Round-1's Stage 2 recipe on the merged Stage 1 model and the round's groups: r=32 alpha=64 again so the fold is r=64, a
    learning rate in GRPO_LR_BAND, degenerate groups dropped, and enough steps for `epochs` passes over the groups."""
    assert lr_band[0] <= lr <= lr_band[1], f"offline GRPO learning rate {lr} is outside {lr_band}: the LoRA would not move"
    per_step = int(base_cfg["per_device_train_batch_size"]) * int(base_cfg["gradient_accumulation_steps"])
    steps = max(1, math.ceil(groups * epochs / per_step))
    cfg = {k: v for k, v in base_cfg.items() if k != "num_train_epochs"}
    cfg.update(
        model_name_or_path=merged_model, dataset=[dataset_path], output_dir=output_dir, lora_r=32, lora_alpha=64, kl_beta=kl_beta,
        max_prompt_length=max_prompt_length, max_completion_length=max_completion_length,
        drop_degenerate_groups=True, learning_rate=lr, max_steps=steps, warmup_steps=min(6, max(1, steps // 8)), eval_strategy="no",
        save_strategy="steps", save_steps=steps, save_total_limit=1, save_only_model=True, generate_eval_examples=False,
    )
    return cfg


HEARTBEAT_S = 60
FIRST_STEP_S = 900  # Round-1's SFT logged its first step ~2 min after the model load; the first Modal attempt logged none in 2700 s and its log died with the container


def run_logged(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str], first_step_marker: str | None = None) -> float:
    """Runs cmd, logging to log_path. A heartbeat line with the last output line goes to stdout (which Modal returns even when the call times out); when
    first_step_marker is given and no output line holds it within FIRST_STEP_S the process group is killed, so a stalled launch costs minutes, not the step limit."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[exec] {' '.join(cmd)}", flush=True)
    started = time.time()
    seen, last, stalled, done = first_step_marker is None, [""], [False], threading.Event()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        assert proc.stdout is not None

        def watch() -> None:
            while not done.wait(HEARTBEAT_S):
                print(f"[heartbeat] {round(time.time() - started)} s, last output: {last[0][:200]}", flush=True)
                if not seen and time.time() - started > FIRST_STEP_S:
                    stalled[0] = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    return

        threading.Thread(target=watch, daemon=True).start()
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            last[0] = line.strip() or last[0]
            seen = seen or (first_step_marker or "") in line
            if any(k in line for k in ("loss", "Saving", "ERROR", "Traceback")):
                print(line, end="", flush=True)
        rc = proc.wait()
        done.set()
    wall = round(time.time() - started, 1)
    if rc != 0:
        print("\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]), flush=True)
        why = f"no training step ({first_step_marker}) in {FIRST_STEP_S} s" if stalled[0] else f"rc={rc}"
        raise RuntimeError(f"Command failed ({why}) after {wall}s: {' '.join(cmd)}")
    return wall


def resolve_saved_adapter(out_dir: Path) -> Path:
    if (out_dir / "adapter_model.safetensors").exists():
        return out_dir
    ckpts = sorted((int(c.name.split("-", 1)[1]), c) for c in out_dir.glob("checkpoint-*") if (c / "adapter_model.safetensors").exists())
    assert ckpts, f"Missing LoRA adapter in {out_dir}"
    return ckpts[-1][1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ft-nemotron r3/r4/r5/r6 on 1x H200: SFT from Base, optional merge + offline GRPO + r=64 fold (r5: on-policy contrast groups from the Stage-1 adapter).")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_nemotron_netpolicy_guard"))
    ap.add_argument("--round", dest="round_name", choices=("r3", "r4", "r5", "r6"), default="r3")
    ap.add_argument("--sft-only", action="store_true", help="Skip Stage-2 offline GRPO and r=64 fold (r4, r5 and r6 pure-SFT arm only)")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--learning-rate", type=float, default=None, help="Stage 1; default: Round-1's Stage 1 rate from its recipe")
    ap.add_argument("--grpo-learning-rate", type=float, default=None, help=f"Stage 2; default per round {GRPO_DEFAULTS}, within the round's band")
    ap.add_argument("--grpo-epochs", type=int, default=None)
    ap.add_argument("--kl-beta", type=float, default=None)
    ap.add_argument("--skip-install", action="store_true")
    args = ap.parse_args()

    rnd = args.round_name
    spec = ROUND_SPECS[rnd]
    if args.sft_only and rnd == "r3":
        raise SystemExit("--sft-only is supported for --round r4, r5 and r6 only (keeping --round r3 two-stage contract intact)")
    default_lr, default_kl, default_epochs = GRPO_DEFAULTS[rnd]
    grpo_lr = default_lr if args.grpo_learning_rate is None else args.grpo_learning_rate
    kl_beta = default_kl if args.kl_beta is None else args.kl_beta
    grpo_epochs = default_epochs if args.grpo_epochs is None else args.grpo_epochs
    work_dir = args.work_dir or Path(f"/tmp/ng_{rnd}_train")

    started = time.time()
    pkg = args.root / "pkg"
    forbidden = load_forbidden_hashes(pkg / "warden_v2_halo/netpolicy_guard")
    if rnd == "r4":
        r4_dir = args.root / "r4"
        out = r4_dir / "run/out"
        corpus, groups, tasks = r4_dir / "sft_r4.jsonl", r4_dir / "grpo_r4.jsonl", r4_dir / "tasks_r4.jsonl"
        if str(r4_dir) not in sys.path:
            sys.path.insert(0, str(r4_dir))
        from harvest_r4 import validate_r4_corpus, validate_r4_grpo  # noqa: PLC0415

        dataset = validate_r4_corpus(corpus, tasks, forbidden)
        grpo_dataset = None if args.sft_only else validate_r4_grpo(groups, tasks, forbidden)
    elif rnd in ONPOLICY_ROUNDS:
        r5_dir, rnd_dir = args.root / "r5", args.root / rnd
        out = rnd_dir / "run/out"
        corpus, tasks, prompts = rnd_dir / f"sft_{rnd}_curriculum.jsonl", rnd_dir / f"tasks_{rnd}.jsonl", rnd_dir / f"grpo_prompts_{rnd}.jsonl"
        for d in (r5_dir, rnd_dir):
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
        from build_r5 import validate_r5_prompts  # noqa: PLC0415
        from onpolicy_r5 import MIN_GROUPS, validate_r5_grpo  # noqa: PLC0415

        if rnd == "r5":
            from build_r5 import validate_r5_corpus as validate_corpus  # noqa: PLC0415
        else:
            from build_r6 import validate_r6_corpus as validate_corpus  # noqa: PLC0415

        dataset = validate_corpus(corpus, tasks, forbidden)
        sft_hashes = {r["prompt_hash"] for r in read_jsonl(corpus)}
        grpo_prompts = validate_r5_prompts(prompts, forbidden, sft_hashes)
        grpo_dataset = None  # the contrast groups do not exist until Stage 1 has been sampled
    else:
        out = args.root / "out"
        corpus, groups, tasks = out / "r3/sft_r3.jsonl", out / "r3/grpo_r3.jsonl", out / "r3/tasks_r3.jsonl"
        dataset, grpo_dataset = validate_r3_corpus(corpus, tasks, forbidden), validate_r3_grpo(groups, tasks, forbidden)
    print(f"[{rnd}_train] corpus proven again: {json.dumps(dataset)} {json.dumps(grpo_dataset)}", flush=True)
    if rnd in ONPOLICY_ROUNDS:
        # The curriculum is the corpus itself: Round-1 is present once, as subsampled rows, never concatenated a second time.
        curriculum = read_jsonl(corpus)
        round1_rows = int(dataset["tier_round1_sub"])
        new_rows = int(dataset["tier_r5"]) if rnd == "r5" else int(dataset["rows"]) - round1_rows
        build_receipt = json.loads((rnd_dir / f"build_receipt_{rnd}.json").read_text(encoding="utf-8"))
        assert build_receipt["dataset"]["sha256"] == dataset["sha256"], f"build_receipt_{rnd}.json describes another corpus"
        stage1_tokens = int(build_receipt["dataset"]["total_tokens"])
    else:
        round1 = read_jsonl(pkg / ROUND1_DATASET)
        curriculum = build_curriculum(round1, read_jsonl(corpus))
        round1_rows, new_rows = len(round1), len(curriculum) - 2 * len(round1)
        stage1_tokens = curriculum_tokens(curriculum)

    halo_dir, local = work_dir / "halo_src", work_dir / "out"
    logs, ckpts, recipes = local / "logs", local / "checkpoints", local / "recipes"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    for d in (halo_dir, logs, ckpts, recipes, local / rnd):
        d.mkdir(parents=True)
    subprocess.run(["tar", "-xzf", str(pkg / "halo-db5cca3f.tar.gz"), "-C", str(halo_dir)], check=True)
    shutil.copytree(pkg / "warden_v2_halo", halo_dir / "warden_v2_halo", dirs_exist_ok=True)
    write_jsonl(local / spec["curriculum_rel"], curriculum)
    shutil.copy2(local / spec["curriculum_rel"], halo_dir / spec["dataset"])
    if rnd not in ONPOLICY_ROUNDS and not args.sft_only:
        shutil.copy2(groups, halo_dir / spec["grpo_dataset"])
    if not args.skip_install:
        pip = [sys.executable, "-m", "pip", "install", "-q", "--break-system-packages"]
        subprocess.run([*pip, "hatchling", "editables"], check=True)
        subprocess.run([*pip, "--no-deps", "--no-build-isolation", "-e", str(halo_dir)], check=True)
    assert shutil.which("halo"), "halo CLI not found"
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "HF_HOME": str(work_dir / "hf_cache"), "PYTHONPATH": str(halo_dir)}
    timings: dict[str, float] = {}
    commands: list[str] = []

    def step(name: str, cmd: list[str], log: str, first_step_marker: str | None = None) -> None:
        commands.append(" ".join(cmd))
        timings[name] = run_logged(cmd, cwd=halo_dir, log_path=logs / log, env=env, first_step_marker=first_step_marker)

    # Stage 1: SFT from Base
    cfg = build_r3_recipe(
        yaml.safe_load((halo_dir / BASE_RECIPE).read_text(encoding="utf-8")),
        tokens=stage1_tokens,
        lr=args.learning_rate,
        dataset_path=spec["dataset"],
        output_dir=spec["sft_output"],
        epochs=R5_SFT_EPOCHS if rnd in ONPOLICY_ROUNDS else 1.0,
        warmup_steps=R5_SFT_WARMUP if rnd in ONPOLICY_ROUNDS else None,
    )
    assert cfg["model_name_or_path"] == BASE_MODEL, f"{rnd} trains from the Base model, not {cfg['model_name_or_path']}"
    if rnd in ONPOLICY_ROUNDS:
        assert (cfg["lora_r"], cfg["lora_alpha"], cfg["gradient_accumulation_steps"], cfg["lr_scheduler_type"], cfg["packing"], cfg["max_length"], cfg["warmup_steps"]) == (32, 64, 8, "cosine", True, MAX_LENGTH, R5_SFT_WARMUP), cfg
    for dst in (halo_dir / spec["sft_recipe"], recipes / Path(spec["sft_recipe"]).name):
        dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    step(f"sft_{rnd}_seconds", ["halo", "launch", "sft", spec["sft_recipe"]], f"ft-nemotron-{rnd}_halo_launch_sft.log", "'loss'")
    shutil.copytree(resolve_saved_adapter(halo_dir / spec["sft_output"]), ckpts / spec["stage1"], ignore=shutil.ignore_patterns("checkpoint-*"))

    parity_doc: dict[str, Any] | None = None
    grpo_info: dict[str, Any] | None = None
    onpolicy: dict[str, Any] | None = None
    skip_stage2 = bool(args.sft_only)
    if rnd in ONPOLICY_ROUNDS and not skip_stage2:
        # Stage 1.5: the Stage-1 adapter, served by vLLM on this GPU, answers the 240 GRPO tasks 4 times each; its real failures become the contrast groups.
        groups = local / rnd / f"grpo_{rnd}.jsonl"
        receipt_path = local / rnd / f"onpolicy_receipt_{rnd}.json"
        step("onpolicy_harvest_seconds", [sys.executable, str(r5_dir / "onpolicy_r5.py"), "--adapter-dir", str(ckpts / spec["stage1"]), "--tasks", str(prompts), "--out", str(groups),
                                          "--work-dir", str(work_dir / "onpolicy"), "--receipt", str(receipt_path)], f"ft-nemotron-{rnd}_onpolicy_harvest.log")
        onpolicy = json.loads(receipt_path.read_text(encoding="utf-8"))
        if onpolicy["groups"] < MIN_GROUPS:
            print(f"[{rnd}_train] only {onpolicy['groups']} contrast groups (< {MIN_GROUPS}): Stage 2 is skipped and the Stage-1 adapter ships alone", flush=True)
            skip_stage2 = True
        else:
            grpo_dataset = validate_r5_grpo(groups, prompts, forbidden, sft_hashes)
            shutil.copy2(groups, halo_dir / spec["grpo_dataset"])
    if not skip_stage2:
        assert grpo_dataset is not None
        merged = halo_dir / spec["merged"]
        step("stage1_merge_seconds", ["halo", "run", "after-training/merge-peft-adapters", "--", "--adapter_dir", str(ckpts / spec["stage1"]),
                                      "--output_dir", str(merged), "--streaming"], f"ft-nemotron-{rnd}_stage1_merge.log")
        assert (merged / "config.json").is_file(), f"Missing merged config.json in {merged}"
        grpo_cfg = build_grpo_recipe(
            yaml.safe_load((halo_dir / BASE_GRPO_RECIPE).read_text(encoding="utf-8")),
            merged_model=str(merged),
            groups=grpo_dataset["groups"],
            lr=grpo_lr,
            kl_beta=kl_beta,
            epochs=grpo_epochs,
            dataset_path=spec["grpo_dataset"],
            output_dir=spec["grpo_output"],
            **({"lr_band": GRPO_LR_BAND_R5, "max_prompt_length": R5_GRPO_PROMPT_LENGTH, "max_completion_length": R5_GRPO_COMPLETION_LENGTH} if rnd in ONPOLICY_ROUNDS else {}),
        )
        if rnd in ONPOLICY_ROUNDS:
            assert grpo_cfg["loss_type"] == "dapo", grpo_cfg["loss_type"]
        (halo_dir / spec["grpo_recipe"]).write_text(yaml.safe_dump(grpo_cfg, sort_keys=False), encoding="utf-8")
        (recipes / Path(spec["grpo_recipe"]).name).write_text(yaml.safe_dump({**grpo_cfg, "model_name_or_path": spec["merged"]}, sort_keys=False), encoding="utf-8")
        step(f"offline_grpo_{rnd}_seconds", ["halo", "launch", "grpo/offline", spec["grpo_recipe"]], f"ft-nemotron-{rnd}_halo_launch_offline_grpo.log", "'loss'")
        shutil.rmtree(merged)  # 63 GB of merged weights
        shutil.copytree(resolve_saved_adapter(halo_dir / spec["grpo_output"]), ckpts / spec["stage2"], ignore=shutil.ignore_patterns("checkpoint-*"))
        parity_path = local / spec["parity"]
        step("fold_seconds", [sys.executable, "warden_v2_halo/tools/fold_two_stage_lora.py", "--stage1", str(ckpts / spec["stage1"]), "--stage2", str(ckpts / spec["stage2"]),
                              "--output", str(ckpts / spec["adapter"]), "--verify-parity", "--parity-json", str(parity_path)], f"ft-nemotron-{rnd}_fold_lora.log")
        parity_doc = json.loads(parity_path.read_text(encoding="utf-8"))
        grpo_info = {"max_steps": grpo_cfg["max_steps"], "learning_rate": grpo_cfg["learning_rate"], "kl_beta": grpo_cfg["kl_beta"], "loss_type": grpo_cfg["loss_type"],
                     "epochs": grpo_epochs, "drop_degenerate_groups": grpo_cfg["drop_degenerate_groups"]}

    stage_names = (spec["stage1"],) if skip_stage2 else (spec["stage1"], spec["stage2"], spec["adapter"])
    cfgs = {name: json.loads((ckpts / name / "adapter_config.json").read_text(encoding="utf-8")) for name in stage_names}
    shipped_name = spec["stage1"] if skip_stage2 else spec["adapter"]
    total = round(time.time() - started, 1)
    manifest: dict[str, Any] = {
        "track": spec["track"], "round": rnd, "suite": "netpolicy_guard",
        "pipeline": "sft_only_r32_from_base" if skip_stage2 else "two_stage_sft_grpo_r64_fold_from_base",
        "base_model": BASE_MODEL, "halo_base_commit": HALO_COMMIT, "sft_recipe": spec["sft_recipe"],
        "grpo_recipe": None if skip_stage2 else spec["grpo_recipe"],
        "sft_only": skip_stage2, "packing": True, "max_length": MAX_LENGTH,
        "max_steps": cfg["max_steps"], "learning_rate": cfg["learning_rate"],
        "grpo": grpo_info, "dataset": dataset, "grpo_dataset": grpo_dataset, "grpo_prompts": grpo_prompts if rnd in ONPOLICY_ROUNDS else None, "onpolicy": onpolicy,
        "curriculum": {"rows": len(curriculum), "round1_rows": round1_rows, f"{rnd}_rows": new_rows,
                       "sha256": hashlib.sha256((local / spec["curriculum_rel"]).read_bytes()).hexdigest()},
        "commands_executed": commands, "timings_seconds": timings, "total_wall_seconds": total,
        "estimated_cost_usd": round(total * H200_USD_PER_HOUR / 3600.0, 4), "parity": parity_doc,
        "stages": {name: {"r": cfgs[name].get("r"), "lora_alpha": cfgs[name].get("lora_alpha")} for name in ((spec["stage1"],) if skip_stage2 else (spec["stage1"], spec["stage2"]))},
        "adapter": {"name": shipped_name, "r": cfgs[shipped_name].get("r"), "lora_alpha": cfgs[shipped_name].get("lora_alpha"),
                    "size_mb": round((ckpts / shipped_name / "adapter_model.safetensors").stat().st_size / 2**20, 2)},
    }
    (local / spec["manifest"]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.copytree(local, out, dirs_exist_ok=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
