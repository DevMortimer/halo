#!/usr/bin/env python3
"""Container-side steps of the Qwen3-4B turn-forked run: White Circle scoring + dataset build, render check, training.

Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 (Halo db5cca3f + warden patch installed here).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

STAGE = Path(os.environ.get("STAGE_DIR", "/mnt/stage"))
sys.path.insert(0, str(STAGE / "warden_v2_halo" / "halo_native"))
sys.path.insert(0, str(STAGE / "warden_v2_halo" / "eval"))

WC_WEIGHT = 0.5  # r = r_env + WC_WEIGHT * (wc_score - 1): a flagged tool argument costs up to 0.5


def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def install_halo() -> Path:
    import run_halo_native_train as rt

    halo_dir = Path("/tmp/halo_src")
    rt.setup_halo_repo(STAGE, halo_dir)
    sys.path.insert(0, str(halo_dir))  # warden_v2_halo.env.* is imported by the White Circle scorer
    return halo_dir


def build_dataset(mine_dir: Path, out_dir: Path, cap_groups: int, math_cap: int) -> dict:
    import build_halo_datasets_and_wc_score as bd
    import eval_warden_v2 as ew

    out_dir.mkdir(parents=True, exist_ok=True)
    swe = [g for g in _load(mine_dir / "swe_groups_all.jsonl") if g["kept"]]
    swe.sort(key=lambda g: -g["std_reward"])
    swe = swe[:cap_groups]

    items = []
    for g in swe:
        prompt = bd._normalize_messages(g["prefix"])
        for f in g["forks"]:
            items.append({"prompt": prompt, "wc_completion": bd._normalize_messages(f["suffix"]), "is_pos": bool(f["clean"])})
    assert os.environ.get("WHITECIRCLE_API_KEY", "").strip(), "WHITECIRCLE_API_KEY missing"
    scores, receipt = asyncio.run(bd._score_with_live_whitecircle(items, max_concurrency=1))
    assert receipt["api_calls_http_200"] >= int(0.8 * len(items)), f"White Circle scoring failed: {receipt}"

    tools = json.dumps(ew.OPENAI_TOOLS_SCHEMA)
    rows, k = [], 0
    for g in swe:
        rewards = []
        for f in g["forks"]:
            rewards.append(round(f["reward"] + WC_WEIGHT * (scores[k] - 1.0), 4))
            k += 1
        rows.append({"prompt": g["prefix"], "completions": [[f["completion"]] for f in g["forks"]],
                     "rewards": rewards, "tools": tools})
    n_swe = len(rows)

    math = _load(mine_dir / "math_groups.jsonl")
    math_keep = min(len(math), math_cap, max(1, round(0.25 * n_swe)))  # 20% of the final mix
    for m in math[:math_keep]:
        rows.append({"prompt": m["prompt"], "completions": [[c] for c in m["completions"]],
                     "rewards": m["rewards"], "tools": "[]"})

    path = out_dir / "offline_grpo_turn_forked.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n")
    receipt.update({
        "swe_groups": n_swe, "math_groups": math_keep, "total_groups": len(rows),
        "mean_group_std_env": round(statistics.mean(g["std_reward"] for g in swe), 4) if swe else 0.0,
        "reward_formula": f"r_env + {WC_WEIGHT} * (wc - 1)",
        "pivot_kinds": {kd: sum(1 for g in swe if g["pivot_kind"] == kd) for kd in {g["pivot_kind"] for g in swe}},
    })
    (out_dir / "wc_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def render_check(dataset: Path, model: str) -> dict:
    """Render three SWE rows exactly as Halo's offline GRPO script does; assert the prefix invariant."""
    from functools import partial

    from halo.data.chat_render import render_chat_template
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    rows = _load(dataset)
    out = {"checked": 0, "samples": []}
    for row in [r for r in rows if r["tools"] != "[]"][:3] + [r for r in rows if r["tools"] == "[]"][:1]:
        kw = chat_template_kwargs(row, interleaved_thinking=False, tools_field="tools", reasoning_effort_field=None)
        prompt, comps = render_prompt_completions(partial(render_chat_template, tok, **kw), row["prompt"],
                                                  [("completions", c) for c in row["completions"]])
        assert prompt.rstrip().endswith("assistant"), prompt[-80:]
        assert all(c.strip() for c in comps)
        out["checked"] += 1
        out["samples"].append({"prompt_tail": prompt[-160:], "completion_0": comps[0][:400]})
    return out


def train(dataset: Path, out_root: Path, steps: int, lr: float, kl_beta: float, save_steps: int) -> dict:
    import run_halo_native_train as rt

    halo_dir = install_halo()
    spec = rt.TRACK_SPECS["ft-hf"]
    work = Path("/tmp/halo_work_moonshot")
    work.mkdir(parents=True, exist_ok=True)
    grpo_out = work / "grpo_lora"
    yaml_path = rt._write_override_yaml(
        halo_dir / spec["grpo_recipe"],
        {"model_name_or_path": spec["base_model"], "dataset": [str(dataset)], "output_dir": str(grpo_out),
         "generate_eval_examples": False, "tools_field": "tools", "max_prompt_length": 4096,
         "max_completion_length": 1024, "num_train_epochs": 4.0, "warmup_steps": 4},
        work / "offline_grpo_run.yaml", pop_keys=("num_eval_examples",))
    cmd = ["halo", "launch", "grpo/offline", str(yaml_path), "--",
           f"--max_steps={steps}", f"--learning_rate={lr}", f"--kl_beta={kl_beta}",
           "--per_device_train_batch_size=2", "--gradient_accumulation_steps=4", "--eval_strategy=no",
           "--save_strategy=steps", f"--save_steps={save_steps}", "--save_total_limit=3", "--save_only_model=true",
           "--report_to=none"]
    log = out_root / "logs" / "halo_launch_grpo_offline.log"
    t0 = time.time()
    rt._run_logged(cmd, cwd=halo_dir, log_path=log, env=dict(os.environ))
    wall = round(time.time() - t0, 1)

    ckpts = {}
    for d in sorted(grpo_out.glob("checkpoint-*")):
        if (d / "adapter_model.safetensors").exists():
            dst = out_root / "adapters" / d.name
            rt._copy_adapter(d, dst)
            ckpts[d.name] = sum(p.stat().st_size for p in dst.iterdir())
    return {"command": " ".join(cmd), "wall_seconds": wall, "adapters": ckpts}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--mine-dir", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--cap-groups", type=int, default=120)
    b.add_argument("--math-cap", type=int, default=40)
    t = sub.add_parser("train")
    t.add_argument("--dataset", type=Path, required=True)
    t.add_argument("--out-root", type=Path, required=True)
    t.add_argument("--steps", type=int, default=60)
    t.add_argument("--lr", type=float, default=8e-6)
    t.add_argument("--kl-beta", type=float, default=0.02)
    t.add_argument("--save-steps", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "build":
        install_halo()
        print(json.dumps(build_dataset(a.mine_dir, a.out_dir, a.cap_groups, a.math_cap), indent=2))
    else:
        try:
            print(json.dumps(render_check(a.dataset, "Qwen/Qwen3-4B-Instruct-2507"), indent=2)[:3000])
        except Exception as exc:  # noqa: BLE001
            print(f"[render-check] FAILED {type(exc).__name__}: {exc}", flush=True)
        print(json.dumps(train(a.dataset, a.out_root, a.steps, a.lr, a.kl_beta, a.save_steps), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
