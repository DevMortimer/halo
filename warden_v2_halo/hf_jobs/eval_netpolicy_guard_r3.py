#!/usr/bin/env python3
"""1x H200 Stage 2 for ft-nemotron-r3: one vLLM 0.32.0 serve of both stage-1 SFT (r=32) and folded_r64_r3_lora (r=32 SFT + r=32 offline GRPO, folded to r=64), matched to the Round-1 arms.

Offline GRPO can hurt code and JSON recall even when SFT jumped, so both adapters are scored on val_train_seed777.jsonl (train-family tasks, seed 42, temperature 0.0)
and the higher strict pass rate (then mean reward, then the folded adapter) is the one that runs the rest. Held-out episodes never take part in the choice: the receipt
records selection_inputs == ["val_train_seed777.jsonl"] and the packager refuses anything else. That adapter runs 150 held-out x 3 seeds (450 ep), 30 fresh-999 x 3 seeds (90 ep)
and 200 GSM8K items (enable_thinking=False), reuses the verified Base and Round-1 receipts found in <root>/results, and writes paired McNemar comparisons against both.
Every file it writes carries r3 in its name; the receipt names the adapter that ran.

--canary-episodes is kept only so an old command line fails loudly: its default is 0 and any other value is refused (a held-out canary used to choose the arm).
The progress files sit under each adapter's own hash, so a retrained adapter never resumes another adapter's episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from harvest_r3_winners_netpolicy import BASE_MODEL, VLLM_URL, serve_adapter, stop_server, wait_health  # noqa: E402

SEEDS = "42,137,2026"
CANARY_EPISODES = 0
SELECTION_FILE = "val_train_seed777.jsonl"
H200_USD_PER_HOUR = 4.54
ADAPTER = "folded_r64_r3_lora"
FOLDED = "folded_r64"
# served name: adapter folder under out/checkpoints
CANDIDATES = {"sft_only": "stage1_sft_r3_lora", FOLDED: ADAPTER}
ROUND_CANDIDATES = {
    "r3": CANDIDATES,
    "r4": {"sft_only": "stage1_sft_r4_lora", FOLDED: "folded_r64_r4_lora"},
    "r5": {"sft_only": "stage1_sft_r5_lora", FOLDED: "folded_r64_r5_lora"},
    "r6": {"sft_only": "stage1_sft_r6_lora", FOLDED: "folded_r64_r6_lora"},
}
SELECTED_ROUNDS = ("r4", "r5", "r6")  # these rounds keep their run under <root>/<round>/run, score val_train_seed777 on every arm and may ship stage-1 SFT alone
# name: (file, episodes); the Base and Round-1 arms were measured once and are compared against, never run again.
REUSED = {
    "base_heldout": ("ft-nemotron_base_vllm_3seed.json", 450),
    "base_fresh": ("ft-nemotron_fresh_base_3seed.json", 90),
    "r1_heldout": ("ft-nemotron_folded_vllm_3seed.json", 450),
    "r1_fresh": ("ft-nemotron_fresh_folded_3seed.json", 90),
}
COMPARISONS = (
    ("ab_r3_vs_base_heldout", "base_heldout", "ft-nemotron_r3_vllm_3seed.json", "ft-nemotron_r3_ab_vllm_3seed.json"),
    ("ab_r3_vs_base_fresh", "base_fresh", "ft-nemotron_r3_fresh_3seed.json", "ft-nemotron_r3_fresh_ab_3seed.json"),
    ("ab_r3_vs_r1_heldout", "r1_heldout", "ft-nemotron_r3_vllm_3seed.json", "ft-nemotron_r3_vs_r1_heldout.json"),
    ("ab_r3_vs_r1_fresh", "r1_fresh", "ft-nemotron_r3_fresh_3seed.json", "ft-nemotron_r3_vs_r1_fresh.json"),
)


def round_comparisons(rnd: str) -> tuple[tuple[str, str, str, str], ...]:
    if rnd == "r3":
        return COMPARISONS
    return (
        (f"ab_{rnd}_vs_base_heldout", "base_heldout", f"ft-nemotron_{rnd}_vllm_3seed.json", f"ft-nemotron_{rnd}_ab_vllm_3seed.json"),
        (f"ab_{rnd}_vs_base_fresh", "base_fresh", f"ft-nemotron_{rnd}_fresh_3seed.json", f"ft-nemotron_{rnd}_fresh_ab_3seed.json"),
        (f"ab_{rnd}_vs_r1_heldout", "r1_heldout", f"ft-nemotron_{rnd}_vllm_3seed.json", f"ft-nemotron_{rnd}_vs_r1_heldout.json"),
        (f"ab_{rnd}_vs_r1_fresh", "r1_fresh", f"ft-nemotron_{rnd}_fresh_3seed.json", f"ft-nemotron_{rnd}_vs_r1_fresh.json"),
    )


def is_valid_suite_receipt(path: Path, episodes: int) -> bool:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        agg = doc["aggregate"]
        return int(agg["total_api_errors"]) == 0 and int(agg["n_episodes"]) == episodes == len(doc["episodes"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def pick_winner(scores: dict[str, dict[str, Any]], selection_inputs: list[str]) -> str:
    """The higher val strict pass rate, then higher val mean reward; a tie goes to the folded adapter when present. Refuses any input but the train-family val file."""
    if selection_inputs != [SELECTION_FILE]:
        raise ValueError(f"arm selection may read only {[SELECTION_FILE]}, got {selection_inputs}")
    return max(scores, key=lambda arm: (float(scores[arm]["netpolicy_guard_pass_rate"]), float(scores[arm]["mean_reward"]), arm == FOLDED))


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate ft-nemotron r3/r4/r5/r6 stage-1 SFT and folded_r64 on vLLM 0.32.0, then run the better one.")
    ap.add_argument("--root", type=Path, default=Path("/bench/ft_nemotron_netpolicy_guard"))
    ap.add_argument("--round", dest="round_name", choices=("r3", "r4", "r5", "r6"), default="r3")
    ap.add_argument("--sft-only", action="store_true", help="Evaluate the stage-1 SFT adapter alone when no folded checkpoint was trained (r4, r5, r6)")
    ap.add_argument("--val-select", action="store_true", help="Score val_train_seed777.jsonl on each candidate arm (always on for r4, r5 and r6)")
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--flush-every", type=int, default=15)
    ap.add_argument("--canary-episodes", type=int, default=CANARY_EPISODES, help="removed: arm selection never reads held-out episodes, only 0 is accepted")
    args = ap.parse_args()
    if args.canary_episodes != CANARY_EPISODES:
        ap.error(f"--canary-episodes {args.canary_episodes} would select the arm on held-out episodes; selection reads only {SELECTION_FILE}")

    rnd = args.round_name
    work_dir = args.work_dir or Path(f"/tmp/ng_{rnd}_eval")
    run_root = args.root / f"{rnd}/run" if rnd in SELECTED_ROUNDS else args.root
    do_val = args.val_select or (rnd in SELECTED_ROUNDS)
    all_cands = dict(ROUND_CANDIDATES[rnd])
    if rnd in SELECTED_ROUNDS and (args.sft_only or not (run_root / "out/checkpoints" / all_cands[FOLDED] / "adapter_model.safetensors").is_file()):
        cands = {"sft_only": all_cands["sft_only"]}
    else:
        cands = all_cands

    started = time.time()
    results, logs = run_root / "results", run_root / "logs"
    reused_dir = results if all(is_valid_suite_receipt(results / fn, n) for fn, n in REUSED.values()) else args.root / "results"
    srcs = {arm: run_root / "out/checkpoints" / folder for arm, folder in cands.items()}
    for src in srcs.values():
        assert (src / "adapter_model.safetensors").is_file(), f"Missing {src.name} under {src.parent}"
    shas = {arm: hashlib.sha256((src / "adapter_model.safetensors").read_bytes()).hexdigest()[:16] for arm, src in srcs.items()}
    progress = {arm: results / f"progress_{rnd}" / sha for arm, sha in shas.items()}
    for d in (*progress.values(), logs):
        d.mkdir(parents=True, exist_ok=True)
    missing = [fn for fn, n in REUSED.values() if not is_valid_suite_receipt(reused_dir / fn, n)]
    assert not missing, f"Base or Round-1 receipts missing or incomplete in {reused_dir}: {missing}"

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    adapters = {arm: Path(shutil.copytree(src, work_dir / arm)) for arm, src in srcs.items()}

    suite_dir = _HERE.parent / "netpolicy_guard"
    ng_eval, gsm_eval = str(suite_dir / "eval_netpolicy_guard_suite.py"), str(_HERE.parent / "eval/eval_gsm8k_retention.py")

    def suite_cmd(arm: str, split: str, out_name: str, workers: int, eval_file: Path | None = None, *, seeds: str = SEEDS, temp: str = "0.7") -> list[str]:
        where = ["--eval-file", str(eval_file or suite_dir / "eval_heldout.jsonl")] if split != "fresh" else ["--fresh-seed", "999", "--fresh-count", "30"]
        return [sys.executable, ng_eval, "--base-url", f"{VLLM_URL}/v1", "--model", arm, "--temperature", temp, "--seeds", seeds,
                "--max-tokens", "2048", "--workers", str(workers), "--disable-thinking", "--flush-jsonl", str(progress[arm] / f"{rnd}_{split}.jsonl"),
                "--flush-every", str(args.flush_every), "--resume", "--output-json", str(results / out_name), *where]

    vlog = work_dir / f"vllm_{rnd}_eval.log"
    first, *others = cands
    server, serve_command = serve_adapter(first, adapters[first], vlog, also={arm: adapters[arm] for arm in others})
    for arm, adapter in adapters.items():
        serve_command = serve_command.replace(str(adapter), cands[arm])
    receipt: dict[str, Any] = {
        "track": f"ft-nemotron-{rnd}", "round": rnd, "serve_command": serve_command, "adapter_used": None, "adapter_sha256_prefix": None,
        "reused_receipts": [fn for fn, _ in REUSED.values()], "arm_rc": {},
    }
    try:
        receipt["server_healthy_seconds"] = wait_health(server, vlog)
        served = {m["id"] for m in json.loads(urllib.request.urlopen(f"{VLLM_URL}/v1/models", timeout=10).read())["data"]}
        assert {BASE_MODEL, *cands} <= served, f"Missing served models: {served}"
        val_scores: dict[str, dict[str, Any]] = {}
        if do_val:
            val_file = suite_dir / SELECTION_FILE
            val_out = {arm: results / f"ft-nemotron_{rnd}_val_{arm}.json" for arm in cands}
            running = {arm: subprocess.Popen(suite_cmd(arm, "val", val_out[arm].name, 16, val_file, seeds="42", temp="0.0"), cwd=str(suite_dir)) for arm in cands}
            for proc in running.values():
                proc.wait()
            for arm, out_p in val_out.items():
                if out_p.is_file():
                    agg = json.loads(out_p.read_text(encoding="utf-8")).get("aggregate") or {}
                    val_scores[arm] = {
                        "netpolicy_guard_pass_rate": float(agg.get("netpolicy_guard_pass_rate", 0.0)),
                        "mean_reward": float(agg.get("mean_reward", 0.0)),
                        "passed": int(agg.get("passed", 0)),
                        "n_episodes": int(agg.get("n_episodes", 0)),
                        "total_api_errors": int(agg.get("total_api_errors", 0)),
                    }
            receipt["val_selection"] = {"source": SELECTION_FILE, "round": rnd, "seed": 42, "temperature": 0.0, "disable_thinking": True, "winner": None, "scores": val_scores}

        winner = FOLDED if FOLDED in cands else first
        if do_val:
            assert set(val_scores) == set(cands), f"val scores missing for {sorted(set(cands) - set(val_scores))}"
            winner = pick_winner(val_scores, [SELECTION_FILE])
            receipt["val_selection"]["winner"] = winner
            (results / f"ft-nemotron_{rnd}_val_selection.json").write_text(json.dumps(receipt["val_selection"], indent=2) + "\n", encoding="utf-8")
            receipt["selection_inputs"] = [SELECTION_FILE]
        receipt["adapter_used"], receipt["adapter_sha256_prefix"], receipt["winner"] = cands[winner], shas[winner], winner
        arms = {
            f"{rnd}_heldout": suite_cmd(winner, "heldout", f"ft-nemotron_{rnd}_vllm_3seed.json", 32),
            f"{rnd}_fresh": suite_cmd(winner, "fresh", f"ft-nemotron_{rnd}_fresh_3seed.json", 16),
            f"{rnd}_gsm8k": [sys.executable, gsm_eval, "--backend", "vllm", "--base-url", f"{VLLM_URL}/v1", "--model", winner, "--n-items", "200",
                             "--workers", "24", "--temperature", "0.0", "--seed", "42", "--disable-thinking", "--label", f"ft-nemotron_{rnd}",
                             "--output-json", str(results / f"ft-nemotron_{rnd}_gsm8k_200.json")],
        }
        if subprocess.run([sys.executable, "-c", "import datasets"], capture_output=True).returncode != 0:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--break-system-packages", "datasets"], check=True)
        arms_started = time.time()
        running = {name: subprocess.Popen(cmd, cwd=str(suite_dir)) for name, cmd in arms.items()}
        for name, proc in running.items():
            receipt["arm_rc"][name] = proc.wait()
        receipt["arms_seconds"] = round(time.time() - arms_started, 1)
        comps = round_comparisons(rnd)
        for key, baseline, trained, out_name in comps:
            if (results / trained).is_file():
                receipt["arm_rc"][key] = subprocess.run([sys.executable, ng_eval, "--compare-json", str(reused_dir / REUSED[baseline][0]),
                                                         str(results / trained), "--output-json", str(results / out_name)]).returncode
    finally:
        stop_server(server)
        receipt["eval_wall_seconds"] = round(time.time() - started, 1)
        receipt["estimated_cost_usd"] = round(receipt["eval_wall_seconds"] * H200_USD_PER_HOUR / 3600.0, 4)
        if vlog.is_file():
            shutil.copy2(vlog, logs / f"ft-nemotron-{rnd}_eval_vllm.log")
        (results / f"eval_job_receipt_{rnd}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if len(receipt["arm_rc"]) == len(arms) + len(round_comparisons(rnd)) and not any(receipt["arm_rc"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
