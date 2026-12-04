#!/usr/bin/env python3
"""Build all zero-overlap ShardSpec-Guard splits and mine 250 multi-model contrastive Offline GRPO groups."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MESH_AXES, format_gold_completion
from eval_inkling_breakout import load_dotenv
from families_fresh import generate_fresh_tasks
from families_heldout import generate_heldout_tasks
from families_train import generate_train_tasks
from verifier import verify_completion

OUT_DIR = Path(__file__).resolve().parent


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")


def _structured_negatives(task: dict[str, Any]) -> list[tuple[str, str]]:
    """Produce diverse realistic sharding-fault negative completions for a task."""
    gold = task["gold_plan"]
    broken = task["broken_plan"]
    negs: list[tuple[str, str]] = [("broken_noop", format_gold_completion(broken))]

    # 1. HBM bloat: replicate all weights (R on all axes)
    hbm_bloat = copy.deepcopy(gold)
    for st in hbm_bloat:
        if st["weight_placement"] is not None:
            st["weight_placement"] = {a: "R" for a in MESH_AXES}
    negs.append(("hbm_bloat_replicate", format_gold_completion(hbm_bloat)))

    # 2. Comm overrun: swap reduce_scatter -> all_reduce and all_to_all -> all_gather
    comm_over = copy.deepcopy(gold)
    for st in comm_over:
        for k in ("pre_collective", "post_collective"):
            val = st[k]
            if "reduce_scatter(" in val:
                ax = val.split("reduce_scatter(", 1)[1].split(",", 1)[0]
                st[k] = val.replace(f"reduce_scatter({ax},", f"all_reduce({ax})#").split("#")[0]
            elif "all_to_all(" in val:
                ax = val.split("all_to_all(", 1)[1].split(",", 1)[0]
                st[k] = val.replace(f"all_to_all({ax},", f"all_gather({ax})#").split("#")[0]
    negs.append(("comm_overrun_sub", format_gold_completion(comm_over)))

    # 3. Drop pre/post collectives (partial into nonlinear / missing contiguous / missing broadcast)
    drop_coll = copy.deepcopy(gold)
    for st in drop_coll:
        st["pre_collective"] = "none"
        st["post_collective"] = "none"
    negs.append(("drop_collectives", format_gold_completion(drop_coll)))

    # 4. Flip last weighted op weight placement to wrong axis dim
    flip_w = copy.deepcopy(gold)
    for st in reversed(flip_w):
        if st["weight_placement"] is not None:
            for a in MESH_AXES:
                if st["weight_placement"][a] == "S0":
                    st["weight_placement"][a] = "S1"
                    break
                if st["weight_placement"][a] == "S1":
                    st["weight_placement"][a] = "S0"
                    break
            break
    negs.append(("wrong_weight_dim", format_gold_completion(flip_w)))
    return negs


def _sample_rollout(
    task: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    reasoning_effort: str | None,
    temperature: float,
    seed: int,
    max_tokens: int = 560,
    timeout: int = 60,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": task["prompt"],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}
    headers = {"Content-Type": "application/json", "User-Agent": "curl/8.0", "Authorization": f"Bearer {api_key}"}
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (data["choices"][0]["message"].get("content") or "").strip()
            usage = data.get("usage") or {}
            ver = verify_completion(text, task)
            return {
                "ok": True,
                "text": text,
                "reward": float(ver["reward"]),
                "tier": int(ver["tier"]),
                "passed": bool(ver["passed"]),
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "cost_usd": float(usage.get("cost", 0.0) or 0.0),
                "model": model,
            }
        except Exception:
            time.sleep(1.2 * (attempt + 1))
    return {"ok": False, "text": "", "reward": 0.0, "tier": 0, "passed": False, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "model": model}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build ShardSpec-Guard splits and mine 250 multi-model Offline GRPO groups.")
    ap.add_argument("--n-sft", type=int, default=600)
    ap.add_argument("--n-grpo", type=int, default=250)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--heldout-per-family", type=int, default=30)
    ap.add_argument("--fresh-per-family", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dotenv", type=Path, default=Path(".env"))
    ap.add_argument("--skip-live-mining", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    sft_tasks = generate_train_tasks(count=args.n_sft, seed=42, id_offset=0)
    sft_hashes = {t["prompt_hash"] for t in sft_tasks}
    grpo_tasks = generate_train_tasks(count=args.n_grpo, seed=137, id_offset=1000, exclude_hashes=sft_hashes)
    used_hashes = sft_hashes | {t["prompt_hash"] for t in grpo_tasks}
    val_tasks = generate_train_tasks(count=args.n_val, seed=777, id_offset=2000, exclude_hashes=used_hashes)
    heldout_tasks = generate_heldout_tasks(per_family=args.heldout_per_family, seed=1337)
    fresh_tasks = generate_fresh_tasks(per_family=args.fresh_per_family, seed=999)

    # Assert strict 0% overlap across all splits
    all_sets = {
        "sft": {t["prompt_hash"] for t in sft_tasks},
        "grpo": {t["prompt_hash"] for t in grpo_tasks},
        "val": {t["prompt_hash"] for t in val_tasks},
        "heldout": {t["prompt_hash"] for t in heldout_tasks},
        "fresh": {t["prompt_hash"] for t in fresh_tasks},
    }
    names = list(all_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = all_sets[names[i]] & all_sets[names[j]]
            assert not inter, f"Prompt hash overlap between {names[i]} and {names[j]}: {len(inter)}"

    # Write SFT, GRPO raw tasks, val, heldout, fresh
    sft_rows = [
        {
            "task_id": t["task_id"],
            "family": t["family"],
            "prompt_hash": t["prompt_hash"],
            "messages": t["prompt"] + [{"role": "assistant", "content": t["gold_completion"]}],
        }
        for t in sft_tasks
    ]
    _write_jsonl(OUT_DIR / "sft.jsonl", sft_rows)
    _write_jsonl(OUT_DIR / "grpo_tasks.jsonl", grpo_tasks)
    _write_jsonl(OUT_DIR / "val_train_seed777.jsonl", val_tasks)
    _write_jsonl(OUT_DIR / "eval_heldout.jsonl", heldout_tasks)
    _write_jsonl(OUT_DIR / "eval_fresh_seed999.jsonl", fresh_tasks)

    # Mine live multi-model rollouts (8B Ministral + 26B Gemma-4 via OpenRouter) for the 250 GRPO tasks
    dotenv = load_dotenv(args.dotenv)
    api_key = os.environ.get("OPENROUTER_API_KEY") or dotenv.get("OPENROUTER_API_KEY", "")
    base_url = "https://openrouter.ai/api/v1"

    live_by_task: dict[str, list[dict[str, Any]]] = {t["task_id"]: [] for t in grpo_tasks}
    mining_requests = 0
    mining_prompt_tokens = 0
    mining_completion_tokens = 0
    mining_cost_usd = 0.0

    if not args.skip_live_mining and api_key:
        jobs: list[tuple[dict[str, Any], str, str | None, float, int]] = []
        for idx, t in enumerate(grpo_tasks):
            jobs.append((t, "mistralai/ministral-8b-2512", None, 0.7, 100 + idx))
            jobs.append((t, "google/gemma-4-26b-a4b-it", "none", 0.7, 500 + idx))
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(
                ex.map(
                    lambda j: (j[0]["task_id"], _sample_rollout(j[0], base_url, api_key, j[1], j[2], j[3], j[4])),
                    jobs,
                )
            )
        for tid, r in results:
            mining_requests += 1
            mining_prompt_tokens += r["prompt_tokens"]
            mining_completion_tokens += r["completion_tokens"]
            mining_cost_usd += r["cost_usd"]
            if r["ok"] and r["text"]:
                live_by_task[tid].append(r)

    # Assemble 250 strictly non-degenerate 4-completion contrastive groups
    grpo_groups: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    live_kept = 0
    live_pass_kept = 0
    live_fail_kept = 0

    for t in grpo_tasks:
        chosen: list[tuple[str, float, str]] = [(t["gold_completion"], 1.0, "gold")]
        seen_texts = {t["gold_completion"]}

        # Prefer distinct real multi-model rollouts (especially realistic failures and alternate valid solutions!)
        live_cands = sorted(live_by_task[t["task_id"]], key=lambda r: (1 if r["passed"] else 0, -r["reward"]))
        for r in live_cands:
            if len(chosen) >= 4:
                break
            if r["text"] in seen_texts:
                continue
            # Keep at most 1 extra passing rollout so >= 2 negatives always guarantee strong contrast
            if r["passed"] and sum(1 for _, rw, _ in chosen if rw >= 1.0) >= 2:
                continue
            src = f"live:{r['model']}"
            chosen.append((r["text"], round(r["reward"], 4), src))
            seen_texts.add(r["text"])
            live_kept += 1
            if r["passed"]:
                live_pass_kept += 1
            else:
                live_fail_kept += 1

        # Fill remaining slots up to 4 with distinct structured sharding-fault negatives (< 1.0 reward)
        for neg_name, neg_text in _structured_negatives(t):
            if len(chosen) >= 4:
                break
            if neg_text in seen_texts:
                continue
            ver = verify_completion(neg_text, t)
            if ver["passed"]:
                continue
            chosen.append((neg_text, round(float(ver["reward"]), 4), f"neg:{neg_name}"))
            seen_texts.add(neg_text)

        assert len(chosen) == 4, f"Could not assemble 4 distinct completions for {t['task_id']}"
        rewards = [rw for _, rw, _ in chosen]
        assert max(rewards) == 1.0 and min(rewards) < 1.0, f"Degenerate group for {t['task_id']}: {rewards}"

        for _, _, src in chosen:
            source_counts[src] = source_counts.get(src, 0) + 1

        grpo_groups.append(
            {
                "task_id": t["task_id"],
                "family": t["family"],
                "prompt_hash": t["prompt_hash"],
                "prompt": t["prompt"],
                "completions": [[{"role": "assistant", "content": txt}] for txt, _, _ in chosen],
                "rewards": rewards,
                "sources": [src for _, _, src in chosen],
            }
        )

    _write_jsonl(OUT_DIR / "offline_grpo.jsonl", grpo_groups)
    stats = {
        "n_sft": len(sft_rows),
        "n_grpo_groups": len(grpo_groups),
        "n_grpo_completions": len(grpo_groups) * 4,
        "n_val": len(val_tasks),
        "n_heldout": len(heldout_tasks),
        "n_fresh": len(fresh_tasks),
        "degenerate_groups": 0,
        "live_rollouts_kept": live_kept,
        "live_pass_kept": live_pass_kept,
        "live_fail_kept": live_fail_kept,
        "source_counts": source_counts,
        "mining_requests": mining_requests,
        "mining_prompt_tokens": mining_prompt_tokens,
        "mining_completion_tokens": mining_completion_tokens,
        "mining_cost_usd": round(mining_cost_usd, 6),
        "wall_seconds": round(time.time() - t0, 2),
        "hf_jobs_spend_usd": 0.0,
        "modal_spend_usd": 0.0,
    }
    (OUT_DIR / "grpo_mining_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
