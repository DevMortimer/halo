"""Build full SQLite-Guard datasets with real verified Ministral-3-8B contrastive rollouts
and measure the empirical 30-task Base ministral-8b-2512 baseline receipt.

Uses MISTRAL_API_KEY from the environment or local .env file (never prints keys).
"""

from __future__ import annotations

import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PKG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_DIR))

from generator import (
    generate_fresh_seed_file,
    generate_split,
    make_partial_ablation_sql,
    make_sft_rows,
    write_jsonl,
)
from families_heldout import HELDOUT_GENERATORS
from families_train import TRAIN_GENERATORS
from verifier import verify_migration

ENV_PATH = Path(".env")
BASE_MODEL = "ministral-8b-2512"


def load_mistral_key() -> str:
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line.startswith("MISTRAL_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("MISTRAL_API_KEY not found in .env")


def call_mistral(
    messages: list[dict[str, str]],
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 1600,
) -> dict[str, Any]:
    payload = {
        "model": BASE_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                "https://api.mistral.ai/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return {
                "content": data["choices"][0]["message"]["content"] or "",
                "usage": data.get("usage", {}),
                "error": None,
            }
        except Exception as exc:
            if attempt == 4:
                return {"content": "", "usage": {}, "error": f"{type(exc).__name__}: {str(exc)[:140]}"}
            time.sleep(1.5 * (attempt + 1))
    return {"content": "", "usage": {}, "error": "exhausted"}


def run_base_baseline_30(heldout_tasks: list[dict[str, Any]], api_key: str) -> dict[str, Any]:
    """Evaluate Base ministral-8b-2512 (temp=0.0) on 30 balanced held-out tasks (6 per family)."""
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in heldout_tasks:
        by_fam.setdefault(t["family"], []).append(t)
    probe_tasks = []
    for fam in sorted(by_fam.keys()):
        probe_tasks.extend(by_fam[fam][:6])

    t0 = time.time()

    def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
        resp = call_mistral(task["prompt"], api_key, temperature=0.0, max_tokens=1800)
        vres = verify_migration(task, resp["content"])
        return {
            "task_id": task["task_id"],
            "family": task["family"],
            "passed": vres.passed,
            "reward": vres.reward,
            "s_exec": vres.s_exec,
            "s_schema": vres.s_schema,
            "s_backfill": vres.s_backfill,
            "s_valid": vres.s_valid,
            "s_adversarial": vres.s_adversarial,
            "elapsed_ms": round(vres.elapsed_ms, 3),
            "failure_reasons": vres.failure_reasons[:4],
            "api_error": resp["error"],
            "usage": resp["usage"],
        }

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_eval_one, probe_tasks):
            rows.append(r)

    wall = round(time.time() - t0, 2)
    n_pass = sum(1 for r in rows if r["passed"])
    pass_rate = round(n_pass / len(rows), 4)
    mean_reward = round(statistics.mean(r["reward"] for r in rows), 4)
    per_family: dict[str, dict[str, Any]] = {}
    for fam in sorted(by_fam.keys()):
        frows = [r for r in rows if r["family"] == fam]
        fp = sum(1 for r in frows if r["passed"])
        per_family[fam] = {
            "n": len(frows),
            "passed": fp,
            "pass_rate": round(fp / len(frows), 4),
            "mean_reward": round(statistics.mean(r["reward"] for r in frows), 4),
        }

    receipt = {
        "model": BASE_MODEL,
        "temperature": 0.0,
        "n_tasks": len(rows),
        "passed": n_pass,
        "pass_rate": pass_rate,
        "mean_reward": mean_reward,
        "verifier_median_ms": round(statistics.median(r["elapsed_ms"] for r in rows), 3),
        "wall_seconds": wall,
        "per_family": per_family,
        "results": rows,
    }
    out_path = PKG_DIR / "base_baseline_30.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"[BASELINE 30] model={BASE_MODEL} pass={n_pass}/{len(rows)} ({100.0*pass_rate:.1f}%) "
        f"mean_reward={mean_reward:.4f} median_verify={receipt['verifier_median_ms']}ms wall={wall}s",
        flush=True,
    )
    for fam, st in per_family.items():
        print(f"  {fam:34s}: {st['passed']}/{st['n']} ({100.0*st['pass_rate']:5.1f}%) rew={st['mean_reward']:.3f}")
    return receipt


def build_offline_grpo(grpo_tasks: list[dict[str, Any]], api_key: str) -> list[dict[str, Any]]:
    """Build 250 Halo offline_grpo rows with real verified ministral-8b-2512 rollouts + gold + partial contrast."""
    t0 = time.time()

    def _build_group(task: dict[str, Any]) -> dict[str, Any]:
        # Sample 2 live on-policy rollouts from Base ministral-8b-2512 at temperature=0.7
        cand_texts: list[tuple[str, str]] = [("gold", task["gold_completion"])]
        for s_idx in range(2):
            resp = call_mistral(task["prompt"], api_key, temperature=0.7, max_tokens=1600)
            txt = (resp["content"] or "").strip()
            if txt:
                cand_texts.append((f"base_live_{s_idx}", txt))

        # Add deterministic partial-fix ablation and buggy-draft passthrough as backup negatives
        partial_sql = make_partial_ablation_sql(task)
        cand_texts.append(("partial_ablation", f"Diagnosis:\n- Partial migration update.\n\n```sql\n{partial_sql}\n```"))
        cand_texts.append(("buggy_passthrough", f"```sql\n{task['buggy_sql']}\n```"))

        # Deduplicate completions and verify every single one live with sqlite3 verifier
        seen: set[str] = set()
        scored: list[tuple[str, float, str]] = []
        for src, text in cand_texts:
            key = text.strip()
            if not key or key in seen:
                continue
            seen.add(key)
            vres = verify_migration(task, key)
            scored.append((key, float(vres.reward), src))

        # Select 4 diverse completions guaranteeing max=1.0, min<1.0, and rich reward spread
        gold_item = next(x for x in scored if x[1] == 1.0)
        others = [x for x in scored if x[0] != gold_item[0]]
        # Prefer real live base rollouts first, then partial/buggy to ensure non-degenerate group
        live_others = [x for x in others if x[2].startswith("base_live_")]
        fallback_others = [x for x in others if not x[2].startswith("base_live_")]

        chosen = [gold_item]
        for item in live_others[:2]:
            chosen.append(item)
        # Ensure at least one strictly negative (< 1.0) completion and total group size = 4
        for item in fallback_others:
            if len(chosen) >= 4:
                break
            if all(c[1] == 1.0 for c in chosen) and item[1] == 1.0:
                continue
            chosen.append(item)
        # If still < 4, pad with remaining distinct candidates
        for item in others:
            if len(chosen) >= 4:
                break
            if item[0] not in {c[0] for c in chosen}:
                chosen.append(item)

        rewards = [c[1] for c in chosen]
        if max(rewards) != 1.0 or min(rewards) >= 1.0 or len(set(rewards)) < 2:
            raise AssertionError(f"Degenerate GRPO group on {task['task_id']}: rewards={rewards}")

        return {
            "task_id": task["task_id"],
            "family": task["family"],
            "tables": task["tables"],
            "prompt_hash": task["prompt_hash"],
            "prompt": task["prompt"],
            "completions": [[{"role": "assistant", "content": c[0]}] for c in chosen],
            "rewards": rewards,
            "sources": [c[2] for c in chosen],
        }

    grpo_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for i, row in enumerate(ex.map(_build_group, grpo_tasks), 1):
            grpo_rows.append(row)
            if i % 50 == 0 or i == len(grpo_tasks):
                live_n = sum(sum(1 for s in r["sources"] if s.startswith("base_live_")) for r in grpo_rows)
                print(
                    f"[GRPO ROLLOUTS] {i}/{len(grpo_tasks)} groups built ({live_n} live base rollouts) "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    write_jsonl(PKG_DIR / "offline_grpo.jsonl", grpo_rows)
    return grpo_rows


def main() -> None:
    seed = 20261203
    print("[1/4] Generating zero-overlap SFT (600), GRPO tasks (250), Held-Out (150), and Fresh-Seed (30)...", flush=True)
    sft_tasks = generate_split(TRAIN_GENERATORS, 600, "train_sft", seed=seed, idx_offset=0)
    grpo_tasks = generate_split(TRAIN_GENERATORS, 250, "train_grpo", seed=seed + 777, idx_offset=2000)
    heldout_tasks = generate_split(HELDOUT_GENERATORS, 150, "eval_heldout", seed=seed + 9999, idx_offset=0)

    sft_rows = make_sft_rows(sft_tasks)
    write_jsonl(PKG_DIR / "sft.jsonl", sft_rows)
    write_jsonl(PKG_DIR / "eval_heldout.jsonl", heldout_tasks)
    generate_fresh_seed_file(PKG_DIR / "eval_fresh_seed999.jsonl", fresh_seed=999, count=30)
    print(f"      Wrote sft.jsonl ({len(sft_rows)}), eval_heldout.jsonl ({len(heldout_tasks)}), eval_fresh_seed999.jsonl (30).", flush=True)

    api_key = load_mistral_key()

    print("[2/4] Measuring empirical 30-task Base ministral-8b-2512 baseline on held-out families...", flush=True)
    receipt = run_base_baseline_30(heldout_tasks, api_key)

    if "--baseline-only" in sys.argv:
        return

    print("[3/4] Collecting real verified ministral-8b-2512 contrastive rollouts for 250 Offline GRPO groups...", flush=True)
    grpo_rows = build_offline_grpo(grpo_tasks, api_key)
    all_rews = [r for row in grpo_rows for r in row["rewards"]]
    live_cnt = sum(sum(1 for s in row["sources"] if s.startswith("base_live_")) for row in grpo_rows)
    print(
        f"[4/4] DONE: sft={len(sft_rows)}, offline_grpo={len(grpo_rows)} groups ({live_cnt} live base rollouts, "
        f"mean_r={statistics.mean(all_rews):.3f}, 0% degenerate), base_30={100.0*receipt['pass_rate']:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
