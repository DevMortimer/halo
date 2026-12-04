#!/usr/bin/env python3
"""Build the zero-overlap ShardSpec-Guard v2 splits: compact prompts, state-trace completions, 4-way contrastive GRPO groups.

Writes *_v2.jsonl and build_stats_v2.json next to this file. Fails (writes nothing) when any prompt would be truncated, when a
gold trace does not pass the verifier, when a split shares a prompt, task or spec with another, or when a train graph topology
equals a held-out or fresh-999 topology.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MESH_AXES  # noqa: E402
from families_fresh import generate_fresh_tasks  # noqa: E402
from families_heldout import generate_heldout_tasks  # noqa: E402
from families_train_v2 import TRAIN_FAMILIES_V2, generate_train_tasks_v2, topology  # noqa: E402
from shardspec_v2 import SIMULATION_ERROR, load_token_counter, prompt_token_count, render_trace_completion, to_v2, verify_v2  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
SFT_RECIPE = OUT_DIR / "recipes/inkling2_mini_shardspec_v2_sft.yaml"
GRPO_RECIPE = OUT_DIR / "recipes/inkling2_mini_shardspec_v2_offline_grpo.yaml"
EVAL_MAX_TOKENS = 768  # eval_inkling_shardspec.py `--max-tokens` default for --round r2 (ROUND_DEFAULTS); gold traces end by 640


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")


def _swap(value: str) -> list[tuple[str, str]]:
    """Plausible wrong replacements of one collective: the cheaper one for the dearer and back, or another target dim."""
    out: list[tuple[str, str]] = []
    if value.startswith("reduce_scatter("):
        ax, dim = value[len("reduce_scatter(") : -1].split(",")
        out.append(("rs_to_all_reduce", f"all_reduce({ax})"))
        out += [("rs_other_dim", f"reduce_scatter({ax},{d})") for d in "012" if d != dim]
    elif value.startswith("all_reduce("):
        ax = value[len("all_reduce(") : -1]
        out.append(("all_reduce_to_rs", f"reduce_scatter({ax},1)"))
    elif value.startswith("all_to_all("):
        ax, dim = value[len("all_to_all(") : -1].split(",")
        out.append(("a2a_to_all_gather", f"all_gather({ax})"))
        out += [("a2a_other_dim", f"all_to_all({ax},{d})") for d in "012" if d != dim]
    elif value.startswith("all_gather("):
        ax = value[len("all_gather(") : -1]
        out.append(("all_gather_to_a2a", f"all_to_all({ax},0)"))
    return out


def single_op_mutations(task: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Every plan one edit away from gold: a dropped or swapped collective, or one weight axis moved."""
    gold = task["gold_plan"]
    mesh = task["spec"]["mesh"]
    active = [a for a in MESH_AXES if mesh[a] > 1]
    out: list[tuple[str, list[dict[str, Any]]]] = []

    def edit(i: int, **changes: Any) -> list[dict[str, Any]]:
        plan = copy.deepcopy(gold)
        plan[i].update(changes)
        return plan

    for i, st in enumerate(gold):
        for key in ("pre_collective", "post_collective"):
            if st[key] == "none":
                continue
            out.append((f"drop_{key.split('_')[0]}", edit(i, **{key: "none"})))
            out += [(f"{kind}_{key.split('_')[0]}", edit(i, **{key: new})) for kind, new in _swap(st[key])]
        wp = st["weight_placement"]
        if wp is None:
            continue
        w_shape = task["spec"]["ops"][i]["weight"]["shape"]
        for ax in active:
            for tok in ("R", "S0", "S1", "S2")[: 1 + len(w_shape)]:
                if tok != wp[ax]:
                    out.append((f"weight_{ax}_{wp[ax]}_to_{tok}", edit(i, weight_placement={**wp, ax: tok})))
    return out


def contrastive_group(task: dict[str, Any], seed: int) -> dict[str, Any]:
    """Gold plus three failing completions: the family's own broken plan and two single-edit near-misses of other kinds and rewards."""
    spec = task["spec"]
    rng = random.Random(f"{seed}:{task['task_id']}")
    gold_text = task["gold_completion"]
    seen = {gold_text}
    cands: list[tuple[str, str, float]] = []
    for kind, plan in [("broken_plan", task["broken_plan"]), *single_op_mutations(task)]:
        text = render_trace_completion(spec, plan)
        if text in seen:
            continue
        seen.add(text)
        ver = verify_v2(text, task)
        if not ver["passed"] and not ver["failures"][0].startswith(SIMULATION_ERROR):
            cands.append((kind.split("_to_")[0] if kind.startswith("weight_") else kind, text, float(ver["reward"])))
    rng.shuffle(cands)
    chosen = [next(c for c in cands if c[0] == "broken_plan")]
    for pick in (min, max):
        pool = [c for c in cands if c not in chosen and c[0] not in {x[0] for x in chosen} and c[2] not in {x[2] for x in chosen}]
        if not pool:
            pool = [c for c in cands if c not in chosen]
        chosen.append(pick(pool, key=lambda c: c[2]))
    rewards = [1.0, *(round(c[2], 4) for c in chosen)]
    assert len(set(rewards)) == 4, f"{task['task_id']}: rewards do not separate: {rewards}"
    return {
        "task_id": task["task_id"],
        "family": task["family"],
        "prompt_hash": task["prompt_hash"],
        "prompt": task["prompt"],
        "completions": [[{"role": "assistant", "content": t}] for t in [gold_text, *(c[1] for c in chosen)]],
        "rewards": rewards,
        "sources": ["gold", *(f"neg:{c[0]}" for c in chosen)],
    }


def _stats(values: list[int]) -> dict[str, float]:
    return {"max": max(values), "median": statistics.median(values), "mean": round(statistics.mean(values), 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-sft", type=int, default=960)
    ap.add_argument("--n-grpo", type=int, default=320)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--heldout-per-family", type=int, default=30)
    ap.add_argument("--fresh-per-family", type=int, default=10)
    ap.add_argument("--tokenizer", type=Path, default=None, help="tokenizer.json of Inkling-2-Mini (downloaded when absent)")
    args = ap.parse_args()

    sft_cfg = yaml.safe_load(SFT_RECIPE.read_text(encoding="utf-8"))
    grpo_cfg = yaml.safe_load(GRPO_RECIPE.read_text(encoding="utf-8"))
    count = load_token_counter(args.tokenizer)

    v1 = {
        "sft": generate_train_tasks_v2(args.n_sft, seed=42, id_offset=0),
    }
    used = {t["spec_fingerprint"] for t in v1["sft"]}
    v1["grpo"] = generate_train_tasks_v2(args.n_grpo, seed=137, id_offset=1000, exclude_specs=used)
    used |= {t["spec_fingerprint"] for t in v1["grpo"]}
    v1["val"] = generate_train_tasks_v2(args.n_val, seed=777, id_offset=2000, exclude_specs=used)
    v1["heldout"] = generate_heldout_tasks(per_family=args.heldout_per_family, seed=1337)
    v1["fresh"] = generate_fresh_tasks(per_family=args.fresh_per_family, seed=999)

    splits = {name: [to_v2(t) for t in tasks] for name, tasks in v1.items()}
    for name, tasks in splits.items():
        for t in tasks:
            ver = verify_v2(t["gold_completion"], t)
            assert ver["passed"] and ver["tier"] == 5, f"gold trace failed on {t['task_id']}: {ver}"

    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for key in ("prompt_hash", "task_id", "spec_fingerprint"):
                inter = {t[key] for t in splits[a]} & {t[key] for t in splits[b]}
                assert not inter, f"{key} overlap between {a} and {b}: {len(inter)}"

    train_fams = {t["family"] for n in ("sft", "grpo", "val") for t in splits[n]}
    assert train_fams == set(TRAIN_FAMILIES_V2) and len(train_fams) >= 16, f"train families: {len(train_fams)}"
    train_topos = {topology(t) for n in ("sft", "grpo", "val") for t in splits[n]}
    eval_topos = {topology(t) for n in ("heldout", "fresh") for t in splits[n]}
    assert train_topos.isdisjoint(eval_topos), f"train graph topology shared with held-out/fresh: {train_topos & eval_topos}"

    groups = [contrastive_group(t, seed=137) for t in splits["grpo"]]

    # Zero truncation: every prompt fits max_prompt_length, every training row fits max_length, every completion fits its cap.
    prompt_tokens: dict[str, list[int]] = {}
    for name, tasks in splits.items():
        prompt_tokens[name] = [prompt_token_count(count, t["prompt"]) for t in tasks]
    comp_tokens = {
        "sft": [count(t["gold_completion"]) for t in splits["sft"]],
        "grpo": [count(c[0]["content"]) for g in groups for c in g["completions"]],
        "eval": [count(t["gold_completion"]) for n in ("val", "heldout", "fresh") for t in splits[n]],
    }
    max_prompt = max(max(v) for v in prompt_tokens.values())
    assert max_prompt < grpo_cfg["max_prompt_length"], f"prompt of {max_prompt} tokens reaches max_prompt_length {grpo_cfg['max_prompt_length']}"
    sft_rows = max(p + c for p, c in zip(prompt_tokens["sft"], comp_tokens["sft"]))
    assert sft_rows + 16 < sft_cfg["max_length"], f"SFT row of {sft_rows} tokens reaches max_length {sft_cfg['max_length']}"
    assert max(comp_tokens["grpo"]) < grpo_cfg["max_completion_length"], f"GRPO completion of {max(comp_tokens['grpo'])} tokens reaches the cap"
    assert max(comp_tokens["eval"]) < EVAL_MAX_TOKENS, f"gold trace of {max(comp_tokens['eval'])} tokens reaches eval max_tokens {EVAL_MAX_TOKENS}"
    old_all = [prompt_token_count(count, t["prompt"]) for tasks in v1.values() for t in tasks]
    new_all = [x for v in prompt_tokens.values() for x in v]
    tok_stats = {
        "prompt_tokens_v1": _stats(old_all),
        "prompt_tokens_v2": _stats(new_all),
        "prompt_tokens_v2_by_split": {k: _stats(v) for k, v in prompt_tokens.items()},
        "completion_tokens_v2": {k: _stats(v) for k, v in comp_tokens.items()},
        "max_prompt_length": grpo_cfg["max_prompt_length"],
        "max_completion_length": grpo_cfg["max_completion_length"],
        "sft_max_length": sft_cfg["max_length"],
        "eval_max_tokens": EVAL_MAX_TOKENS,
        "longest_sft_row_tokens": sft_rows,
    }

    sft_rows_out = [
        {"task_id": t["task_id"], "family": t["family"], "prompt_hash": t["prompt_hash"],
         "messages": t["prompt"] + [{"role": "assistant", "content": t["gold_completion"]}]}
        for t in splits["sft"]
    ]
    _write_jsonl(OUT_DIR / "sft_v2.jsonl", sft_rows_out)
    _write_jsonl(OUT_DIR / "offline_grpo_v2.jsonl", groups)
    _write_jsonl(OUT_DIR / "val_train_seed777_v2.jsonl", splits["val"])
    _write_jsonl(OUT_DIR / "eval_heldout_v2.jsonl", splits["heldout"])
    _write_jsonl(OUT_DIR / "eval_fresh_seed999_v2.jsonl", splits["fresh"])

    stats = {
        "n_sft": len(sft_rows_out),
        "n_grpo_groups": len(groups),
        "n_grpo_completions": 4 * len(groups),
        "n_val": len(splits["val"]),
        "n_heldout": len(splits["heldout"]),
        "n_fresh": len(splits["fresh"]),
        "train_families": len(train_fams),
        "train_topologies": len(train_topos),
        "heldout_fresh_topologies": len(eval_topos),
        "sft_rows_per_family": {f: sum(1 for r in sft_rows_out if r["family"] == f) for f in TRAIN_FAMILIES_V2},
        "grpo_reward_spread": {"min_negative": min(min(g["rewards"][1:]) for g in groups), "max_negative": max(max(g["rewards"][1:]) for g in groups)},
        "grpo_negative_kinds": len({s for g in groups for s in g["sources"][1:]}),
        "gold_pass_rate": 1.0,
        "tokens": tok_stats,
        "modal_spend_usd": 0.0,
    }
    (OUT_DIR / "build_stats_v2.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
