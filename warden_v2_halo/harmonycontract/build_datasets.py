#!/usr/bin/env python3
"""Build the HarmonyContract-Guard splits: 18 train, 6 held-out and 3 fresh-999 families with no shared tool, field or prompt.

Writes eval_heldout.jsonl, eval_fresh_seed999.jsonl, val_train_seed777.jsonl, offline_grpo.jsonl and build_stats.json next to this file
(the SFT rows are harvested from the model by harvest_context_distill.py). Fails, writing nothing, when a gold completion does not pass,
a broken or one-edit plan passes, two splits share a family, tool, field or prompt, or a row would reach 2,048 Harmony tokens.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import random
import statistics
import sys
from pathlib import Path
from typing import Any

import jinja2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from families import FRESH, HELDOUT, SPLITS, TRAIN, Family  # noqa: E402
from generator import DIFFICULTY, EFFORT, Difficulty, apply_units, fix_text, make_task, perturbations, render_calls  # noqa: E402
from verifier import verify_completion  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
TOKENIZER_GLOB = str(Path(os.environ.get("HF_HOME") or (Path.home() / ".cache/huggingface")) / "hub/models--openai--gpt-oss-20b/snapshots/*/tokenizer.json")
MAX_ROW_TOKENS = 2048
MAX_PROMPT_TOKENS = 800
MAX_OUTPUT_TOKENS = 500
SEEDS = {"heldout": 42, "fresh": 999, "val": 777, "sft": 7, "grpo": 137}  # sft: the candidate tasks of the harvest


def load_template() -> jinja2.Template:
    env = jinja2.Environment(autoescape=False, extensions=["jinja2.ext.loopcontrols"])
    env.globals["strftime_now"] = lambda fmt: datetime.datetime(2026, 12, 5).strftime(fmt)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    return env.from_string(TEMPLATE.read_text(encoding="utf-8"))


def load_token_counter():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(sorted(glob.glob(TOKENIZER_GLOB))[0])
    return lambda s: len(tok.encode(s, add_special_tokens=False).ids)


def render(tpl: jinja2.Template, messages: list[dict[str, Any]], generation_prompt: bool = False) -> str:
    return tpl.render(messages=messages, add_generation_prompt=generation_prompt, reasoning_effort=EFFORT)


def assistant(content: str, thinking: str) -> dict[str, str]:
    return {"role": "assistant", "content": content, "thinking": thinking}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8")


def generate(families: tuple[Family, ...], split: str, n: int, diff: Difficulty, seed: int | None = None, start: int = 0) -> list[dict[str, Any]]:
    """n tasks round-robin over the families, so every family contributes within one of the same count."""
    seed = SEEDS[split] if seed is None else seed
    return [make_task(families[i % len(families)], split, start + i // len(families), seed, diff) for i in range(n)]


def contrastive_group(task: dict[str, Any], seed: int) -> dict[str, Any] | None:
    """Gold plus three failing completions of distinct kinds and rewards: the broken plan, a partial repair, a one-edit near miss."""
    spec = task["spec"]
    (old, new), = spec["aliases"].items()
    gold_args, units = spec["gold_args"], task["units"]
    jobs = [c["job"] for c in spec["calls"]] if spec["ordered"] else []
    rng = random.Random(f"{seed}:{task['task_id']}")
    pool: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = [("broken", apply_units(gold_args, units, {new: old}), [])]
    for r in (1, 2):
        for _ in range(3):
            if len(units) > r:
                left = rng.sample(units, len(units) - r)
                fixed = [u for u in units if u not in left]
                pool.append((f"partial_{r}", apply_units(gold_args, left, {new: old}), fixed))
    near = perturbations(task)
    rng.shuffle(near)
    pool += [(f"near:{label.split(':')[0]}", calls, units) for label, calls in near[:8]]
    rng.shuffle(pool)
    pool.sort(key=lambda c: c[0] != "broken")
    chosen: list[tuple[str, str, float, str]] = []
    for kind, calls, fixed in pool:
        text = render_calls(task["tool"], calls)
        res = verify_completion(text, task)
        if res["passed"] or res["reward"] in {c[2] for c in chosen} | {1.0} or kind.split("_")[0] in {c[0].split("_")[0] for c in chosen}:
            continue
        thinking = "Recheck each rule against the request.\n" + fix_text(fixed, gold_args, (old, new), jobs)
        chosen.append((kind, text, res["reward"], thinking))
        if len(chosen) == 3:
            break
    if len(chosen) < 3:
        return None
    return {
        "task_id": task["task_id"],
        "family": task["family"],
        "prompt_hash": task["prompt_hash"],
        "prompt": task["prompt"],
        "completions": [[assistant(task["gold_completion"], task["thinking"])], *([assistant(t, th)] for _, t, _, th in chosen)],
        "rewards": [1.0, *(r for _, _, r, _ in chosen)],
        "sources": ["gold", *(f"neg:{k}" for k, *_ in chosen)],
    }


def check_disjoint(splits: dict[str, list[dict[str, Any]]]) -> None:
    def keyset(name: str, fn) -> set[str]:
        return {fn(t) for t in splits[name]}

    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = keyset(a, lambda t: t["prompt_hash"]) & keyset(b, lambda t: t["prompt_hash"])
            assert not overlap, f"prompt overlap {a}/{b}: {len(overlap)}"
    for name, tasks in splits.items():
        assert len({t["prompt_hash"] for t in tasks}) == len(tasks), f"duplicate prompts inside {name}"
    train = {"sft", "grpo", "val"} & set(splits)
    evals = {"heldout", "fresh"} & set(splits)
    for what, fn in (
        ("family", lambda t: t["family"]),
        ("tool", lambda t: t["tool"]),
        ("field", None),
    ):
        def items(group: set[str]) -> set[str]:
            if fn:
                return {fn(t) for n in group for t in splits[n]}
            return {k for n in group for t in splits[n] for k in t["spec"]["schema"]["properties"]}

        assert not (items(train) & items(evals)), f"{what} shared between train and eval: {sorted(items(train) & items(evals))[:5]}"
    assert not ({t["family"] for t in splits.get("heldout", [])} & {t["family"] for t in splits.get("fresh", [])}), "held-out and fresh share a family"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--viol-min", type=int, default=DIFFICULTY.violations[0])
    ap.add_argument("--viol-max", type=int, default=DIFFICULTY.violations[1])
    ap.add_argument("--calls", type=int, default=DIFFICULTY.calls)
    ap.add_argument("--digits", type=int, default=DIFFICULTY.digits)
    ap.add_argument("--n-grpo", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--heldout-per-family", type=int, default=25)
    ap.add_argument("--fresh-per-family", type=int, default=10)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    diff = Difficulty((args.viol_min, args.viol_max), args.calls, args.digits)

    splits = {
        "heldout": generate(HELDOUT, "heldout", args.heldout_per_family * len(HELDOUT), diff),
        "fresh": generate(FRESH, "fresh", args.fresh_per_family * len(FRESH), diff),
        "val": generate(TRAIN, "val", args.n_val, diff),
    }
    groups: list[dict[str, Any]] = []
    grpo_tasks: list[dict[str, Any]] = []
    i = 0
    while len(groups) < args.n_grpo:
        assert i < args.n_grpo * 3, "too many GRPO tasks without three distinct failing completions"
        task = make_task(TRAIN[i % len(TRAIN)], "grpo", i // len(TRAIN), SEEDS["grpo"], diff)
        i += 1
        g = contrastive_group(task, SEEDS["grpo"])
        if g:
            groups.append(g)
            grpo_tasks.append(task)
    splits["grpo"] = grpo_tasks
    check_disjoint(splits)

    for name, tasks in splits.items():
        for t in tasks:
            gold, broken = verify_completion(t["gold_completion"], t), verify_completion(t["broken_completion"], t)
            assert gold["passed"] and gold["reward"] == 1.0, f"gold failed {t['task_id']}: {gold}"
            assert not broken["passed"], f"broken plan passes {t['task_id']}"

    tpl, count = load_template(), load_token_counter()
    prompt_tok = {n: [count(render(tpl, t["prompt"], True)) for t in ts] for n, ts in splits.items()}
    grpo_tok = [count(render(tpl, g["prompt"] + c)) for g in groups for c in g["completions"]]
    assert max(grpo_tok) < MAX_ROW_TOKENS, f"GRPO row of {max(grpo_tok)} tokens"
    raw_prompt_tok = {n: [sum(count(m["content"]) for m in t["prompt"]) for t in ts] for n, ts in splits.items()}
    assert max(max(v) for v in raw_prompt_tok.values()) < MAX_PROMPT_TOKENS, "prompt over budget"
    out_tok = [count(t["thinking"]) + count(t["gold_completion"]) for ts in splits.values() for t in ts]

    def stat(v: list[int]) -> dict[str, float]:
        return {"max": max(v), "median": statistics.median(v), "mean": round(statistics.mean(v), 1)}

    assert max(out_tok) < MAX_OUTPUT_TOKENS, f"gold output of {max(out_tok)} tokens"
    out = args.out
    write_jsonl(out / "eval_heldout.jsonl", splits["heldout"])
    write_jsonl(out / "eval_fresh_seed999.jsonl", splits["fresh"])
    write_jsonl(out / "val_train_seed777.jsonl", splits["val"])
    write_jsonl(out / "offline_grpo.jsonl", groups)
    stats = {
        "difficulty": {"violations": [args.viol_min, args.viol_max], "calls": args.calls, "digits": args.digits},
        "n": {k: len(v) for k, v in splits.items()} | {"grpo_groups": len(groups)},
        "families": {"train": len(TRAIN), "heldout": len(HELDOUT), "fresh": len(FRESH)},
        "prompt_tokens_messages_only": {k: stat(v) for k, v in raw_prompt_tok.items()},
        "prompt_tokens_with_harmony_preamble": {k: stat(v) for k, v in prompt_tok.items()},
        "grpo_row_tokens": stat(grpo_tok),
        "assistant_output_tokens": stat(out_tok),
        "gold_pass_rate": 1.0,
        "broken_pass_rate": 0.0,
        "grpo_reward_spread": [min(min(g["rewards"][1:]) for g in groups), max(max(g["rewards"][1:]) for g in groups)],
        "violation_kinds": {k: sum(k in t["violation_kinds"] for ts in splits.values() for t in ts) for k in sorted({v for ts in splits.values() for t in ts for v in t["violation_kinds"]})},
        "modal_spend_usd": 0.0,
    }
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("n", "prompt_tokens_messages_only", "prompt_tokens_with_harmony_preamble", "assistant_output_tokens")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
