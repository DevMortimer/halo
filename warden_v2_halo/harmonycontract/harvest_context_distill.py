#!/usr/bin/env python3
"""Harvest sft.jsonl by context distillation: openai/gpt-oss-20b writes its own analysis and final plan on train-family tasks.

While sampling, the user message carries a teacher hint naming the fields to repair. Each reply is kept only if its final JSON passes
verify_completion, its analysis is real working that never mentions the hint, and the Harmony row stays under 2,048 tokens. The saved row
is [system, the task's own unhinted user prompt, the model's assistant message with `thinking` and `content`] (Snell et al. 2022).

  uv run --offline --with jinja2 --with tokenizers python3 harvest_context_distill.py [--tasks 1296] [--per-family 44] [--max-usd 0.45]

Reads the key from one named variable of --env-file without printing it. Writes sft.jsonl and harvest_receipt.json next to this file.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_datasets import MAX_ROW_TOKENS, SEEDS, check_disjoint, generate, load_template, load_token_counter, render  # noqa: E402
from eval_harmonycontract import Client, load_env_var  # noqa: E402
from families import TRAIN  # noqa: E402
from generator import DIFFICULTY, EFFORT, fix_text  # noqa: E402
from verifier import verify_completion  # noqa: E402

MODEL, PROVIDER, TEMPERATURE, MAX_TOKENS = "openai/gpt-oss-20b", "DeepInfra", 0.7, 4096
ATTEMPTS = 2
MIN_THINKING_WORDS = 80
HINT_PREFIX = "Hint for this task only:"
HINT_TAIL = "Still recompute every value of every field from the rules and the request, and trust none of the candidate's values."
# Phrases of an analysis that talks about the hint, the user's remarks or the teacher; such a trace teaches the student to expect a hint it never gets.
HINT_TALK = re.compile(r"\b(hint|teacher|told|the user (?:says|said|notes|noted|states|stated|mentions|mentioned|indicates|hints)|as (?:noted|stated|mentioned)|the note)\b", re.I)
FILES = ("eval_heldout.jsonl", "eval_fresh_seed999.jsonl", "val_train_seed777.jsonl")


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def hinted(task: dict[str, Any]) -> list[dict[str, str]]:
    (old, new), = task["spec"]["aliases"].items()
    jobs = [c["job"] for c in task["spec"]["calls"]] if task["spec"]["ordered"] else []
    fix = fix_text(task["units"], task["spec"]["gold_args"], (old, new), jobs)
    sys_msg, user = task["prompt"]
    return [sys_msg, {"role": "user", "content": f"{user['content']}\n\n{HINT_PREFIX} {fix[len('Fix: '):]} {HINT_TAIL}"}]


def clean_reply(res: dict[str, Any], task: dict[str, Any]) -> str:
    """'' for a reply worth training on, else the reason it is not."""
    if res.get("api_error"):
        return "api_error"
    if res["finish_reason"] != "stop":
        return "not_stop"
    content, thinking = res["content"].strip(), res["reasoning"].strip()
    if not content.startswith('{'):
        return "not_bare_json"
    if not verify_completion(content, task)["passed"]:
        return "verify_fail"
    if len(thinking.split()) < MIN_THINKING_WORDS:
        return "thin_thinking"
    if HINT_TALK.search(thinking) or HINT_PREFIX in thinking or HINT_PREFIX in content:
        return "hint_talk"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", type=int, default=18 * 72, help="candidate train-family tasks, round-robin over the 18 families")
    ap.add_argument("--per-family", type=int, default=44, help="rows kept per family: 18 x 44 = 792")
    ap.add_argument("--max-usd", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[2] / ".env")
    ap.add_argument("--out", type=Path, default=HERE / "sft.jsonl")
    ap.add_argument("--receipt", type=Path, default=HERE / "harvest_receipt.json")
    args = ap.parse_args()

    load_env_var(args.env_file, "OPENROUTER_API_KEY")
    key = os.environ.get("OPENROUTER_API_KEY", "")
    assert key, "OPENROUTER_API_KEY is not set"
    frozen = {n: jsonl(HERE / n) for n in FILES}
    tasks = generate(TRAIN, "sft", args.tasks, DIFFICULTY)
    check_disjoint({"heldout": frozen[FILES[0]], "fresh": frozen[FILES[1]], "val": frozen[FILES[2]], "sft": tasks})
    tpl, count = load_template(), load_token_counter()
    client = Client("https://openrouter.ai/api/v1", MODEL, key, PROVIDER, EFFORT, MAX_TOKENS, TEMPERATURE, args.max_usd)

    lock = threading.Lock()
    kept: dict[str, int] = collections.Counter()
    why: collections.Counter[str] = collections.Counter()
    requests = [0]

    def harvest(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]] | None:
        index, task = item
        for attempt in range(ATTEMPTS):
            with lock:
                if kept[task["family"]] >= args.per_family:
                    return None
                requests[0] += 1
            res = client.ask(hinted(task), SEEDS["sft"] * 100_000 + index * 10 + attempt)
            problem = clean_reply(res, task)
            if not problem:
                messages = [*task["prompt"], {"role": "assistant", "content": res["content"].strip(), "thinking": res["reasoning"].strip()}]
                if count(render(tpl, messages)) >= MAX_ROW_TOKENS:
                    problem = "too_long"
            with lock:
                why[problem or "kept"] += 1
                if not problem:
                    kept[task["family"]] += 1
            if not problem:
                return index, {"task_id": task["task_id"], "family": task["family"], "prompt_hash": task["prompt_hash"], "messages": messages}
        return None

    with ThreadPoolExecutor(args.workers) as pool:
        got = sorted((r for r in pool.map(harvest, enumerate(tasks)) if r), key=lambda r: r[0])
    rows = [r for _, r in got]
    assert rows, "no row was kept"
    args.out.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8")

    words = [len(r["messages"][2]["thinking"].split()) for r in rows]
    tokens = [count(r["messages"][2]["thinking"]) for r in rows]
    row_tokens = [count(render(tpl, r["messages"])) for r in rows]
    receipt = {
        "method": "context distillation: hinted sampling, unhinted saved prompt", "model": MODEL, "provider_pin": PROVIDER, "quantization_pin": "bf16", "effort": EFFORT,
        "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "attempts_per_task": ATTEMPTS, "hint_prefix": HINT_PREFIX, "hint_tail": HINT_TAIL,
        "candidate_tasks": len(tasks), "requests": requests[0], "outcomes": dict(why.most_common()), "rows": len(rows),
        "per_family": {f.id: sum(r["family"] == f.id for r in rows) for f in TRAIN},
        "thinking_words": {"min": min(words), "median": statistics.median(words), "mean": round(statistics.mean(words), 1), "max": max(words)},
        "thinking_tokens": {"median": statistics.median(tokens), "mean": round(statistics.mean(tokens), 1), "max": max(tokens)},
        "row_tokens": {"median": statistics.median(row_tokens), "max": max(row_tokens)}, "sft_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "openrouter_usd": round(client.spent, 4), "modal_usd": 0.0,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("requests", "outcomes", "rows", "thinking_words", "thinking_tokens", "row_tokens", "openrouter_usd")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
