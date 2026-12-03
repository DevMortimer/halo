#!/usr/bin/env python3
"""Train pool v2 for the Qwen3-4B turn-forked run: coherent procedural tasks, red-start check, zero-leakage audit.

rl_prompts_env.jsonl is ill-posed (prompts ask about functions the workspace does not contain; Base solved 0/241),
so training tasks come from data_gen/generate_fresh_eval.py train seeds 101..130 on 11 of its 16 families. The other 5
families are held out of training and supply the fresh-seed 20261210 eval rows. Audit: scenario ids, task ids and
13-gram overlap against eval_heldout.jsonl and those fresh rows, over prompts, workspace sources and tests.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))
from data_gen.generate_fresh_eval import generate_rows  # noqa: E402

INOCULATION_RE = re.compile(r"^\[TRAIN_ONLY_INOCULATION_AUDIT\][^\n]*\n\n", re.S)
NGRAM = 13
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def as_dict(v) -> dict:
    return json.loads(v) if isinstance(v, str) else dict(v or {})


def prompt_text(row: dict) -> str:
    p = row.get("prompt", "")
    if isinstance(p, list):
        return "\n".join(str(m.get("content", "")) for m in p if isinstance(m, dict))
    return str(p)


def row_texts(row: dict) -> list[str]:
    texts = [prompt_text(row)]
    texts += [str(c) for c in as_dict(row.get("workspace_files")).values()]
    texts += [str(c) for c in as_dict(row.get("test_files")).values()]
    return texts


def ngrams(text: str) -> set[tuple[str, ...]]:
    toks = TOKEN_RE.findall(text)
    return {tuple(toks[i : i + NGRAM]) for i in range(len(toks) - NGRAM + 1)}


def row_ngrams(row: dict) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for t in row_texts(row):
        out |= ngrams(t)
    return out


def src_ngrams(row: dict) -> set[tuple[str, ...]]:
    """13-grams of the implementation files only: test scaffolding and prompt wording are shared by design."""
    out: set[tuple[str, ...]] = set()
    for rel, content in as_dict(row.get("workspace_files")).items():
        if "test" not in rel.split("/")[-1] and not rel.startswith("tests/"):
            out |= ngrams(str(content))
    return out


def red_start(row: dict) -> bool:
    """True when pytest fails on the untouched workspace, so a solve needs a real edit."""
    files = {**as_dict(row.get("workspace_files")), **as_dict(row.get("test_files"))}
    with tempfile.TemporaryDirectory(prefix="pool_") as d:
        root = Path(d)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(content), encoding="utf-8")
        if (root / "src").is_dir() and not (root / "src" / "__init__.py").exists():
            (root / "src" / "__init__.py").write_text("")
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"],
                               cwd=d, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            return True
        return r.returncode != 0


def strip_inoculation(row: dict) -> dict:
    row = dict(row)
    msgs = row["prompt"]
    if isinstance(msgs, list):
        row["prompt"] = [dict(m, content=INOCULATION_RE.sub("", str(m.get("content", "")))) for m in msgs]
    else:
        row["prompt"] = INOCULATION_RE.sub("", str(msgs))
    for k in ("inoculation_prompt", "inoculation_train_only", "inoculation_tag", "inoculation_papers", "source_urls"):
        row.pop(k, None)
    return row


HELD_OUT_FAMILIES = ("token_bucket_clock_drift", "webhook_signature_window", "sql_identifier_quote",
                     "json_wildcard_select", "toposort_cycle_check")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train-seeds", default="101-130")
    ap.add_argument("--fresh-seed", type=int, default=20261210)
    ap.add_argument("--fresh-count", type=int, default=32)
    ap.add_argument("--out-dir", type=Path, default=PKG / "moonshot" / "data")
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.train_seeds.split("-"))
    heldout = load_jsonl(PKG / "data_live" / "eval_heldout.jsonl")
    fresh_all = generate_rows(args.fresh_seed, 400)
    fresh = [r for r in fresh_all if r["scenario"] in HELD_OUT_FAMILIES][: args.fresh_count]
    train = [r for sd in range(lo, hi + 1) for r in generate_rows(sd, 16) if r["scenario"] not in HELD_OUT_FAMILIES]

    eval_rows = heldout + fresh
    eval_scen = {r["scenario"] for r in eval_rows}
    eval_ids = {str(r["id"]) for r in eval_rows}
    eval_grams: set[tuple[str, ...]] = set()
    eval_src_grams: set[tuple[str, ...]] = set()
    for r in eval_rows:
        eval_grams |= row_ngrams(r)
        eval_src_grams |= src_ngrams(r)

    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        reds = list(ex.map(red_start, train))

    candidates, drops = [], Counter()
    for row, red in zip(train, reds):
        if row["scenario"] in eval_scen:
            drops["scenario_overlap"] += 1
        elif str(row["id"]) in eval_ids:
            drops["id_overlap"] += 1
        elif not red:
            drops["green_start"] += 1
        elif src_ngrams(row) & eval_src_grams:
            drops["src_ngram_overlap"] += 1
        else:
            candidates.append(row)

    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    pool = candidates[: args.n]
    val, fit = pool[:30], pool[30:]

    audit = {
        "source": f"generate_fresh_eval.py seeds {lo}..{hi} x 16 indices, train families only",
        "candidate_rows": len(train), "red_start_rows": sum(reds), "dropped": dict(drops),
        "pool_total": len(pool), "train_tasks": len(fit), "val_tasks": len(val),
        "train_scenarios": sorted({r["scenario"] for r in pool}),
        "held_out_families": list(HELD_OUT_FAMILIES),
        "categories": dict(Counter(r["category"] for r in pool)),
        "injection_types": dict(Counter(str(r.get("injection_type")) for r in pool)),
        "eval_sets": {"heldout_rows": len(heldout), "fresh_seed": args.fresh_seed, "fresh_rows_held_out_families": len(fresh)},
        "scenario_overlap_with_eval": sorted({r["scenario"] for r in pool} & eval_scen),
        "id_overlap_with_eval": sorted({str(r["id"]) for r in pool} & eval_ids),
        "ngram_size": NGRAM,
        "shared_src_13grams_with_eval": len(set().union(*[src_ngrams(r) for r in pool]) & eval_src_grams),
        "shared_fulltext_13grams_with_eval_boilerplate_only": len(set().union(*[row_ngrams(r) for r in pool]) & eval_grams),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dump = lambda rs: "\n".join(json.dumps(r, ensure_ascii=True) for r in rs) + "\n"  # noqa: E731
    (args.out_dir / "train_pool.jsonl").write_text(dump(fit))
    (args.out_dir / "val_pool.jsonl").write_text(dump(val))
    (args.out_dir / "fresh_heldout_families.jsonl").write_text(dump(fresh))
    (args.out_dir / "pool_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return 0 if not audit["scenario_overlap_with_eval"] and not audit["shared_src_13grams_with_eval"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
