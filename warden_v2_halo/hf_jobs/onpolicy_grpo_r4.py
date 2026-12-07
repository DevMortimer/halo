#!/usr/bin/env python3
"""On-policy Stage-2 harvest for ft-mistral-r4: the Stage-1 SFT adapter's own rollouts become the GRPO contrast groups.

r2's Stage 2 trained synthetic negatives only (0% on-policy). Here, per unseen train prompt, K=4 rollouts at temperature 0.7 are
sampled from the Stage-1 adapter served by vLLM on the training GPU, and every rollout is graded by the sqlite3 verifier.
A group holds GROUP_SIZE distinct answers: the verified gold (plus one of the adapter's own wins when it has one) beside the
adapter's REAL failures, closest misses first; slots real failures cannot fill take the task's hardest fault mutants. A prompt
the adapter solved K times has no failure to learn from and makes no group.

Training box:  python3 onpolicy_grpo_r4.py --adapter-dir <stage1 adapter> --tasks grpo_prompts_r4.jsonl --out grpo_r4_groups.jsonl --work-dir <dir>
Rehearsal:     python3 onpolicy_grpo_r4.py --fallback-groups offline_grpo_r4.jsonl --tasks grpo_prompts_r4.jsonl --out grpo_r4_groups.jsonl
               (no GPU: validates the deterministic groups and copies them; the groups are synthetic, never a scored run)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "sqlite_guard", HERE.parent / "ft_mistral_breakout"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from r4_groups import GROUP_SIZE, make_group, validate_group, verified_negatives  # noqa: E402
from verifier import verify_migration  # noqa: E402

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VLLM_URL = "http://127.0.0.1:8000"
VLLM_ARGS = ["--max-model-len", "8192", "--gpu-memory-utilization", "0.85"]
ADAPTER_NAME = "stage1_sft"
K_SAMPLES = 4
TEMPERATURE = 0.7
MAX_TOKENS = 2048
MAX_COMPLETION_CHARS = 5600  # the recipe trains completions up to 2048 tokens at about 2.7 characters per token on this SQL
MIN_GROUPS = 16  # fewer on-policy groups than this and Stage 2 is skipped: the Stage-1 adapter ships alone
SOURCES = ("gold", "onpolicy_winner", "onpolicy_failure")
Verify = Callable[[dict[str, Any], str], Any]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows), encoding="utf-8")


def failure_tag(reasons: list[str]) -> str:
    """The first verifier failure of a rollout reduced to the mistake class."""
    if not reasons:
        return "other"
    first = reasons[0]
    if first == "no_sql_extracted":
        return "no_sql"
    m = re.match(r"(?:vis|hid):(exec_error|backfill_mismatch|backfill_query_err|missing_table|missing_cols|integrity_check_failed|foreign_key_check_failed|unclosed_transaction|valid_probe_\d+_err|valid_probe_\d+_check_fail|valid_probe_\d+_fk_fail|adv_probe_\d+_not_rejected|adv_probe_\d+_wrong_err|adv_probe_\d+_mutated_state)", first)
    if not m:
        return "other"
    return re.sub(r"_\d+", "", m.group(1))


def build_group(task: dict[str, Any], samples: list[str | None], verify: Verify = verify_migration) -> tuple[dict[str, Any] | None, Counter]:
    """(group or None, tags of the distinct real failures seen). None when no rollout failed or four distinct answers cannot be formed."""
    gold = task["gold_completion"].strip()
    wins: list[str] = []
    misses: dict[str, tuple[float, str]] = {}
    for raw in samples:
        text = (raw or "").strip()
        if not text or text == gold or len(text) > MAX_COMPLETION_CHARS:
            continue
        res = verify(task, text)
        if res.passed:
            if text not in wins:
                wins.append(text)
        else:
            misses.setdefault(text, (float(res.reward), failure_tag(res.failure_reasons)))
    tags = Counter(tag for _, tag in misses.values())
    if not misses:
        return None, tags
    picked: list[tuple[str, float, str]] = [(gold, 1.0, "gold")]
    if wins:
        picked.append((wins[0], 1.0, "onpolicy_winner"))
    real = sorted(misses, key=lambda t: (-misses[t][0], len(t), t))  # the closest misses first: the hardest contrast
    picked += [(t, misses[t][0], "onpolicy_failure") for t in real[: GROUP_SIZE - len(picked)]]
    if len(picked) < GROUP_SIZE:
        have = {p[0] for p in picked}
        for text, reward, src in verified_negatives(task, verify):
            if text not in have:
                picked.append((text, reward, f"hard_{src}"))
                have.add(text)
            if len(picked) == GROUP_SIZE:
                break
    if len(picked) < GROUP_SIZE:
        return None, tags
    return make_group(task, picked), tags


def harvest(tasks: list[dict[str, Any]], sample: Callable[[list[dict[str, str]], float, int], str | None], *, k: int = K_SAMPLES, temperature: float = TEMPERATURE, workers: int = 32, verify: Verify = verify_migration) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """k rollouts per task through `sample(messages, temperature, seed)`; returns the groups and the receipt body."""

    def one(job: tuple[int, int]) -> tuple[int, str | None]:
        ti, j = job
        return ti, sample(tasks[ti]["prompt"], temperature, 1000 * (ti + 1) + j)

    drawn: dict[int, list[str | None]] = {i: [] for i in range(len(tasks))}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for ti, text in pool.map(one, [(i, j) for i in range(len(tasks)) for j in range(k)]):
            drawn[ti].append(text)
    groups, tags, solved, per_family, passes, total = [], Counter(), 0, Counter(), 0, 0
    for i, task in enumerate(tasks):
        verdicts = [bool(t) and verify(task, t.strip()).passed for t in drawn[i]]
        passes += sum(verdicts)
        total += sum(1 for t in drawn[i] if t)
        solved += len(verdicts) == k and all(verdicts)
        group, t = build_group(task, drawn[i], verify)
        tags.update(t)
        if group:
            groups.append(group)
            per_family[task["family"]] += 1
    return groups, {
        "tasks": len(tasks),
        "k": k,
        "temperature": temperature,
        "samples": total,
        "empty_samples": k * len(tasks) - total,
        "sample_pass_rate": round(passes / max(1, total), 4),
        "tasks_solved_all_k": solved,
        "groups": len(groups),
        "groups_per_family": dict(sorted(per_family.items())),
        "failure_tags": dict(sorted(tags.items())),
        "group_sources": dict(sorted(Counter(s for g in groups for s in g["sources"]).items())),
        "real_failure_completions": sum(1 for g in groups for s in g["sources"] if s == "onpolicy_failure"),
    }


def validate_groups(groups_path: Path, tasks_path: Path, forbidden_hashes: set[str] = frozenset(), verify: Verify = verify_migration) -> dict[str, Any]:
    """Re-prove every group before training: its prompt is a GRPO task outside the forbidden hashes (SFT, held-out, fresh)
    and every reward is the verifier's. Returns the receipt block."""
    by_id = {t["task_id"]: t for t in read_jsonl(tasks_path)}
    rows = read_jsonl(groups_path)
    assert rows, f"{groups_path.name} has no groups"
    counts: Counter = Counter()
    for row in rows:
        task = by_id.get(row["task_id"])
        assert task is not None, f"{row['task_id']}: not a GRPO prompt"
        assert row["prompt_hash"] not in forbidden_hashes, f"{row['task_id']}: prompt overlaps a frozen split or the SFT corpus"
        validate_group(row, task, verify)
        counts.update(f"source_{s.split('_')[0] if s.startswith('hard_') else s}" for s in row["sources"])
    return {"groups": len(rows), "distinct_prompts": len({r["prompt_hash"] for r in rows}), "degenerate_groups": 0, "reward_mismatches": 0, "strict_fail_positive_advantage_count": 0, **dict(sorted(counts.items()))}


class VllmSampler:
    """One chat completion per call against the local vLLM server; None after two failed tries or a cut-off answer."""

    def __init__(self, base_url: str, model: str, max_tokens: int, timeout: int) -> None:
        self.url, self.model, self.max_tokens, self.timeout = f"{base_url.rstrip('/')}/chat/completions", model, max_tokens, timeout
        self.lock = threading.Lock()
        self.stats: Counter = Counter()

    def __call__(self, messages: list[dict[str, str]], temperature: float, seed: int) -> str | None:
        body = json.dumps({"model": self.model, "messages": messages, "temperature": temperature, "top_p": 0.95, "max_tokens": self.max_tokens, "seed": seed}).encode("utf-8")
        for attempt in range(2):
            try:
                req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                with self.lock:
                    self.stats.update(requests=1, completion_tokens=int((data.get("usage") or {}).get("completion_tokens", 0) or 0), cut_off=choice.get("finish_reason") == "length", empty=not content)
                return content if content and choice.get("finish_reason") != "length" else None
            except Exception:  # noqa: BLE001 - a failed request is counted and the prompt has one rollout fewer
                time.sleep(1.5 * (attempt + 1))
        with self.lock:
            self.stats.update(api_errors=1)
        return None


def wait_health(proc: subprocess.Popen, log: Path, timeout: int = 900) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-60:])
            raise RuntimeError(f"vllm exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"{VLLM_URL}/health", timeout=5) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(2)
    raise TimeoutError(f"vllm unhealthy after {timeout}s")


def serve_adapter(adapter_dir: Path, log: Path) -> tuple[subprocess.Popen, str]:
    cmd = ["vllm", "serve", BASE_MODEL, "--host", "127.0.0.1", "--port", "8000", "--enable-lora", "--max-lora-rank", "128", "--max-loras", "1", "--lora-modules", f"{ADAPTER_NAME}={adapter_dir}", *VLLM_ARGS]
    print("[ft-mistral-r4 onpolicy]", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True), " ".join(cmd)


def stop_server(server: subprocess.Popen | None) -> None:
    if server is not None and server.poll() is None:
        os.killpg(os.getpgid(server.pid), signal.SIGTERM)
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(server.pid), signal.SIGKILL)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sample the Stage-1 adapter on the GRPO prompts and write verified contrast groups.")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--fallback-groups", type=Path, default=None, help="Rehearsal: validate and copy the deterministic groups instead of serving the adapter.")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/sg_r4_onpolicy"))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    args = ap.parse_args(argv)
    if (args.adapter_dir is None) == (args.fallback_groups is None):
        ap.error("pass exactly one of --adapter-dir or --fallback-groups")

    started = time.time()
    receipt_path = args.receipt or args.out.with_name("onpolicy_receipt_r4.json")
    if args.fallback_groups is not None:
        block = validate_groups(args.fallback_groups, args.tasks)
        shutil.copyfile(args.fallback_groups, args.out)
        receipt = {"round": "r4", "stage": "onpolicy_harvest", "mode": "deterministic_fallback", "on_policy": False, "wall_seconds": round(time.time() - started, 1), "groups": block["groups"], "validation": block, "usd_modal": 0.0}
    else:
        tasks = read_jsonl(args.tasks)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        served = args.work_dir / ADAPTER_NAME
        shutil.copytree(args.adapter_dir, served, dirs_exist_ok=True)
        log = args.work_dir / "vllm_onpolicy_r4.log"
        server, command = serve_adapter(served, log)
        try:
            healthy_s = wait_health(server, log)
            sampler = VllmSampler(f"{VLLM_URL}/v1", ADAPTER_NAME, args.max_tokens, 600)
            groups, body = harvest(tasks, sampler, workers=args.workers)
        finally:
            stop_server(server)
        write_jsonl(args.out, groups)
        block = validate_groups(args.out, args.tasks) if groups else {"groups": 0}
        receipt = {"round": "r4", "stage": "onpolicy_harvest", "mode": "vllm_rollouts", "on_policy": True, "serve_command": command, "server_healthy_seconds": healthy_s, "wall_seconds": round(time.time() - started, 1), "sampler": dict(sampler.stats), "validation": block, "usd_modal": 0.0, **body}
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0  # fewer than MIN_GROUPS groups is not a failure: the train script reads the receipt and ships the Stage-1 adapter alone


if __name__ == "__main__":
    raise SystemExit(main())
