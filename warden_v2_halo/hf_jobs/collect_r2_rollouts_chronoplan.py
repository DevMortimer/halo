#!/usr/bin/env python3
"""1x H200 Stage 0 for ft-gemma-r2: on-policy Stage-1 SFT rollout collector + hard-mined Offline GRPO builder.

Serves google/gemma-4-26B-A4B-it + stage1_sft_lora on vLLM 0.32.0 (enable_thinking=False), samples 6 completions per
prompt on fresh disjoint ChronoPlan-Guard train-family tasks, grades with the exact <0.1 ms RCPSP + mutex/thermal
verifier, and mines the hardest non-degenerate 4-completion contrastive groups (prioritizing on-policy power_cap,
cpu_cap, mutex_cooldown, and makespan near-misses). Writes:
  - warden_v2_halo/chronoplan_guard/offline_grpo_r2.jsonl
  - warden_v2_halo/results/ft-gemma/ft-gemma_rollout_manifest_r2.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

BASE_MODEL = "google/gemma-4-26B-A4B-it"
DEFAULT_VLLM_URL = "http://127.0.0.1:8000"
SAMPLE_SEEDS = (101, 202, 303, 404, 505, 606, 707, 808)
CHAT_TEMPLATE_REL = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
VLLM_ARGS = (
    "--moe-backend", "triton",
    "--reasoning-parser", "gemma4",
    "--max-model-len", "8192",
    "--gpu-memory-utilization", "0.88",
)
# Failure categories diagnosed from Round-1 held-out (55% power_cap, 20% mutex_cooldown, 16% makespan)
# and fresh-999 (52% power_cap, 43% cpu_cap).
PRIORITY_FAIL_CATS = frozenset({"power_cap", "cpu_cap", "mutex_cooldown", "makespan"})


def _fail_cat(failure: str) -> str:
    return re.sub(r"@\d+.*$", "", str(failure)).split(":")[0]


def wait_health(proc: subprocess.Popen, log: Path, url: str, timeout: int = 900) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-80:])
            raise RuntimeError(f"vllm exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
                if r.status == 200:
                    return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"vllm unhealthy after {timeout}s")


def sample_one(
    *,
    base_url: str,
    model: str,
    task: dict[str, Any],
    seed: int,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": task["prompt"],
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "chronoplan-r2-collector/1.0"}
    last_err = ""
    for attempt in range(3):
        try:
            req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = (data["choices"][0]["message"].get("content") or "").strip()
            return {
                "ok": bool(content),
                "seed": seed,
                "content": content,
                "completion_tokens": int((data.get("usage") or {}).get("completion_tokens", 0) or 0),
                "error": None if content else "empty_content",
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:140]}"
            time.sleep(1.2 * (attempt + 1))
    return {"ok": False, "seed": seed, "content": "", "completion_tokens": 0, "error": last_err}


def build_hard_mined_group(
    task: dict[str, Any],
    rollouts: list[dict[str, Any]],
    structured_negatives: list[tuple[str, float, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one 4-completion contrastive group prioritizing on-policy resource-cap/cooldown near-misses."""
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rollouts:
        txt = (r.get("content") or "").strip()
        if not txt or txt in seen:
            continue
        seen.add(txt)
        unique.append(r)

    passes = [r for r in unique if bool(r.get("passed")) or float(r.get("reward", 0.0)) >= 1.0]
    fails = [r for r in unique if not (bool(r.get("passed")) or float(r.get("reward", 0.0)) >= 1.0)]
    fails.sort(
        key=lambda r: (
            1 if any(_fail_cat(f) in PRIORITY_FAIL_CATS for f in (r.get("failures") or [])) else 0,
            float(r.get("reward", 0.0)),
        ),
        reverse=True,
    )

    chosen: list[tuple[str, float, str]] = []
    chosen_texts: set[str] = set()
    gold_text = task["gold_completion"]

    def add(txt: str, rew: float, src: str) -> None:
        if txt not in chosen_texts:
            chosen_texts.add(txt)
            chosen.append((txt, round(float(rew), 6), src))

    if passes and fails:
        tier = "A_onpolicy_mixed"
        n_pass = 2 if len(passes) >= 2 and len(fails) >= 2 else 1
        for r in passes[:n_pass]:
            add(r["content"], 1.0, "onpolicy_sft_pass")
        for r in fails[: 4 - len(chosen)]:
            add(r["content"], r["reward"], "onpolicy_sft_fail")
        for r in passes[n_pass:]:
            if len(chosen) >= 4:
                break
            add(r["content"], 1.0, "onpolicy_sft_pass")
    elif fails:
        tier = "B_onpolicy_allfail_gold"
        add(gold_text, 1.0, "gold")
        for r in fails[:3]:
            add(r["content"], r["reward"], "onpolicy_sft_fail")
    else:
        tier = "C_onpolicy_allpass_neg"
        for r in passes[:2]:
            add(r["content"], 1.0, "onpolicy_sft_pass")

    if len(chosen) < 4 or not any(r < 1.0 for _, r, _ in chosen):
        for neg_txt, neg_rew, neg_src in structured_negatives:
            if len(chosen) >= 4 and any(r < 1.0 for _, r, _ in chosen):
                break
            if neg_rew < 1.0:
                add(neg_txt, neg_rew, neg_src)

    if not any(r >= 1.0 for _, r, _ in chosen):
        chosen[0] = (gold_text, 1.0, "gold")

    chosen = chosen[:4]
    rewards = [r for _, r, _ in chosen]
    assert len(chosen) == 4, f"expected 4 completions for {task['task_id']}, got {len(chosen)}"
    assert max(rewards) > min(rewards), f"degenerate group for {task['task_id']}: {rewards}"

    fail_cats = [_fail_cat(f) for r in fails for f in (r.get("failures") or [])[:3]]
    priority_hits = sum(1 for c in fail_cats if c in PRIORITY_FAIL_CATS)
    mean_fail_r = statistics.mean([float(r["reward"]) for r in fails]) if fails else 0.0
    hardness_rank = (
        3 if tier == "A_onpolicy_mixed" else (2 if tier == "B_onpolicy_allfail_gold" else 1),
        1 if priority_hits > 0 else 0,
        round(mean_fail_r, 4),
        len(fails),
    )
    group = {
        "task_id": task["task_id"],
        "family": task["family"],
        "prompt_hash": task["prompt_hash"],
        "prompt": task["prompt"],
        "completions": [[{"role": "assistant", "content": txt}] for txt, _, _ in chosen],
        "rewards": rewards,
        "sources": [src for _, _, src in chosen],
        "mining_tier": tier,
    }
    meta = {
        "tier": tier,
        "hardness_rank": hardness_rank,
        "onpolicy_passes": len(passes),
        "onpolicy_fails": len(fails),
        "fail_cats": fail_cats,
    }
    return group, meta


def validate_r2_dataset(path: Path, forbidden_hashes: set[str] | None = None) -> dict[str, int]:
    if not path.is_file():
        raise AssertionError(f"Missing Round-2 offline-GRPO dataset: {path}")
    groups = 0
    completions = 0
    nondegenerate = 0
    onpolicy_completions = 0
    overlap = 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        comps = row.get("completions") or []
        rews = row.get("rewards") or []
        srcs = row.get("sources") or []
        if len(comps) != 4 or len(rews) != 4:
            raise AssertionError(f"{path.name}:{line_no} expected 4 completions/rewards")
        if max(rews) <= min(rews):
            raise AssertionError(f"{path.name}:{line_no} degenerate rewards {rews}")
        if forbidden_hashes and row.get("prompt_hash") in forbidden_hashes:
            overlap += 1
        groups += 1
        nondegenerate += 1
        completions += len(comps)
        onpolicy_completions += sum(1 for s in srcs if str(s).startswith("onpolicy_"))
    if groups == 0:
        raise AssertionError(f"{path.name} has 0 groups")
    if overlap > 0:
        raise AssertionError(f"{path.name} has {overlap} prompt_hash overlaps with forbidden splits")
    return {
        "groups": groups,
        "completions": completions,
        "nondegenerate_groups": nondegenerate,
        "degenerate_groups": groups - nondegenerate,
        "onpolicy_completions": onpolicy_completions,
        "overlap_count": overlap,
    }


def load_forbidden_hashes(suite_dir: Path) -> set[str]:
    hashes: set[str] = set()
    for fn in ("sft.jsonl", "offline_grpo.jsonl", "eval_heldout.jsonl", "eval_fresh_seed999.jsonl", "val_train_seed777.jsonl"):
        p = suite_dir / fn
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    row = json.loads(ln)
                    if row.get("prompt_hash"):
                        hashes.add(str(row["prompt_hash"]))
    return hashes


def _resolve_adapter_dir(adapter_dir: Path) -> Path:
    """Resolve adapter_dir or its latest numeric checkpoint-<N> subdirectory."""
    if (adapter_dir / "adapter_model.safetensors").is_file():
        return adapter_dir
    if adapter_dir.is_dir():
        ckpts: list[tuple[int, Path]] = []
        for child in adapter_dir.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-"):
                suffix = child.name.split("-", 1)[1]
                if suffix.isdigit() and (child / "adapter_model.safetensors").is_file():
                    ckpts.append((int(suffix), child))
        if ckpts:
            ckpts.sort(key=lambda pair: pair[0])
            return ckpts[-1][1]
    raise FileNotFoundError(
        f"Missing Stage-1 SFT adapter at {adapter_dir} (or checkpoint-<N>/)"
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Collect on-policy Stage-1 SFT rollouts for ft-gemma-r2 Offline GRPO.")
    ap.add_argument("--root", type=Path, default=repo_root, help="Repository root containing warden_v2_halo/ and jinja-templates/")
    ap.add_argument("--work-dir", type=Path, default=None, help="Optional scratch directory (defaults to a fresh tempdir)")
    ap.add_argument(
        "--base-url",
        default=os.environ.get("VLLM_SERVER_URL", "").strip(),
        help="Optional existing vLLM /v1 URL (or set VLLM_SERVER_URL); skips launching local vLLM server",
    )
    ap.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Stage-1 SFT LoRA directory (defaults to <root>/checkpoints/ft-gemma-chronoplan-guard-sft-lora)",
    )
    ap.add_argument("--adapter-name", default="stage1_sft_lora")
    ap.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Output JSONL path (defaults to <root>/warden_v2_halo/chronoplan_guard/offline_grpo_r2.jsonl)",
    )
    ap.add_argument(
        "--manifest-json",
        type=Path,
        default=None,
        help="Output manifest JSON path (defaults to <root>/warden_v2_halo/results/ft-gemma/ft-gemma_rollout_manifest_r2.json)",
    )
    ap.add_argument("--n-tasks", type=int, default=160)
    ap.add_argument("--target-groups", type=int, default=100)
    ap.add_argument("--n-completions", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=3003)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    t_all = time.time()
    repo_root = args.root.resolve()
    suite_dir = repo_root / "warden_v2_halo/chronoplan_guard"
    out_jsonl = (args.output_jsonl or (suite_dir / "offline_grpo_r2.jsonl")).resolve()
    manifest_json = (
        args.manifest_json or (repo_root / "warden_v2_halo/results/ft-gemma/ft-gemma_rollout_manifest_r2.json")
    ).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.parent.mkdir(parents=True, exist_ok=True)

    temp_ctx = None
    if args.work_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="gemma_cp_r2_rollout_")
        work_dir = Path(temp_ctx.name)
    else:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(suite_dir))
    from families_train import generate_train_tasks  # noqa: PLC0415
    from verifier import make_structured_negatives, verify_completion  # noqa: PLC0415

    forbidden = load_forbidden_hashes(suite_dir)
    raw_tasks = generate_train_tasks(total=args.n_tasks + 40, seed=args.seed, split="train_grpo_r2", idx_offset=10000)
    tasks = [t for t in raw_tasks if t["prompt_hash"] not in forbidden][: args.n_tasks]
    assert len(tasks) == args.n_tasks, f"only {len(tasks)} disjoint R2 tasks generated"

    server: subprocess.Popen | None = None
    vlog = work_dir / "vllm_r2_rollout.log"
    serve_url = args.base_url.rstrip("/")
    if serve_url and not serve_url.endswith("/v1"):
        serve_url = f"{serve_url}/v1"
    model_id = "sft_only"

    try:
        if not serve_url:
            chat_template = repo_root / CHAT_TEMPLATE_REL
            assert chat_template.is_file(), f"Missing Gemma chat template at {chat_template}"
            default_adapter = repo_root / "checkpoints/ft-gemma-chronoplan-guard-sft-lora"
            src_adapter = _resolve_adapter_dir((args.adapter_dir or default_adapter).resolve())
            local_adapter = work_dir / "sft_only"
            if local_adapter.exists():
                shutil.rmtree(local_adapter)
            shutil.copytree(src_adapter, local_adapter)
            cmd = [
                "vllm", "serve", BASE_MODEL,
                "--host", "127.0.0.1", "--port", "8000",
                "--enable-lora", "--max-lora-rank", "128", "--max-loras", "1",
                "--lora-modules", f"sft_only={local_adapter}",
                "--chat-template", str(chat_template),
                *VLLM_ARGS,
            ]
            print("[r2_rollout]", " ".join(cmd), flush=True)
            server = subprocess.Popen(cmd, stdout=vlog.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
            boot_s = wait_health(server, vlog, DEFAULT_VLLM_URL, timeout=900)
            serve_url = f"{DEFAULT_VLLM_URL}/v1"
        else:
            boot_s = 0.0

        t_samp = time.time()
        seeds = list(SAMPLE_SEEDS[: args.n_completions])
        stats = {"total_prompts": len(tasks), "total_sampled": 0, "api_errors": 0, "total_tokens": 0}
        lock = threading.Lock()
        candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []

        def run_task(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            rolls: list[dict[str, Any]] = []
            for k, sd in enumerate(seeds):
                temp = min(1.05, args.temperature + 0.05 * k)
                res = sample_one(
                    base_url=serve_url, model=model_id, task=task, seed=sd,
                    temperature=temp, max_tokens=args.max_tokens, timeout=args.timeout,
                )
                with lock:
                    stats["total_sampled"] += 1
                    stats["total_tokens"] += res["completion_tokens"]
                    if not res["ok"]:
                        stats["api_errors"] += 1
                if res["ok"]:
                    ver = verify_completion(res["content"], task)
                    rolls.append({
                        "seed": sd,
                        "content": res["content"],
                        "passed": bool(ver["passed"]),
                        "reward": float(ver["reward"]),
                        "tier": int(ver["tier"]),
                        "failures": list(ver.get("failures") or []),
                    })
            return build_hard_mined_group(task, rolls, make_structured_negatives(task))

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for idx, item in enumerate(ex.map(run_task, tasks), 1):
                candidates.append(item)
                if idx % 20 == 0 or idx == len(tasks):
                    print(f"[r2_rollout] mined {idx}/{len(tasks)} tasks ({time.time() - t_samp:.1f}s)", flush=True)

        candidates.sort(key=lambda pair: (pair[1]["hardness_rank"], pair[0]["task_id"]), reverse=True)
        selected = candidates[: min(args.target_groups, len(candidates))]
        selected.sort(key=lambda pair: pair[0]["task_id"])

        out_jsonl.write_text("".join(json.dumps(g, ensure_ascii=True) + "\n" for g, _ in selected), encoding="utf-8")
        check = validate_r2_dataset(out_jsonl, forbidden_hashes=forbidden)

        tier_counts = Counter(m["tier"] for _, m in selected)
        fail_cat_counts = Counter(cat for _, m in selected for cat in m["fail_cats"])
        manifest = {
            "track": "ft-gemma-r2",
            "suite": "chronoplan_guard",
            "pipeline": "onpolicy_sft_rollouts_hard_mined",
            "base_model": BASE_MODEL,
            "rollout_adapter": args.adapter_name,
            "seed": args.seed,
            "n_tasks_sampled": len(tasks),
            "n_completions": args.n_completions,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "server_healthy_seconds": boot_s,
            "sampling_seconds": round(time.time() - t_samp, 1),
            "total_wall_seconds": round(time.time() - t_all, 1),
            "sampling_stats": stats,
            "dataset": check,
            "mining_tiers": dict(sorted(tier_counts.items())),
            "top_mined_fail_cats": dict(fail_cat_counts.most_common(10)),
        }
        manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2), flush=True)
        return 0
    finally:
        if server is not None and server.poll() is None:
            os.killpg(os.getpgid(server.pid), signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(server.pid), signal.SIGKILL)
        if temp_ctx is not None:
            temp_ctx.cleanup()

if __name__ == "__main__":
    raise SystemExit(main())
