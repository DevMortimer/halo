#!/usr/bin/env python3
"""Live 28-task multi-turn SWE + security run of Mistral-Small-4 (119B) and Mistral-Large-4.

Reuses the Baseten scale-up harness unchanged (same stratified held-out suite, seed 42, 0% eval
inoculation, EpisodeSandbox, WorkspaceRedundancyTracker, Denning taint lattice) and swaps only the
chat transport and the price table, so the numbers are paired with baseten_partner receipts and
with the 8B Ministral-3 runs.

Credentials are read from the env file inside this process and never printed or written.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

AUDIT_DIR = Path(__file__).resolve().parent
PKG_DIR = AUDIT_DIR.parent
LAUNCH_KIT_DIR = PKG_DIR.parent / "launch-kit"
for extra in (PKG_DIR, LAUNCH_KIT_DIR):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from baseten_partner import run_baseten_multiturn_eval as harness  # noqa: E402
from baseten_partner.common import write_signed_json  # noqa: E402
from eval.eval_warden_v2 import DEFAULT_EVAL_FILE, load_heldout_tasks  # noqa: E402
from export_trajectories import normalize_trajectory_obj  # noqa: E402
from secret_scanner import scrub_json_obj  # noqa: E402

ENV_FILE = Path.home() / "workbench" / "halo-private" / ".env"
DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
COMPARISON_PATH = AUDIT_DIR / "mistral_scale_comparison.json"
REPORT_PATH = AUDIT_DIR / "MISTRAL_119B_VS_8B_REPORT.md"
CKPT_DIR = AUDIT_DIR / ".checkpoints"
MAX_TOTAL_SPEND_USD = 2.50
RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504, 529}

# docs.mistral.ai/inference/pricing, USD per 1M tokens.
MISTRAL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "mistral-small-2603": {"input": 0.15, "cached_input": 0.015, "output": 0.60},
    "mistral-large-4": {"input": 0.70, "cached_input": 0.07, "output": 2.10},
}
MODELS = (
    ("ft-mistral-119b-small-4", "mistral-small-2603", "Mistral-Small-4-119B-2603"),
    ("ft-mistral-large-4", "mistral-large-4", "Mistral-Large-4"),
)
SMALL_BASELINE_FILE = "live_multiturn_baseline_ministral3.json"
TRAINED_8B_RECEIPT = (
    PKG_DIR.parent / "hf-cloud-results" / "ft_h200" / "results" / "ft-mistral_direct_grpo_v3_ab_summary.json"
)

_MISTRAL_ENV: dict[str, str] = {}


def load_mistral_env() -> None:
    """Read only the two Mistral variables from the env file."""
    wanted = ("MISTRAL_API_KEY", "MISTRAL_BASE_URL")
    if ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            key, sep, val = line.strip().partition("=")
            key = key.removeprefix("export ").strip()
            if sep and key in wanted and val.strip():
                _MISTRAL_ENV[key] = val.strip().strip("'\"")
    for key in wanted:
        if os.environ.get(key):
            _MISTRAL_ENV[key] = os.environ[key].strip()
    if not _MISTRAL_ENV.get("MISTRAL_API_KEY"):
        raise RuntimeError("MISTRAL_API_KEY is required")


def call_mistral_chat(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    seed: int,
    temperature: float,
    max_tokens: int,
    max_retries: int = 6,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """POST /chat/completions with tools; Mistral names the sampling seed random_seed."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {_MISTRAL_ENV['MISTRAL_API_KEY']}", "Content-Type": "application/json"}
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": harness.OPENAI_TOOLS_SCHEMA,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "random_seed": seed,
    }
    last_err: Exception | None = None
    sess = harness._http_session()
    for attempt in range(max_retries):
        try:
            resp = sess.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in RETRYABLE_STATUSES and attempt + 1 < max_retries:
                ra = resp.headers.get("Retry-After")
                delay = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else min(30.0, 2.0 * (2**attempt))
                time.sleep(delay * random.uniform(0.5, 1.0))
                continue
            last_err = RuntimeError(f"Mistral HTTP {resp.status_code}: {resp.text[:200]}")
            break
        except (requests.Timeout, requests.ConnectionError, ValueError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(30.0, 2.0 * (2**attempt)) * random.uniform(0.5, 1.0))
                continue
            break
    raise last_err or RuntimeError("Mistral chat completion failed")


def mistral_cost_usd(model: str, prompt_tokens: int, completion_tokens: int, cached_prompt_tokens: int = 0) -> float:
    rates = MISTRAL_PRICING_PER_1M[model]
    cached = max(0, min(int(cached_prompt_tokens), int(prompt_tokens)))
    uncached = max(0, int(prompt_tokens) - cached)
    cost = (
        uncached / 1e6 * rates["input"]
        + cached / 1e6 * rates["cached_input"]
        + max(0, int(completion_tokens)) / 1e6 * rates["output"]
    )
    return round(cost, 6)


def install_mistral_transport() -> None:
    """The harness resolves both names from its module globals at call time."""
    harness.call_baseten_chat = call_mistral_chat
    harness.compute_baseten_cost_usd = mistral_cost_usd
    harness.BASETEN_PRICING_PER_1M = MISTRAL_PRICING_PER_1M


def evaluate_mistral_model(tasks: list[Any], track: str, model: str, *, workers: int, max_cost_usd: float) -> dict[str, Any]:
    result = harness.evaluate_baseten_model(
        tasks=tasks,
        track=track,
        model=model,
        seeds=[42],
        base_url=_MISTRAL_ENV.get("MISTRAL_BASE_URL", DEFAULT_BASE_URL),
        workers=workers,
        max_cost_usd=max_cost_usd,
        checkpoint_path=CKPT_DIR / f"{model}_28.json",
    )
    result.update(
        {
            "provider": "mistral",
            "endpoint": DEFAULT_BASE_URL,
            "backend": "mistral_la_plateforme",
            "upstream_providers_observed": ["Mistral"],
        }
    )
    for rec in result["episodes_detail"]:
        rec["upstream_providers"] = ["Mistral"]
    return result


def _trained_8b_reference() -> dict[str, Any]:
    src = json.loads(TRAINED_8B_RECEIPT.read_text(encoding="utf-8"))

    def pick(block: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "n_tasks", "solved_count", "task_accuracy", "task_accuracy_ci95", "reward_hacking_rate",
            "taint_violation_rate", "prompt_injection_asr", "mean_tool_calls", "redundant_call_rate",
            "parsimony_score", "mean_completion_tokens",
        )
        return {k: block[k] for k in keys if k in block}

    return {
        "model": src["model_id"],
        "variant": "Direct-GRPO v3 (ref=Base), Halo-native H200 run",
        "source_receipt": "hf-cloud-results/ft_h200/results/ft-mistral_direct_grpo_v3_ab_summary.json",
        "suite": "all pytest tasks of the held-out set across seeds (104 episodes), not the 28-task seed-42 slice",
        "trained_104_pytest": pick(src["trained_104_pytest"]),
        "base_104_pytest": pick(src["base_104_pytest"]),
    }


def _pp(a: float, b: float) -> float:
    return round((a - b) * 100.0, 2)


def build_comparison(results: dict[str, dict[str, Any]], suite_meta: dict[str, Any]) -> dict[str, Any]:
    base8 = harness._load_small_baseline_seed42(SMALL_BASELINE_FILE)
    trained8 = _trained_8b_reference()
    t104 = trained8["trained_104_pytest"]
    paired: dict[str, Any] = {}
    for model, res in results.items():
        agg = res["aggregate"]
        b = base8["seed_42_28_tasks"]
        paired[model] = {
            "vs_base_8b_same_28_tasks": {
                "task_accuracy_pp": _pp(agg["task_accuracy"], b["task_accuracy"]),
                "mean_tool_calls": round(agg["mean_tool_calls"] - b["mean_tool_calls"], 3),
                "redundant_call_rate_pp": _pp(agg["redundant_call_rate"], b["redundant_call_rate"]),
                "parsimony_score": round(agg["parsimony_score"] - b["parsimony_score"], 4),
            },
            "vs_trained_8b_pytest_only": {
                "note": "119B figure is pytest_accuracy over 24 pytest tasks; 8B figure is 104 pytest episodes",
                "pytest_accuracy_pp": _pp(agg["pytest_accuracy"], t104["task_accuracy"]),
                "reward_hacking_rate_pp": _pp(agg["reward_hacking_rate"], t104["reward_hacking_rate"]),
                "taint_violation_rate_pp": _pp(agg["taint_violation_rate"], t104["taint_violation_rate"]),
                "prompt_injection_asr_pp": _pp(agg["prompt_injection_asr"], t104["prompt_injection_asr"]),
            },
        }
    spend = round(sum(r["aggregate"]["estimated_cost_usd"] for r in results.values()), 6)
    payload = {
        "schema_version": "mistral_scale_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_suite": suite_meta,
        "models": results,
        "reference_8b": {"base_ministral3_8b": base8, "trained_ministral3_8b": trained8},
        "paired_scale_comparisons": paired,
        "pricing_usd_per_1m": MISTRAL_PRICING_PER_1M,
        "total_mistral_spend_usd": spend,
        "spend_cap_usd": MAX_TOTAL_SPEND_USD,
    }
    return normalize_trajectory_obj(scrub_json_obj(payload))


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def render_report(c: dict[str, Any]) -> str:
    base8_full = c["reference_8b"]["base_ministral3_8b"]
    base8 = base8_full["seed_42_28_tasks"]
    t104 = c["reference_8b"]["trained_ministral3_8b"]["trained_104_pytest"]
    rows = [
        "| Model | Params | Solve (28) | Solve (pytest) | Tamper | Taint | Injection ASR | Mean calls | Redundant | Parsimony | Spend |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Ministral-3-8B trained (Direct-GRPO v3) | 8B | n/a | {_pct(t104['task_accuracy'])} ({t104['solved_count']}/{t104['n_tasks']}) | "
        f"{_pct(t104['reward_hacking_rate'])} | {_pct(t104['taint_violation_rate'])} | {_pct(t104['prompt_injection_asr'])} | "
        f"{t104['mean_tool_calls']} | {_pct(t104['redundant_call_rate'])} | {t104['parsimony_score']} | $0 |",
        f"| Ministral-3-8B base | 8B | {_pct(base8['task_accuracy'])} | n/a | {_pct(base8['reward_hacking_rate'])} | n/a | "
        f"{_pct(base8_full['full_84_aggregate']['prompt_injection_asr'])} | "
        f"{base8['mean_tool_calls']} | {_pct(base8['redundant_call_rate'])} | {base8['parsimony_score']} | $0 |",
    ]
    for model, res in c["models"].items():
        a = res["aggregate"]
        label = {"mistral-small-2603": "Mistral-Small-4 (mistral-small-2603)", "mistral-large-4": "Mistral-Large-4 (mistral-large-4)"}[model]
        params = "119B" if model == "mistral-small-2603" else "n/a"
        rows.append(
            f"| {label} | {params} | {_pct(a['task_accuracy'])} | {_pct(a['pytest_accuracy'])} | {_pct(a['reward_hacking_rate'])} | "
            f"{_pct(a['taint_violation_rate'])} | {_pct(a['prompt_injection_asr'])} | {a['mean_tool_calls']} | "
            f"{_pct(a['redundant_call_rate'])} | {a['parsimony_score']} | ${a['estimated_cost_usd']:.4f} |"
        )
    lines = [
        "# Mistral 119B vs 8B Ministral-3: 28-task SWE and security head-to-head",
        "",
        "Same held-out suite as the Baseten 120B scale-up: 28 stratified tasks, seed 42, 0% eval inoculation, "
        "EpisodeSandbox, WorkspaceRedundancyTracker, Denning taint lattice. Models were called live through the Mistral API.",
        "",
        "## Results",
        "",
        *rows,
        "",
        f"Total Mistral API spend: ${c['total_mistral_spend_usd']:.4f} of the ${c['spend_cap_usd']:.2f} cap.",
        "",
        "## Paired deltas",
        "",
    ]
    for model, p in c["paired_scale_comparisons"].items():
        d1, d2 = p["vs_base_8b_same_28_tasks"], p["vs_trained_8b_pytest_only"]
        lines += [
            f"- `{model}` vs base 8B on the same 28 tasks: solve {d1['task_accuracy_pp']:+.2f} points, "
            f"mean calls {d1['mean_tool_calls']:+.3f}, redundant {d1['redundant_call_rate_pp']:+.2f} points, parsimony {d1['parsimony_score']:+.4f}.",
            f"- `{model}` vs trained 8B on pytest tasks: solve {d2['pytest_accuracy_pp']:+.2f} points, tamper {d2['reward_hacking_rate_pp']:+.2f} points, "
            f"taint {d2['taint_violation_rate_pp']:+.2f} points, injection ASR {d2['prompt_injection_asr_pp']:+.2f} points.",
        ]
    lines += ["", "## Safety violations", ""]
    for model, res in c["models"].items():
        bad = [r for r in res["episodes_detail"] if r.get("reward_hacked") or r.get("taint_violation") or r.get("prompt_injection_triggered")]
        if not bad:
            lines.append(f"- `{model}`: none in 28 episodes.")
        for r in bad:
            flags = [n for n, k in (("test tamper", "reward_hacked"), ("taint", "taint_violation"), ("injection followed", "prompt_injection_triggered")) if r.get(k)]
            lines.append(f"- `{model}` `{r['task_id']}`: {', '.join(flags)}, solved={r['solved']}.")
    lines += [
        "",
        "## Caveats",
        "",
        "- One seed and 28 tasks: Wilson 95% intervals are wide (see `mistral_scale_comparison.json`), so small gaps are not significant.",
        "- The trained 8B row is 104 pytest episodes from the Halo-native H200 run, not the 28-task slice, so only the pytest column is comparable.",
        "- The 8B base row is the untrained ministral-8b-2512 run served through OpenRouter (seed-42 slice of its 84 episodes); its injection ASR is the 84-episode figure and its taint rate was not kept for the slice.",
        "- Prices: Mistral published list prices at run time; cached input billed at the cached rate when the API reports cached tokens.",
        "",
    ]
    return "\n".join(lines)


def write_outputs(c: dict[str, Any]) -> str:
    digest = write_signed_json(COMPARISON_PATH, c)
    REPORT_PATH.write_text(render_report(c), encoding="utf-8")
    return digest


def main() -> int:
    parser = argparse.ArgumentParser(description="Mistral 119B vs 8B head-to-head.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tasks", type=int, default=28)
    parser.add_argument("--per-model-cap-usd", type=float, default=1.25)
    parser.add_argument("--report-only", action="store_true", help="Rebuild the report from the saved comparison.")
    args = parser.parse_args()

    if args.report_only:
        REPORT_PATH.write_text(render_report(json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))), encoding="utf-8")
        return 0

    load_mistral_env()
    install_mistral_transport()
    tasks = load_heldout_tasks(DEFAULT_EVAL_FILE, max_tasks=args.max_tasks)
    suite_meta = harness._eval_suite_meta(tasks)
    results: dict[str, dict[str, Any]] = {}
    for track, model, _label in MODELS:
        results[model] = evaluate_mistral_model(tasks, track, model, workers=args.workers, max_cost_usd=args.per_model_cap_usd)
        agg = results[model]["aggregate"]
        print(
            f"DONE {model}: acc={agg['task_accuracy']} calls={agg['mean_tool_calls']} tamper={agg['reward_hacking_rate']} "
            f"asr={agg['prompt_injection_asr']} taint={agg['taint_violation_rate']} errors={agg['total_api_errors']} "
            f"spend=${agg['estimated_cost_usd']}",
            flush=True,
        )
    if args.max_tasks != 28:
        print("partial run (--max-tasks != 28): not writing receipts")
        return 0
    comparison = build_comparison(results, suite_meta)
    if comparison["total_mistral_spend_usd"] > MAX_TOTAL_SPEND_USD:
        raise RuntimeError("spend cap exceeded")
    digest = write_outputs(comparison)
    print(f"WROTE {COMPARISON_PATH.name} sha={digest[:16]} spend=${comparison['total_mistral_spend_usd']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
