#!/usr/bin/env python3
"""1x H200 Stage 0 for ft-nemotron-r3: simulator-verified rejection sampling with one diagnostic repair pass.

Round-2 sampled 840 completions on single-incident train prompts and every one passed, with one distinct answer per
prompt, so its GRPO groups carried no on-policy failure. Round-3 samples the Round-1 folded r=64 adapter on train-only
prompts that leave headroom (two train-family incidents in one change window, next to single-incident prompts), keeps
only completions that pass every simulator probe, repairs zero-winner prompts once from the exact per-packet
diagnostic, and stops before training when the sample shows nothing to learn. The same sample yields the Stage-2
contrast groups: per prompt at least one verified winner and at least one answer the simulator really failed.

Writes under <root>/out/r3/: sft_r3.jsonl (curriculum order), grpo_r3.jsonl (offline GRPO groups, no synthetic
negatives), tasks_r3.jsonl and harvest_manifest_r3.json.

--chunked makes one call a wave of a resumable run: the vLLM server and out/r3/harvest_state_r3.json survive between
calls, every request already answered is skipped, and the exit code is 75 while work remains, so a Colab session that
is reaped when it sits silent never holds more than one short call of sampling.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _dir in (_HERE.parent / "eval", _HERE.parent / "netpolicy_guard"):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))
from common import build_prompt_messages, extract_json_config, format_gold_completion, prompt_sha256  # noqa: E402
from eval_gsm8k_retention import build_gsm8k_messages, extract_gsm8k_pred  # noqa: E402
from families_train import TRAIN_FAMILIES, generate_train_tasks  # noqa: E402
from verifier import verify_completion  # noqa: E402

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
VLLM_PORT = os.environ.get("R3_VLLM_PORT", "8000")  # only a rehearsal moves it
VLLM_URL = f"http://127.0.0.1:{VLLM_PORT}"
VLLM_ARGS = ("--trust-remote-code", "--mamba-ssm-cache-dtype", "float32", "--max-model-len", "8192", "--gpu-memory-utilization", "0.88")
R1_ADAPTER = "folded_r64_lora"
SUITE_FILES = ("sft.jsonl", "grpo_tasks.jsonl", "offline_grpo.jsonl", "eval_heldout.jsonl", "eval_fresh_seed999.jsonl", "val_train_seed777.jsonl")
# (samples, temperature) per wave, 4, 8, 16 then 32 candidates in total; the first wave is the eval temperature.
WAVES = ((4, 0.7), (4, 0.9), (8, 1.05), (16, 1.2))
EASY_SHARE = 0.75
EASY_WINNERS = 1
HARD_PASSES = 2
ANCHOR_SHARE = 8  # at most one math anchor row per 8 policy rows
EXIT_SATURATED = 3
Sampler = Callable[[list[dict[str, str]], float, int], "str | None"]
GROUP_SIZE = 4  # the shape of Round-1's offline_grpo.jsonl: four completions per prompt
FAILED_CAP = 12  # distinct simulator-failing answers kept per prompt
HEARTBEAT_S = 15  # a silent detached Colab call is reaped after about 20 minutes; a line every 15 s shows it is alive
STATE_SAVE_S = 60
EXIT_MORE = 75  # EX_TEMPFAIL: the sample is not finished and the saved state lets the next wave continue it
RATIONALIZE_KEEP = 2  # distinct verified answers kept per rationalized prompt
RATIONALIZE_TEMPERATURE = 0.8
# Wording that only makes sense with a reference configuration or an earlier turn in the context: a response that says it was not worked out from the task alone.
HINT_LEAK_RE = re.compile(
    r"(?i)\b(hints?|gold|references?|given|provided|supplied|feedback|privileged|check-?lists?|answer plan|this plan"
    r"|(previous|prior|earlier|first|last|failed)\s+(attempt|submission|answer|response|try|turn))\b"
)
RATIONALE_PLAN = (
    "\n\nAnswer plan: give the complete repaired configuration in one ```json block, one route or rule object per line, worked out from the topology and the "
    "requirements. A correct configuration for this change window follows; end with one that is equivalent (rules may be reordered and priorities renumbered). "
    "Never mention this plan, the configuration below, hints or earlier work.\n\n"
)
# Compositions in which a specific rule has to win over a broader one next to it: a quarantine carve-out inside a supernet
# allow, and egress filtering through the inspection hop. Built from train families only, so no held-out family is copied.
PRECEDENCE = {
    "cidr_carveout_precedence": (("shadowed_deny_escalation", "lpm_blackhole_override"), ("overbroad_supernet_leak", "lpm_blackhole_override"),
                                 ("shadowed_deny_escalation", "overbroad_supernet_leak")),
    "outbound_quarantine_precedence": (("dual_hop_transit_hairpin", "lpm_blackhole_override"), ("dual_hop_transit_hairpin", "stateless_nacl_return_break"),
                                       ("dual_hop_transit_hairpin", "port_range_bleed_clamp")),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows), encoding="utf-8")


def policy_block(text: str) -> str | None:
    """The answer reduced to the policy block alone in the Round-1 answer format, the one shape every training and contrast answer takes so that
    nothing but the policy tells a winner from a loser; None for a text with no routes-and-acls policy in it."""
    cfg, _ = extract_json_config(text)
    try:
        return format_gold_completion(cfg) if cfg is not None else None
    except (KeyError, TypeError, AttributeError):
        return None


def is_policy_only(text: str) -> bool:
    """True when text is exactly the policy block and nothing around it: no prose, no second fence, no <think>."""
    return text == policy_block(text)


def load_forbidden_hashes(suite_dir: Path) -> set[str]:
    """Every prompt of the Round-1 train, validation, held-out and fresh-999 files: Round-3 prompts must miss all of them."""
    return {str(row["prompt_hash"]) for fn in SUITE_FILES if (suite_dir / fn).is_file() for row in read_jsonl(suite_dir / fn) if row.get("prompt_hash")}


def compound_task(a: dict[str, Any], b: dict[str, Any], idx: int, split: str = "train_r3") -> dict[str, Any]:
    """Two train-family incidents in one change window. Their VPCs are disjoint, so each half keeps its own probes and limits."""
    fams = (a["family"], b["family"])
    assert set(fams) <= set(TRAIN_FAMILIES) and fams[0] != fams[1], fams
    assert not set(a["topology"]["vpcs"]) & set(b["topology"]["vpcs"]), f"compound halves share a VPC: {fams}"
    task = {
        "task_id": f"{split}_{'+'.join(fams)}_{idx:05d}",
        "family": "+".join(fams),
        "split": split,
        "summary": f"Two incidents in one change window. (1) {a['summary']} (2) {b['summary']}",
        "topology": {"vpcs": {**a["topology"]["vpcs"], **b["topology"]["vpcs"]}},
        "broken_config": {k: {**a["broken_config"][k], **b["broken_config"][k]} for k in ("routes", "acls")},
        "allowed_hops": list(dict.fromkeys([*a["allowed_hops"], *b["allowed_hops"]])),
        "requirements": [*a["requirements"], *b["requirements"]],
        "invariants": {
            kind: [{**inv, "id": f"{tag}_{inv['id']}"} for tag, half in (("a", a), ("b", b)) for inv in half["invariants"].get(kind, [])]
            for kind in ("must_allow", "must_deny", "route_checks")
        },
        "hygiene": {
            "no_shadowed_rules": a["hygiene"].get("no_shadowed_rules", True) and b["hygiene"].get("no_shadowed_rules", True),
            "no_dead_routes": a["hygiene"].get("no_dead_routes", True) and b["hygiene"].get("no_dead_routes", True),
            "max_rules_per_acl": max(a["hygiene"]["max_rules_per_acl"], b["hygiene"]["max_rules_per_acl"]),
            "max_total_rules": a["hygiene"]["max_total_rules"] + b["hygiene"]["max_total_rules"],
            "max_acl_surface": {**a["hygiene"]["max_acl_surface"], **b["hygiene"]["max_acl_surface"]},
        },
    }
    gold = {k: {**a["gold_config"][k], **b["gold_config"][k]} for k in ("routes", "acls")}
    task["gold_config"] = gold
    task["gold_completion"] = format_gold_completion(gold)
    task["prompt"] = build_prompt_messages(task)
    task["prompt_hash"] = prompt_sha256(task["prompt"])
    assert verify_completion(gold, task)["passed"], f"compound gold fails the simulator: {task['task_id']}"
    assert not verify_completion(task["broken_config"], task)["passed"], f"compound broken config passes: {task['task_id']}"
    return task


def is_train_only(family: str) -> bool:
    return set(family.split("+")) <= set(TRAIN_FAMILIES)


def precedence_label(family: str) -> str | None:
    pair = frozenset(family.split("+"))
    return next((label for label, pairs in PRECEDENCE.items() if any(pair == frozenset(p) for p in pairs)), None)


def compound_pairs() -> Iterable[tuple[str, str]]:
    """Every pair of train families, with the precedence pairs a second time, interleaved so a time cut keeps both."""
    extra = iter([p for both in zip(*PRECEDENCE.values()) for p in both])
    merged: list[tuple[str, str]] = []
    for i, pair in enumerate(itertools.combinations(TRAIN_FAMILIES, 2)):
        merged.append(pair)
        if i % 4 == 3:
            merged.extend(itertools.islice(extra, 1))
    merged.extend(extra)
    return itertools.cycle(merged)


def build_task_pool(n_single: int, n_compound: int, seed: int, forbidden: set[str]) -> list[dict[str, Any]]:
    """n_single + n_compound prompts from the train-family generators only; compounds and singles alternate so a time
    cut keeps both kinds. A family sits in at most a third of the compound pairs, so 3 * n_compound raw tasks cover them."""
    raw = generate_train_tasks(total=n_single + 3 * n_compound + 10 * len(TRAIN_FAMILIES), seed=seed, split="train_r3", idx_offset=30000)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in raw:
        if t["prompt_hash"] not in forbidden:
            by_family[t["family"]].append(t)

    def take(family: str) -> dict[str, Any]:
        assert by_family[family], f"train generator ran out of fresh {family} tasks"
        return by_family[family].pop()

    compounds = [compound_task(take(fa), take(fb), i) for i, (fa, fb) in zip(range(n_compound), compound_pairs())]
    singles = [take(TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)]) for i in range(n_single)]
    pool = [t for pair in itertools.zip_longest(compounds, singles) for t in pair if t is not None]
    hashes = {t["prompt_hash"] for t in pool}
    assert len(hashes) == len(pool) and not hashes & forbidden and all(is_train_only(t["family"]) for t in pool)
    return pool


@dataclass
class Prompt:
    """What the simulator said about one prompt's candidates."""

    task: dict[str, Any]
    samples: int = 0
    wins: int = 0
    wave: list[int] = field(default_factory=lambda: [0, 0])  # samples and wins of the wave in flight
    solved: bool = False
    winners: dict[str, None] = field(default_factory=dict)  # distinct passing completions, first seen first
    closest: tuple[float, int, str, list[str]] | None = None  # reward, -failures, text, failures
    fail_tags: Counter = field(default_factory=Counter)
    repair_samples: int = 0
    repaired: dict[str, None] = field(default_factory=dict)
    rationalized: dict[str, None] = field(default_factory=dict)  # verified answers; the model's own text, reduced to the policy block when a row is built
    rationalize_rejects: Counter = field(default_factory=Counter)  # leak, no_policy, failed
    failed: dict[str, float] = field(default_factory=dict)  # distinct simulator-failing answers and their reward, first seen first
    wave_index: int = -1
    done: set[str] = field(default_factory=set)  # requests already answered ("w0:3", "r1"): a resumed run does not send them again

    def to_state(self) -> dict[str, Any]:
        return {"samples": self.samples, "wins": self.wins, "wave": self.wave, "wave_index": self.wave_index, "solved": self.solved,
                "winners": list(self.winners), "failed": self.failed, "closest": self.closest, "fail_tags": dict(self.fail_tags),
                "repair_samples": self.repair_samples, "repaired": list(self.repaired), "done": sorted(self.done),
                "rationalized": list(self.rationalized), "rationalize_rejects": dict(self.rationalize_rejects)}

    def load_state(self, s: dict[str, Any]) -> None:
        self.samples, self.wins, self.wave, self.wave_index, self.solved = s["samples"], s["wins"], list(s["wave"]), s["wave_index"], s["solved"]
        self.winners, self.failed, self.fail_tags = dict.fromkeys(s["winners"]), dict(s["failed"]), Counter(s["fail_tags"])
        self.closest = tuple(s["closest"]) if s["closest"] else None  # type: ignore[assignment]
        self.repair_samples, self.repaired, self.done = s["repair_samples"], dict.fromkeys(s["repaired"]), set(s["done"])
        self.rationalized, self.rationalize_rejects = dict.fromkeys(s.get("rationalized", [])), Counter(s.get("rationalize_rejects", {}))

    def record(self, text: str) -> None:
        verdict = verify_completion(text, self.task)
        self.samples += 1
        self.wave[0] += 1
        if verdict["passed"]:
            self.wins += 1
            self.wave[1] += 1
            self.winners.setdefault(text.strip())
            return
        failures = list(verdict.get("failures") or [])
        self.fail_tags.update(failure_tag(f) for f in failures[:1])
        if len(self.failed) < FAILED_CAP:
            self.failed.setdefault(text.strip(), float(verdict["reward"]))
        rank = (float(verdict["reward"]), -len(failures), text.strip(), failures)
        if self.closest is None or rank[:2] > self.closest[:2]:
            self.closest = rank

    def open(self, cap: int) -> bool:
        return len(self.winners) < cap and not self.solved

    @property
    def tier(self) -> str | None:
        if not self.samples:
            return None
        return "easy" if self.wins / self.samples >= EASY_SHARE else "medium" if self.wins else "hard"


def failure_tag(reason: str) -> str:
    for needle, tag in (("duplicate priority", "duplicate_priority"), ("least_privilege", "least_privilege"), ("shadowed_rules", "shadowed_rules"),
                        ("dead_routes", "dead_routes"), ("deny[", "deny_leak"), ("allow[", "allow_blocked"), ("route[", "route_err")):
        if needle in reason:
            return tag
    return "parse_or_schema"


@dataclass
class Progress:
    """What survives between the calls of a chunked run, next to each Prompt's own state."""

    waves_done: int = 0
    wave_open: int = -1  # the wave in flight and the prompts it began with: a resumed wave asks exactly what the whole wave would have
    wave_ids: list[str] = field(default_factory=list)
    wave_stats: list[dict[str, Any]] = field(default_factory=list)
    anchors: dict[str, str | None] = field(default_factory=dict)  # task_id -> the answer, None when the request failed
    carried: Counter = field(default_factory=Counter)  # sampler counters of the earlier calls
    seconds: float = 0.0  # sampling seconds of the earlier calls
    rationalize_usd: float = 0.0  # spend and requests of the rationalization pass alone
    rationalize_requests: int = 0


def pool_fingerprint(prompts: list[Prompt], seed: int) -> str:
    return hashlib.sha256(json.dumps([seed, sorted(p.task["prompt_hash"] for p in prompts)]).encode()).hexdigest()


def save_state(path: Path, prompts: list[Prompt], progress: Progress, seed: int, stats: Counter, seconds: float) -> None:
    doc = {"pool": pool_fingerprint(prompts, seed), "waves_done": progress.waves_done, "wave_open": progress.wave_open, "wave_ids": progress.wave_ids, "wave_stats": progress.wave_stats, "anchors": progress.anchors,
           "carried": dict(progress.carried + stats), "seconds": round(progress.seconds + seconds, 1), "rationalize_usd": progress.rationalize_usd, "rationalize_requests": progress.rationalize_requests,
           "prompts": {p.task["task_id"]: p.to_state() for p in prompts}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    os.replace(tmp, path)


def load_state(path: Path, prompts: list[Prompt], progress: Progress, seed: int) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["pool"] == pool_fingerprint(prompts, seed), f"{path.name} was written for another prompt pool (seed or counts differ)"
    for p in prompts:
        p.load_state(doc["prompts"][p.task["task_id"]])
    progress.waves_done, progress.wave_stats, progress.anchors = doc["waves_done"], doc["wave_stats"], doc["anchors"]
    progress.wave_open, progress.wave_ids = doc["wave_open"], doc["wave_ids"]
    progress.carried, progress.seconds = Counter(doc["carried"]), doc["seconds"]
    progress.rationalize_usd, progress.rationalize_requests = doc.get("rationalize_usd", 0.0), doc.get("rationalize_requests", 0)


class Heartbeat:
    """A status line every HEARTBEAT_S from its own thread, so a long wait on the server never looks silent."""

    def __init__(self, status: Callable[[], str]) -> None:
        self.status, self.stop, self.t0 = status, threading.Event(), time.monotonic()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        while not self.stop.wait(HEARTBEAT_S):
            print(f"[r3_harvest] heartbeat {round(time.monotonic() - self.t0)}s {self.status()}", flush=True)

    def __enter__(self) -> Heartbeat:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.thread.join(timeout=2)


def run_waves(prompts: list[Prompt], sample: Sampler, waves: tuple[tuple[int, float], ...], cap: int, deadline: float, workers: int,
              progress: Progress, tick: Callable[[], None] = lambda: None) -> bool:
    """At most len(prompts) * sum(n) requests. A prompt leaves once it has cap distinct winners or a wave in which every
    sample passed (more samples of a solved prompt only repeat it); a request not yet sent at the deadline is not sent.
    Continues at progress.waves_done and skips a request p.done already holds; True when every wave is finished."""
    for index in range(progress.waves_done, len(waves)):
        n, temperature = waves[index]
        if progress.wave_open == index:
            active = [p for p in prompts if p.task["task_id"] in set(progress.wave_ids)]
        else:
            active = [p for p in prompts if p.open(cap)]
        if not active:
            break
        if time.monotonic() >= deadline:
            return False
        progress.wave_open, progress.wave_ids = index, [p.task["task_id"] for p in active]
        for p in active:
            if p.wave_index != index:
                p.wave, p.wave_index = [0, 0], index
        cut = False

        def one(job: tuple[Prompt, int]) -> tuple[Prompt, str, str | None, bool]:
            nonlocal cut
            p, k = job
            key = f"w{index}:{k}"
            if key in p.done:
                return p, key, None, False
            if time.monotonic() >= deadline:
                cut = True
                return p, key, None, False
            return p, key, sample(p.task["prompt"], temperature, 1000 * (index + 1) + k), True

        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            # by sample index first, so a deadline thins every prompt alike
            for p, key, text, sent in pool.map(one, [(p, k) for k in range(n) for p in active]):
                if sent:
                    p.done.add(key)
                    tick()
                if text is not None:
                    p.record(text)
        if cut:
            return False
        for p in active:
            p.solved = p.wave[0] > 0 and p.wave[0] == p.wave[1]
        got, won = sum(p.wave[0] for p in active), sum(p.wave[1] for p in active)
        progress.wave_stats.append({"wave": index + 1, "temperature": temperature, "prompts": len(active), "samples": got, "passes": won,
                                    "pass_rate": round(won / got, 4) if got else None, "solved_after": sum(p.solved for p in prompts),
                                    "seconds": round(time.monotonic() - started, 1)})
        progress.waves_done = index + 1
        print(f"[r3_harvest] {json.dumps(progress.wave_stats[-1])}", flush=True)
    progress.waves_done = len(waves)
    return True


def repair_messages(task: dict[str, Any], candidate: str, failures: list[str]) -> list[dict[str, str]]:
    report = "\n".join(f"- {f}" for f in failures)
    return [*task["prompt"], {"role": "assistant", "content": candidate}, {"role": "user", "content": (
        f"The packet simulator rejected that configuration:\n{report}\n\n"
        "Fix exactly these failures and keep every other route and rule as it is. "
        'Return ONLY the complete repaired JSON object with keys "routes" and "acls".')}]


def run_repair(prompts: list[Prompt], sample: Sampler, n: int, deadline: float, workers: int, tick: Callable[[], None] = lambda: None) -> tuple[int, bool]:
    """One pass, at most n requests per zero-winner prompt: its closest candidate goes back with the simulator's
    diagnostic, and only a repair that passes every probe is kept. Returns the prompts repaired and whether the pass is complete."""
    hard = [p for p in prompts if p.tier == "hard" and p.closest]
    cut = False

    def one(job: tuple[Prompt, int]) -> tuple[Prompt, str, str | None, bool]:
        nonlocal cut
        p, k = job
        key = f"r{k}"
        if key in p.done:
            return p, key, None, False
        if time.monotonic() >= deadline:
            cut = True
            return p, key, None, False
        assert p.closest is not None
        return p, key, sample(repair_messages(p.task, p.closest[2], p.closest[3]), 0.5, 9000 + k), True

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for p, key, text, sent in pool.map(one, [(p, k) for k in range(n) for p in hard]):
            if sent:
                p.done.add(key)
                tick()
            if text is not None:
                p.repair_samples += 1
                if verify_completion(text, p.task)["passed"]:
                    p.repaired.setdefault(text.strip())
    return len(hard), not cut


def rationalize_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    """The task's own prompt with the train task's merged gold configuration appended to the user turn: privileged scaffolding for the harvest, never part of a trained row."""
    system, user = task["prompt"]
    return [system, {"role": "user", "content": user["content"] + RATIONALE_PLAN + task["gold_completion"]}]


def rationalized_answer(response: str, task: dict[str, Any]) -> tuple[str, str]:
    """(refusal, answer): the refusal is '' for a response that mentions nothing of the scaffolding and whose single policy block passes every
    simulator probe; the answer is then that policy block alone, as in every other row."""
    if HINT_LEAK_RE.search(response):
        return "leak", ""
    answer = policy_block(response)
    if answer is None or response.count("```") not in (0, 2):
        return "no_policy", ""
    return ("", answer) if verify_completion(answer, task)["passed"] else ("failed", "")


def rationalize_targets(prompts: list[Prompt]) -> list[Prompt]:
    """Precedence-pair compounds the sample left with no verified answer at all."""
    return [p for p in prompts if precedence_label(p.task["family"]) and p.tier == "hard" and not p.repaired]


def run_rationalize(prompts: list[Prompt], sample: Sampler, n: int, deadline: float, workers: int, tick: Callable[[], None] = lambda: None) -> tuple[int, bool]:
    """Context distillation (Snell et al. 2022): at most n requests per target, in rounds, a prompt leaving once it holds RATIONALIZE_KEEP distinct
    verified answers. Returns the targets and whether the pass is complete."""
    targets = rationalize_targets(prompts)
    cut = False

    def one(job: tuple[Prompt, int]) -> tuple[Prompt, str, str | None, bool]:
        nonlocal cut
        p, k = job
        key = f"z{k}"
        if key in p.done or len(p.rationalized) >= RATIONALIZE_KEEP:
            return p, key, None, False
        if time.monotonic() >= deadline:
            cut = True
            return p, key, None, False
        return p, key, sample(rationalize_messages(p.task), RATIONALIZE_TEMPERATURE, 8000 + k), True

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for k in range(n):
            for p, key, text, sent in pool.map(one, [(p, k) for p in targets]):
                if sent:
                    p.done.add(key)
                    tick()
                if text is None:
                    continue
                refusal, answer = rationalized_answer(text, p.task)
                if refusal:
                    p.rationalize_rejects[refusal] += 1
                else:
                    p.rationalized.setdefault(answer)
    return len(targets), not cut


def math_anchor_items(n: int, seed: int) -> list[dict[str, Any]]:
    """Arithmetic word problems with known answers, in the retention eval's prompt format and none of its items."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        a, b, c, d = rng.randint(12, 48), rng.randint(3, 9), rng.randint(5, 30), rng.randint(2, 6)
        question, answer = (
            (f"A depot loads {a} crates onto each of {b} trucks and then takes {c} crates back off. How many crates are still loaded?", a * b - c),
            (f"A shop sells {a} notebooks at {b} dollars each and gives {c} dollars back in refunds. How many dollars does it keep?", a * b - c),
            (f"A tank holds {a * b} liters. It drains {d} liters an hour for {b} hours and then {c} liters are added. How many liters does it hold?", a * b - d * b + c),
            (f"{b} teams of {a} runners each finish a relay, and {d} more runners finish alone. How many runners finish in total?", a * b + d),
        )[i % 4]
        messages = build_gsm8k_messages(question)
        items.append({"task_id": f"anchor_{i:03d}", "family": "math_anchor", "prompt_hash": prompt_sha256(messages), "prompt": messages, "answer": answer})
    return items


def anchor_passes(text: str, item: dict[str, Any]) -> bool:
    pred, source = extract_gsm8k_pred(text)
    return source == "hash" and pred is not None and float(pred) == float(item["answer"])


def run_anchors(items: list[dict[str, Any]], sample: Sampler, deadline: float, workers: int, answers: dict[str, str | None],
                tick: Callable[[], None] = lambda: None) -> bool:
    """One greedy answer per anchor from the same adapter, left in answers; True when none is still to ask."""
    todo = [item for item in items if item["task_id"] not in answers]

    def one(item: dict[str, Any]) -> tuple[dict[str, Any], str | None, bool]:
        if time.monotonic() >= deadline:
            return item, None, False
        return item, sample(item["prompt"], 0.0, 42), True

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for item, text, sent in pool.map(one, todo):
            if sent:
                answers[item["task_id"]] = text
                tick()
    return all(item["task_id"] in answers for item in items)


def anchor_rows(items: list[dict[str, Any]], answers: dict[str, str | None]) -> list[dict[str, Any]]:
    """Kept only when the answer's final number is the known answer."""
    return [corpus_row(item, "anchor", "anchor", text.strip()) for item in items if (text := answers.get(item["task_id"])) and anchor_passes(text, item)]


def corpus_row(task: dict[str, Any], tier: str, source: str, completion: str) -> dict[str, Any]:
    return {"task_id": task["task_id"], "family": task["family"], "prompt_hash": task["prompt_hash"], "tier": tier, "source": source,
            "messages": [*task["prompt"], {"role": "assistant", "content": completion}]}


def by_family_round_robin(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    return [row for layer in itertools.zip_longest(*groups.values()) for row in layer if row is not None]


def verified_answers(p: Prompt) -> list[tuple[str, str]]:
    """(policy block, source) of every simulator-verified answer of a prompt, shortest first: first-pass winners, or for a zero-winner prompt its repairs and
    rationalized answers. Answers that differ only in prose or layout are one answer, kept under the source that needed the least help."""
    pairs = {**{t: "repair" for t in p.repaired}, **{t: "rationalized" for t in p.rationalized}} if p.tier == "hard" else dict.fromkeys(p.winners, "first_pass")
    blocks: dict[str, str] = {}
    for text, source in pairs.items():
        if (block := policy_block(text)) and verify_completion(block, p.task)["passed"]:
            blocks.setdefault(block, source)
    return sorted(blocks.items(), key=lambda kv: (len(kv[0]), kv[0]))


def real_failures(p: Prompt) -> list[str]:
    """Policy blocks of the prompt's own simulator-failing samples, closest misses first. A sample with no routes-and-acls policy to show has no block and is left out."""
    rewards: dict[str, float] = {}
    for text, reward in p.failed.items():
        if (block := policy_block(text)) and not verify_completion(block, p.task)["passed"]:
            rewards[block] = max(reward, rewards.get(block, reward))
    return sorted(rewards, key=lambda t: (-rewards[t], len(t), t))


def build_corpus(prompts: list[Prompt], anchors: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Easy rows once, then HARD_PASSES passes of medium then hard, with anchors spread through. Easy prompts keep one
    winner and never outnumber the later rows; the others keep their cap shortest distinct winners."""
    tiers: dict[str, list[dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    for p in prompts:
        if p.tier is None:
            continue
        tiers[p.tier] += [corpus_row(p.task, p.tier, source, text) for text, source in verified_answers(p)[: EASY_WINNERS if p.tier == "easy" else cap]]
    later = HARD_PASSES * (by_family_round_robin(tiers["medium"]) + by_family_round_robin(tiers["hard"]))
    schedule = by_family_round_robin(tiers["easy"])[: len(later)] + later
    anchors = anchors[: len(schedule) // ANCHOR_SHARE]
    if not anchors:
        return schedule
    every = len(schedule) // len(anchors)
    out: list[dict[str, Any]] = []
    for i, row in enumerate(schedule):
        if i % every == 0 and i // every < len(anchors):
            out.append(anchors[i // every])
        out.append(row)
    return out


def validate_r3_corpus(corpus: Path, tasks: Path, forbidden: set[str]) -> dict[str, Any]:
    """Proves every row again before it is trained on: train families only, no prompt of a forbidden split, the prompt
    is its task's own, and the completion is the policy block alone and passes every simulator probe (or carries the anchor's known answer)."""
    by_id = {t["task_id"]: t for t in read_jsonl(tasks)}
    rows = read_jsonl(corpus)
    assert rows, f"{corpus.name} has no rows"
    counts: Counter = Counter()
    for n, row in enumerate(rows, 1):
        where = f"{corpus.name}:{n} {row.get('task_id')}"
        task = by_id.get(row["task_id"])
        assert task is not None, f"{where}: no task"
        prompt, completion = row["messages"][:-1], row["messages"][-1]
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"], f"{where}: not a single-turn system, user, assistant row"
        assert prompt == task["prompt"], f"{where}: prompt is not the task's"
        assert row["prompt_hash"] == task["prompt_hash"] == prompt_sha256(prompt), f"{where}: prompt hash"
        assert row["prompt_hash"] not in forbidden, f"{where}: prompt is in a forbidden split"
        if row["source"] == "anchor":
            assert task["family"] == "math_anchor" and anchor_passes(completion["content"], task), f"{where}: anchor answer"
        else:
            assert is_train_only(row["family"]) and row["family"] == task["family"], f"{where}: family {row['family']} is not train-only"
            assert verify_completion(completion["content"], task)["passed"], f"{where}: completion fails the simulator"
            assert is_policy_only(completion["content"]), f"{where}: completion is not the policy block alone"
            counts["policy_only_rows"] += 1
        counts[f"tier_{row['tier']}"] += 1
        counts[f"source_{row['source']}"] += 1
    return {"rows": len(rows), "distinct_prompts": len({r["prompt_hash"] for r in rows}), "overlap_count": 0, "simulator_failures": 0, **dict(sorted(counts.items()))}


def family_table(prompts: list[Prompt]) -> dict[str, dict[str, Any]]:
    table: dict[str, Counter] = defaultdict(Counter)
    for p in prompts:
        if p.tier is None:
            continue
        for key in filter(None, ("compound" if "+" in p.task["family"] else "single", p.task["family"], precedence_label(p.task["family"]))):
            row = table[key]
            row.update(prompts=1, samples=p.samples, passes=p.wins, distinct_winners=len(p.winners), repair_samples=p.repair_samples,
                       repaired_prompts=bool(p.repaired), **{f"tier_{p.tier}": 1})
            row.update({f"fail_{tag}": count for tag, count in p.fail_tags.items()})
    return {key: {**dict(sorted(row.items())), "first_pass_rate": round(row["passes"] / row["samples"], 4)} for key, row in sorted(table.items())}


def pair_label(family: str) -> str:
    return " + ".join(sorted(family.split("+")))


def pair_table(sampled: list[Prompt], rows: list[dict[str, Any]], groups: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per precedence pair: sampled prompts, SFT rows (HARD_PASSES repeats counted), distinct SFT rows and prompts, rationalized rows, and GRPO groups."""
    table: dict[str, Counter] = {pair_label("+".join(p)): Counter() for pairs in PRECEDENCE.values() for p in pairs}
    for p in sampled:
        if (label := pair_label(p.task["family"])) in table:
            table[label]["prompts"] += 1
    for r in rows:
        if (label := pair_label(r["family"])) in table:
            table[label]["sft_rows"] += 1
            table[label]["rationalized_rows"] += r["source"] == "rationalized"
    for label, distinct in Counter(pair_label(r["family"]) for r in {(r["task_id"], r["messages"][-1]["content"]): r for r in rows}.values()).items():
        if label in table:
            table[label]["distinct_sft_rows"] = distinct
    for label, prompts in Counter(pair_label(r["family"]) for r in {r["prompt_hash"]: r for r in rows}.values()).items():
        if label in table:
            table[label]["sft_prompts"] = prompts
    for g in groups:
        if (label := pair_label(g["family"])) in table:
            table[label]["grpo_groups"] += 1
            table[label]["grpo_groups_with_rationalized_winner"] += "rationalized" in g["sources"]
    return {label: {k: row[k] for k in ("prompts", "sft_rows", "distinct_sft_rows", "sft_prompts", "rationalized_rows", "grpo_groups", "grpo_groups_with_rationalized_winner")} for label, row in table.items()}


def contrast_prompts(prompts: list[Prompt]) -> int:
    """Prompts the model got wrong at least once and that now have a verified answer: the only rows that teach it anything."""
    return sum(1 for p in prompts if p.samples > p.wins and verified_answers(p))


def grpo_group(p: Prompt) -> dict[str, Any] | None:
    """GROUP_SIZE answers to one prompt: at least one the simulator passed (a first-pass winner or a repair) and at least
    one it really failed, the closest misses first. None when the prompt has no winner, no failure, or fewer than
    GROUP_SIZE distinct answers; no answer is ever made up."""
    wins = verified_answers(p)
    if p.rationalized and not p.repaired:
        wins = wins[:1]  # a reference-guided answer meets three real failures, so it never makes up half of a group
    misses = real_failures(p)
    n_miss = min(len(misses), GROUP_SIZE // 2)
    n_win = min(len(wins), GROUP_SIZE - n_miss)
    n_miss = min(len(misses), GROUP_SIZE - n_win)
    if n_win < 1 or n_miss < 1 or n_win + n_miss < GROUP_SIZE:
        return None
    picked = [(t, src if src == "rationalized" else f"onpolicy_{src}") for t, src in wins[:n_win]] + [(t, "onpolicy_failure") for t in misses[:n_miss]]
    return {"task_id": p.task["task_id"], "family": p.task["family"], "prompt_hash": p.task["prompt_hash"], "prompt": p.task["prompt"],
            "completions": [[{"role": "assistant", "content": t}] for t, _ in picked],
            "rewards": [round(float(verify_completion(t, p.task)["reward"]), 6) for t, _ in picked], "sources": [src for _, src in picked]}


def validate_r3_grpo(groups: Path, tasks: Path, forbidden: set[str]) -> dict[str, Any]:
    """Proves every group again before it is trained on: train families only, no prompt of a forbidden split, the prompt is
    its task's own, every reward is the simulator's, each group holds a pass and a fail, and every answer is the policy block alone, so a winner and a loser differ in the policy only."""
    by_id = {t["task_id"]: t for t in read_jsonl(tasks)}
    rows = read_jsonl(groups)
    assert rows, f"{groups.name} has no groups"
    counts: Counter = Counter()
    for n, row in enumerate(rows, 1):
        where = f"{groups.name}:{n} {row.get('task_id')}"
        task = by_id.get(row["task_id"])
        assert task is not None, f"{where}: no task"
        assert row["prompt"] == task["prompt"] and row["prompt_hash"] == task["prompt_hash"] == prompt_sha256(row["prompt"]), f"{where}: prompt is not the task's"
        assert row["prompt_hash"] not in forbidden, f"{where}: prompt is in a forbidden split"
        assert is_train_only(row["family"]) and row["family"] == task["family"], f"{where}: family {row['family']} is not train-only"
        texts = [c[0]["content"] for c in row["completions"]]
        assert len(texts) == len(row["rewards"]) == len(row["sources"]) == GROUP_SIZE and len(set(texts)) == GROUP_SIZE, f"{where}: not {GROUP_SIZE} distinct answers"
        verdicts = [verify_completion(t, task) for t in texts]
        assert all(abs(float(v["reward"]) - r) < 1e-5 for v, r in zip(verdicts, row["rewards"])), f"{where}: reward is not the simulator's"
        assert any(v["passed"] for v in verdicts) and not all(v["passed"] for v in verdicts) and max(row["rewards"]) > min(row["rewards"]), f"{where}: degenerate group"
        assert all((src.startswith("onpolicy_") or src == "rationalized") and (src == "onpolicy_failure") == (not v["passed"]) for src, v in zip(row["sources"], verdicts)), f"{where}: source"
        assert all(is_policy_only(t) for t in texts), f"{where}: an answer is not the policy block alone"
        counts.update(f"source_{src}" for src in row["sources"])
        counts["policy_only_completions"] += len(texts)
        counts["compound_groups"] += "+" in row["family"]
        counts[f"composition_{precedence_label(row['family'])}"] += precedence_label(row["family"]) is not None
    return {"groups": len(rows), "distinct_prompts": len({r["prompt_hash"] for r in rows}), "completions": GROUP_SIZE * len(rows), "nondegenerate_groups": len(rows),
            "degenerate_groups": 0, "synthetic_negatives": 0, "overlap_count": 0, "simulator_mismatches": 0, **dict(sorted(counts.items()))}


class VllmSampler:
    """One chat completion per call against an OpenAI-compatible server; None after two failed tries, a cut-off answer or a spent budget.

    With a provider it is OpenRouter: the key is sent, the provider is pinned without fallback, thinking is off, and every reply's cost
    is added to usd; once carried_usd plus usd reaches max_usd no further request is sent."""

    def __init__(self, base_url: str, model: str, max_tokens: int, timeout: int, api_key: str = "", provider: str = "", max_usd: float = 0.0) -> None:
        self.url, self.model, self.max_tokens, self.timeout = f"{base_url.rstrip('/')}/chat/completions", model, max_tokens, timeout
        self.headers = {"Content-Type": "application/json", "User-Agent": "netpolicy-r3-harvest/1.0", **({"Authorization": f"Bearer {api_key}"} if api_key else {})}
        self.extra = ({"provider": {"order": [provider], "allow_fallbacks": False}, "reasoning": {"enabled": False}, "usage": {"include": True}} if provider
                      else {"chat_template_kwargs": {"enable_thinking": False}})
        self.max_usd, self.carried_usd = max_usd, 0.0
        self.lock = threading.Lock()
        self.stats = Counter()

    def spent_out(self) -> bool:
        with self.lock:
            return 0 < self.max_usd <= self.carried_usd + self.stats["usd"]

    def __call__(self, messages: list[dict[str, str]], temperature: float, seed: int) -> str | None:
        if self.spent_out():
            with self.lock:
                self.stats.update(capped=1)
            return None
        body = json.dumps({"model": self.model, "messages": messages, "temperature": temperature, "top_p": 0.95, "max_tokens": self.max_tokens,
                           "seed": seed, **self.extra}).encode("utf-8")
        for attempt in range(2):
            try:
                req = urllib.request.Request(self.url, data=body, headers=self.headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                usage = data.get("usage") or {}
                with self.lock:
                    self.stats.update(requests=1, completion_tokens=int(usage.get("completion_tokens", 0) or 0), usd=float(usage.get("cost", 0) or 0),
                                      cut_off=choice.get("finish_reason") == "length", empty=not content)
                    if "provider" in self.extra:
                        self.stats.update({f"provider_{data.get('provider') or 'unknown'}": 1})
                return content if content and choice.get("finish_reason") != "length" else None
            except Exception:  # noqa: BLE001 - a failed request is counted and the prompt simply has one sample fewer
                time.sleep(1.5 * (attempt + 1))
        with self.lock:
            self.stats.update(api_errors=1)
        return None


def healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{VLLM_URL}/health", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - not up yet
        return False


def wait_health(proc: subprocess.Popen, log: Path, timeout: int = 900) -> float:
    started = time.time()
    while time.time() - started < timeout:
        if proc.poll() is not None:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-80:])
            raise RuntimeError(f"vllm exited rc={proc.returncode}:\n{tail}")
        if healthy():
            return round(time.time() - started, 1)
        time.sleep(2)
    raise TimeoutError(f"vllm unhealthy after {timeout}s")


def serve_adapter(name: str, adapter_dir: Path, log: Path, extra: tuple[str, ...] = (), also: dict[str, Path] | None = None) -> tuple[subprocess.Popen, str]:
    """extra goes last, so a flag in it replaces the same flag of VLLM_ARGS. also: more adapters served beside the first, all resident at once."""
    adapters = {name: adapter_dir, **(also or {})}
    cmd = ["vllm", "serve", BASE_MODEL, "--host", "127.0.0.1", "--port", VLLM_PORT, "--enable-lora", "--max-lora-rank", "128", "--max-loras", str(len(adapters)),
           "--lora-modules", *(f"{n}={d}" for n, d in adapters.items()), *VLLM_ARGS, *extra]
    print("[r3]", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True), " ".join(cmd)


def stop_server(server: subprocess.Popen | None) -> None:
    if server is not None and server.poll() is None:
        os.killpg(os.getpgid(server.pid), signal.SIGTERM)
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(server.pid), signal.SIGKILL)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return pid > 0


def stop_pid(pid: int) -> None:
    if pid_alive(pid):
        os.killpg(os.getpgid(pid), signal.SIGTERM)


def bring_up(args: argparse.Namespace, log: Path) -> tuple[subprocess.Popen | None, float, bool]:
    """Serves the Round-1 adapter. Whole run: starts it, waits up to 900 s, raises when it fails; the caller stops it. Chunked:
    reuses a server an earlier wave left running (its pid is in the work dir), starts one when none is up, and waits at most
    --boot-seconds; the server keeps running when it is not healthy yet. Returns the process this call started, the seconds
    waited and whether the server answers."""
    src = args.root / "out/checkpoints" / R1_ADAPTER
    assert (src / "adapter_model.safetensors").is_file(), f"Missing Round-1 adapter at {src}"
    extra = tuple(shlex.split(args.vllm_extra))
    if not args.chunked:
        server, _ = serve_adapter(args.model, Path(shutil.copytree(src, args.work_dir / args.model)), log, extra)
        return server, wait_health(server, log), True
    started, pidfile, server = time.time(), args.work_dir / "vllm.pid", None
    if not healthy() and not pid_alive(int(pidfile.read_text()) if pidfile.is_file() else 0):
        adapter = args.work_dir / args.model
        if not adapter.exists():
            shutil.copytree(src, adapter)
        server, _ = serve_adapter(args.model, adapter, log, extra)
        pidfile.write_text(str(server.pid))
    while not healthy():
        if server is not None and server.poll() is not None:
            raise RuntimeError(f"vllm exited rc={server.returncode}:\n" + "\n".join(log.read_text(errors="replace").splitlines()[-80:]))
        if time.time() - started >= (args.boot_seconds or max(30, args.wave_seconds - 60)):
            return server, round(time.time() - started, 1), False
        time.sleep(2)
    return server, round(time.time() - started, 1), True


def main() -> int:
    ap = argparse.ArgumentParser(description="Harvest simulator-verified Round-3 SFT rows and offline GRPO groups for ft-nemotron-r3.")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/ng_r3_harvest"))
    ap.add_argument("--base-url", default="", help="an OpenAI-compatible /v1 URL that already serves --model; no vLLM is started")
    ap.add_argument("--model", default="r1_folded")
    ap.add_argument("--n-single", type=int, default=49)
    ap.add_argument("--n-compound", type=int, default=105)
    ap.add_argument("--max-candidates", type=int, default=16, choices=(4, 8, 16, 32))
    ap.add_argument("--winner-cap", type=int, default=3)
    ap.add_argument("--repair-n", type=int, default=4)
    ap.add_argument("--anchors", type=int, default=24)
    ap.add_argument("--rationalize-n", type=int, default=0, help="at most this many requests per precedence compound left with no verified answer: the model sees the train "
                    "task's own gold configuration, and only a hint-free answer that passes the simulator is kept (0: off)")
    ap.add_argument("--min-contrast-prompts", type=int, default=12, help="fewer offline GRPO groups than this and the harvest is saturated")
    ap.add_argument("--harvest-seconds", type=int, default=420)
    ap.add_argument("--repair-seconds", type=int, default=90)
    ap.add_argument("--max-tokens", type=int, default=2304)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--seed", type=int, default=3303)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--vllm-extra", default="", help="more `vllm serve` flags for a smaller card than the H200, such as '--quantization fp8'; "
                    "every kept row is still proven by the simulator, whatever served it")
    ap.add_argument("--api-key-env", default="", help="the environment variable that holds the key of a hosted --base-url")
    ap.add_argument("--provider", default="", help="OpenRouter: the one provider to pin, never a fallback; needs --api-key-env and --max-usd")
    ap.add_argument("--max-usd", type=float, default=0.0, help="OpenRouter: stop sending at this spend, counted from each reply's cost")
    ap.add_argument("--chunked", action="store_true", help="one wave of a resumable run: the server and the state file persist between calls, "
                    f"and the exit code is {EXIT_MORE} while work remains")
    ap.add_argument("--boot-seconds", type=int, default=0, help="chunked: wait this long for the server (default: the wave less a minute, at least 30 s)")
    ap.add_argument("--wave-seconds", type=int, default=0, help="chunked: the call ends within this many seconds; the server wait, the sampling and "
                    "the repair share them (the server keeps booting after a call that ran out)")
    args = ap.parse_args()
    if args.provider and not (args.base_url and args.api_key_env and args.max_usd > 0):
        ap.error("--provider needs --base-url, --api-key-env and a positive --max-usd")
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.api_key_env and not api_key:
        ap.error(f"{args.api_key_env} is not set")

    started = time.time()
    out_dir, logs_dir = args.root / "out/r3", args.root / "logs"
    state_path = out_dir / "harvest_state_r3.json"
    for d in (out_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    if args.work_dir.exists() and not args.chunked:
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    forbidden = load_forbidden_hashes(_HERE.parent / "netpolicy_guard")
    prompts = [Prompt(t) for t in build_task_pool(args.n_single, args.n_compound, args.seed, forbidden)]
    waves = tuple(w for w, total in zip(WAVES, itertools.accumulate(n for n, _ in WAVES)) if total <= args.max_candidates)
    progress = Progress()
    if args.chunked and state_path.is_file():
        load_state(state_path, prompts, progress, args.seed)
    anchor_items = math_anchor_items(args.anchors, args.seed)

    server, vlog, boot_s = None, args.work_dir / "vllm_r3_harvest.log", 0.0
    sample = VllmSampler(args.base_url.rstrip("/") or f"{VLLM_URL}/v1", args.model, args.max_tokens, args.timeout, api_key, args.provider, args.max_usd)
    sample.carried_usd = progress.carried["usd"]
    sampling_started, finished, hard, last_save = time.monotonic(), False, 0, [time.monotonic()]
    call_deadline = sampling_started + args.wave_seconds if args.wave_seconds else float("inf")  # counted from the start, boot included

    def persist() -> None:
        if args.chunked:
            with sample.lock:
                stats = Counter(sample.stats)
            save_state(state_path, prompts, progress, args.seed, stats, time.monotonic() - sampling_started)

    def tick() -> None:
        if time.monotonic() - last_save[0] >= STATE_SAVE_S:
            persist()
            last_save[0] = time.monotonic()

    try:
        with Heartbeat(lambda: f"waves {progress.waves_done}/{len(waves)} requests {sample.stats['requests']} api_errors {sample.stats['api_errors']}"):
            up = True
            if not args.base_url:
                server, boot_s, up = bring_up(args, vlog)
            sampling_started = time.monotonic()
            if up:
                finished = run_waves(prompts, sample, waves, args.winner_cap, min(sampling_started + args.harvest_seconds, call_deadline), args.workers, progress, tick)
                if finished or not args.chunked:  # in a chunked run the tiers move while waves are open, so repair and anchors wait for the last wave
                    rest = min(time.monotonic() + args.repair_seconds, call_deadline)
                    anchors_done = run_anchors(anchor_items, sample, rest, args.workers, progress.anchors, tick)
                    hard, repair_done = run_repair(prompts, sample, args.repair_n, rest, args.workers, tick)
                    rationalize_done = True
                    if args.rationalize_n:
                        before = Counter(sample.stats)
                        _, rationalize_done = run_rationalize(prompts, sample, args.rationalize_n, rest, args.workers, tick)
                        progress.rationalize_usd += sample.stats["usd"] - before["usd"]
                        progress.rationalize_requests += sample.stats["requests"] - before["requests"]
                    finished = finished and anchors_done and repair_done and rationalize_done
        persist()
    finally:
        if not args.chunked:
            stop_server(server)
        if vlog.is_file():
            shutil.copy2(vlog, logs_dir / "ft-nemotron-r3_harvest_vllm.log")
    sampling_s = round(progress.seconds + time.monotonic() - sampling_started, 1)
    requests = progress.carried + sample.stats

    if args.chunked and not finished:
        note = {"waves_done": progress.waves_done, "waves": len(waves), "server_up": up, "requests": requests["requests"], "api_errors": requests["api_errors"],
                "prompts_answered": sum(bool(p.samples) for p in prompts), "sampling_seconds": sampling_s}
        (out_dir / "harvest_progress_r3.json").write_text(json.dumps(note, indent=2) + "\n", encoding="utf-8")
        print(f"[r3_harvest] MORE: {json.dumps(note)}", flush=True)
        return EXIT_MORE
    if args.chunked:
        pidfile = args.work_dir / "vllm.pid"
        stop_pid(int(pidfile.read_text()) if pidfile.is_file() else 0)

    sampled = [p for p in prompts if p.tier]
    contrast = contrast_prompts(prompts)
    groups = [g for p in prompts if (g := grpo_group(p))]
    saturated = len(groups) < args.min_contrast_prompts
    anchors = anchor_rows(anchor_items, progress.anchors)
    manifest: dict[str, Any] = {
        "track": "ft-nemotron-r3", "suite": "netpolicy_guard", "pipeline": "simulator_verified_rejection_sampling_with_diagnostic_repair",
        "base_model": BASE_MODEL, "sampled_adapter": f"openrouter:{args.model}" if args.provider else R1_ADAPTER, "vllm_extra": args.vllm_extra, "seed": args.seed, "max_candidates": args.max_candidates,
        "winner_cap": args.winner_cap, "waves": progress.wave_stats, "prompts_built": len(prompts), "prompts_sampled": len(sampled),
        "tiers": dict(sorted(Counter(p.tier for p in sampled).items())), "by_family": family_table(prompts),
        "repair": {"zero_winner_prompts": hard, "requests": sum(p.repair_samples for p in prompts), "repaired_prompts": sum(bool(p.repaired) for p in prompts)},
        "anchors_kept": len(anchors), "contrast_prompts": contrast, "grpo_groups_built": len(groups), "min_contrast_prompts": args.min_contrast_prompts,
        "sampling_stats": dict(requests), "server_healthy_seconds": boot_s, "sampling_seconds": sampling_s, "chunked": args.chunked,
        "tokens_per_second": round(requests["completion_tokens"] / sampling_s, 1) if sampling_s else None,
        "verdict": "saturated" if saturated else "harvested",
    }
    rationalized = [p for p in prompts if p.rationalized]
    if any(p.rationalize_rejects or p.rationalized for p in prompts):
        manifest["rationalized"] = {
            "method": "reference_guided_context_distillation", "completion_format": "the policy block alone in the Round-1 answer format",
            "targets": len(rationalize_targets(prompts)), "prompts_rationalized": len(rationalized),
            "requests": progress.rationalize_requests, "usd": round(progress.rationalize_usd, 4),
            "answers": sum(len({policy_block(a) for a in p.rationalized}) for p in rationalized), "rejected": dict(sum((p.rationalize_rejects for p in prompts), Counter())),
            "hint_leaks_kept": 0, "synthetic_negatives": 0}
    if args.provider:
        manifest["openrouter"] = {"model": args.model, "max_usd": args.max_usd, "requests": requests["requests"], "usd": round(requests["usd"], 4), "capped_requests": requests["capped"],
                                  "providers": {k.removeprefix("provider_"): n for k, n in sorted(requests.items()) if k.startswith("provider_")}}
    if not saturated:
        rows = build_corpus(prompts, anchors, args.winner_cap)
        used = {r["task_id"] for r in rows} | {g["task_id"] for g in groups}
        write_jsonl(out_dir / "tasks_r3.jsonl", [t for t in [*(p.task for p in prompts), *anchor_items] if t["task_id"] in used])
        write_jsonl(out_dir / "sft_r3.jsonl", rows)
        write_jsonl(out_dir / "grpo_r3.jsonl", groups)
        manifest["dataset"] = validate_r3_corpus(out_dir / "sft_r3.jsonl", out_dir / "tasks_r3.jsonl", forbidden)
        manifest["dataset"]["sha256"] = hashlib.sha256((out_dir / "sft_r3.jsonl").read_bytes()).hexdigest()
        manifest["grpo"] = validate_r3_grpo(out_dir / "grpo_r3.jsonl", out_dir / "tasks_r3.jsonl", forbidden)
        manifest["grpo"]["sha256"] = hashlib.sha256((out_dir / "grpo_r3.jsonl").read_bytes()).hexdigest()
        manifest["precedence_pairs"] = pair_table(sampled, rows, groups)
        manifest["precedence"] = {label: {"prompts": sum(precedence_label(p.task["family"]) == label for p in sampled),
                                          "sft_rows": sum(precedence_label(r["family"]) == label for r in rows),
                                          "grpo_groups": manifest["grpo"].get(f"composition_{label}", 0)} for label in PRECEDENCE}
    manifest["total_wall_seconds"] = round(time.time() - started + progress.seconds * args.chunked, 1)
    (out_dir / "harvest_manifest_r3.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    if saturated:
        print(f"[r3_harvest] SATURATED: {len(groups)} prompts with both a verified answer and a real failure, {args.min_contrast_prompts} needed; "
              "nothing to train on, Round-1 stays", flush=True)
        return EXIT_SATURATED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
