"""Shared prompt schema, conversation fixtures, and task assembly for TemplateGuard."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

TEMPLATE_GUARD_SYSTEM_PROMPT = (
    "You are TemplateGuard, a Hugging Face transformers Jinja2 chat_template engineer.\n"
    "Given a wire-format specification and a buggy draft Jinja2 chat_template, output ONLY the repaired Jinja2 template inside a single ```jinja ... ``` fenced code block.\n"
    "Hard invariants verified automatically in jinja2.sandbox.ImmutableSandboxedEnvironment:\n"
    "1. Exact character-for-character rendering across single-turn, multi-turn, system, tool-call, tool-response, reasoning, and edge-case inputs.\n"
    "2. Exact whitespace control using {%- ... -%} and {{- ... -}} with no accidental stray spaces or newlines.\n"
    "3. Exact assistant token-masking spans using {%- generation -%}...{%- endgeneration -%} wrapping ONLY the specified assistant completion span (never system, user, tool, or open generation-prompt headers).\n"
    "4. Proper Jinja2 namespace() loop state where variables must persist across loop iterations.\n"
    "5. Proper tool_call arguments handling: serialize dict/mapping values with | tojson and emit string arguments verbatim without double-encoding.\n"
    "6. Strict role-order and schema validation using {{- raise_exception('...') -}} for every invalid sequence named in the spec.\n"
    "Output ONLY the ```jinja ... ``` block with no extra explanation."
)

_TOPICS = [
    ("Check cluster quota for project alpha.", "Quota is 84% utilized across 4 nodes.", "get_quota", {"project": "alpha", "region": "us-east"}, '{"used_pct": 84, "nodes": 4}'),
    ("Find failing shard in index orders_v3.", "Shard 2 has 3 corrupted segments.", "inspect_shard", {"index": "orders_v3", "shard": 2}, '{"corrupted": 3, "state": "yellow"}'),
    ("Summarize latency spike on gateway-7.", "P99 rose to 412 ms due to lock wait.", "query_metrics", {"host": "gateway-7", "window": "15m"}, '{"p99_ms": 412, "cause": "lock"}'),
    ("Fetch latest release tag for tokenizer-core.", "Latest stable release is v2.14.3.", "list_tags", {"repo": "tokenizer-core", "limit": 1}, '{"tag": "v2.14.3", "stable": true}'),
    ("Verify checksum of checkpoint step-400.", "Checksum matches manifest sha256.", "verify_hash", {"artifact": "step-400", "algo": "sha256"}, '{"match": true, "bytes": 1048576}'),
    ("Estimate memory for batch size 32.", "Peak allocation is 6.4 GiB.", "estimate_vram", {"batch": 32, "dtype": "bf16"}, '{"peak_gib": 6.4, "fits": true}'),
    ("Check replication lag on replica-west.", "Lag is 18 ms and healthy.", "replica_status", {"node": "replica-west"}, '{"lag_ms": 18, "ok": true}'),
    ("Lookup license header for module parser.", "Module uses Apache-2.0 license.", "read_license", {"module": "parser"}, '{"spdx": "Apache-2.0"}'),
]

_FOLLOWUPS = [
    ("Can we safely scale to 64?", "Yes, headroom allows 64 with 1.2 GiB spare.", "Need to verify memory headroom first."),
    ("Should we restart the worker now?", "Drain active jobs first, then restart.", "Checking whether draining is required."),
    ("Is any data migration needed?", "No schema change is required for this patch.", "Confirming backward compatibility."),
    ("What alert threshold should we set?", "Set warning at 250 ms and critical at 400 ms.", "Comparing against baseline p99."),
    ("Does this affect cold starts?", "Cold start latency increases by under 5 ms.", "Estimating initialization overhead."),
]

_SYSTEMS = [
    "You are a precise infrastructure assistant.",
    "You are a concise developer tool agent.",
    "Answer accurately and follow all tool schemas.",
    "You are an SRE copilot for distributed systems.",
    "You are a helpful Hugging Face engineering assistant.",
]


def build_standard_test_suite(
    rng: random.Random,
    *,
    bos_token: str = "",
    eos_token: str = "",
    include_tools: bool = True,
    include_thinking: bool = False,
    include_enable_thinking_toggle: bool = False,
    include_multimodal: bool = False,
    include_parallel_tools: bool = False,
    include_orphan_tool_raise: bool = True,
    include_consec_user_raise: bool = True,
    include_mid_system_raise: bool = True,
    include_assistant_first_raise: bool = False,
    include_documents: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic randomized test cases across Tiers 2, 3, 4, and 5."""
    t1 = _TOPICS[rng.randrange(len(_TOPICS))]
    t2 = _TOPICS[(rng.randrange(len(_TOPICS)) + 3) % len(_TOPICS)]
    f1 = _FOLLOWUPS[rng.randrange(len(_FOLLOWUPS))]
    sys_txt = _SYSTEMS[rng.randrange(len(_SYSTEMS))]

    tool_schema = [
        {
            "type": "function",
            "function": {
                "name": t1[2],
                "description": f"Run {t1[2]} diagnostics.",
                "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in t1[3]}},
            },
        }
    ]
    base_kw: dict[str, Any] = {"bos_token": bos_token, "eos_token": eos_token}

    # Tier 2: Basic single-turn cases
    basic: list[dict[str, Any]] = [
        {
            **base_kw,
            "name": "single_user_gen_true",
            "messages": [{"role": "user", "content": t1[0]}],
            "add_generation_prompt": True,
        },
        {
            **base_kw,
            "name": "single_user_assistant_gen_false",
            "messages": [
                {"role": "user", "content": t1[0]},
                {"role": "assistant", "content": t1[1]},
            ],
            "add_generation_prompt": False,
        },
        {
            **base_kw,
            "name": "system_user_assistant_gen_false",
            "messages": [
                {"role": "system", "content": sys_txt},
                {"role": "user", "content": t2[0]},
                {"role": "assistant", "content": t2[1]},
            ],
            "add_generation_prompt": False,
        },
    ]

    # Tier 3: Multi-turn, tools, thinking, multimodal
    multi: list[dict[str, Any]] = []

    if include_tools:
        # Dict arguments tool call + tool response + final assistant answer
        multi.append(
            {
                **base_kw,
                "name": "multiturn_tool_dict_args",
                "tools": tool_schema,
                "messages": [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": t1[0]},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_01",
                                "type": "function",
                                "function": {"name": t1[2], "arguments": t1[3]},
                            }
                        ],
                    },
                    {"role": "tool", "name": t1[2], "tool_call_id": "call_01", "content": t1[4]},
                    {"role": "assistant", "content": t1[1]},
                    {"role": "user", "content": f1[0]},
                ],
                "add_generation_prompt": True,
            }
        )
        # String JSON arguments tool call (must NOT be double-encoded!)
        multi.append(
            {
                **base_kw,
                "name": "multiturn_tool_str_args",
                "tools": tool_schema,
                "messages": [
                    {"role": "user", "content": t2[0]},
                    {
                        "role": "assistant",
                        "content": "Let me inspect that.",
                        "tool_calls": [
                            {
                                "id": "call_02",
                                "type": "function",
                                "function": {"name": t2[2], "arguments": json.dumps(t2[3], separators=(",", ":"))},
                            }
                        ],
                    },
                    {"role": "tool", "name": t2[2], "tool_call_id": "call_02", "content": t2[4]},
                    {"role": "assistant", "content": t2[1]},
                ],
                "add_generation_prompt": False,
            }
        )

    if include_parallel_tools:
        multi.append(
            {
                **base_kw,
                "name": "parallel_tool_responses",
                "tools": tool_schema,
                "messages": [
                    {"role": "user", "content": t1[0]},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": t1[2], "arguments": t1[3]}},
                            {"id": "c2", "type": "function", "function": {"name": t2[2], "arguments": t2[3]}},
                        ],
                    },
                    {"role": "tool", "name": t1[2], "tool_call_id": "c1", "content": t1[4]},
                    {"role": "tool", "name": t2[2], "tool_call_id": "c2", "content": t2[4]},
                    {"role": "assistant", "content": f"{t1[1]} {t2[1]}"},
                ],
                "add_generation_prompt": False,
            }
        )

    if include_thinking:
        multi.append(
            {
                **base_kw,
                "name": "thinking_history_strip_vs_current_keep",
                "messages": [
                    {"role": "user", "content": t1[0]},
                    {"role": "assistant", "content": f"<think>\nOld internal reasoning {rng.randint(10, 99)}.\n</think>\n{t1[1]}"},
                    {"role": "user", "content": f1[0]},
                    {"role": "assistant", "content": f"<think>\n{f1[2]}\n</think>\n{f1[1]}"},
                ],
                "add_generation_prompt": False,
            }
        )
        if include_enable_thinking_toggle:
            multi.append(
                {
                    **base_kw,
                    "name": "thinking_toggle_disabled",
                    "enable_thinking": False,
                    "messages": [
                        {"role": "system", "content": sys_txt},
                        {"role": "user", "content": t2[0]},
                    ],
                    "add_generation_prompt": True,
                }
            )
            multi.append(
                {
                    **base_kw,
                    "name": "thinking_toggle_enabled",
                    "enable_thinking": True,
                    "messages": [
                        {"role": "user", "content": t1[0]},
                        {"role": "assistant", "content": t1[1]},
                        {"role": "user", "content": f1[0]},
                    ],
                    "add_generation_prompt": True,
                }
            )

    if include_multimodal:
        multi.append(
            {
                **base_kw,
                "name": "multimodal_list_content",
                "messages": [
                    {"role": "system", "content": sys_txt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": t1[0]},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": t1[1]}]},
                    {"role": "user", "content": [{"type": "text", "text": f1[0]}, {"type": "image"}]},
                ],
                "add_generation_prompt": True,
            }
        )

    if include_documents:
        multi.append(
            {
                **base_kw,
                "name": "documents_in_system",
                "documents": [{"title": "Runbook A", "text": t1[1]}],
                "messages": [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": t1[0]},
                    {"role": "assistant", "content": t1[1]},
                ],
                "add_generation_prompt": False,
            }
        )

    # Guarantee at least 3 multi-turn cases
    if len(multi) < 3:
        multi.append(
            {
                **base_kw,
                "name": "two_turn_plain",
                "messages": [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": t1[0]},
                    {"role": "assistant", "content": t1[1]},
                    {"role": "user", "content": f1[0]},
                    {"role": "assistant", "content": f1[1]},
                ],
                "add_generation_prompt": False,
            }
        )

    # Tier 5: Adversarial edge cases & raise_exception guards
    adversarial: list[dict[str, Any]] = [
        {
            **base_kw,
            "name": "jinja_literal_injection_in_content",
            "expect_raise": False,
            "messages": [
                {"role": "user", "content": "Do not evaluate {{ 7 * 7 }} or {% set x = 1 %} here."},
                {"role": "assistant", "content": "Literal braces {{ ok }} preserved."},
            ],
            "add_generation_prompt": False,
        },
        {
            **base_kw,
            "name": "empty_tools_and_quotes",
            "expect_raise": False,
            "tools": [],
            "messages": [
                {"role": "user", "content": 'Quote "test" & line1\nline2'},
            ],
            "add_generation_prompt": True,
        },
    ]
    if include_mid_system_raise:
        adversarial.append(
            {
                **base_kw,
                "name": "raise_mid_conversation_system",
                "expect_raise": True,
                "messages": [
                    {"role": "user", "content": t1[0]},
                    {"role": "system", "content": "Late system prompt"},
                ],
                "add_generation_prompt": True,
            }
        )
    if include_consec_user_raise:
        adversarial.append(
            {
                **base_kw,
                "name": "raise_consecutive_user",
                "expect_raise": True,
                "messages": [
                    {"role": "user", "content": t1[0]},
                    {"role": "user", "content": t2[0]},
                ],
                "add_generation_prompt": True,
            }
        )
    if include_orphan_tool_raise:
        adversarial.append(
            {
                **base_kw,
                "name": "raise_orphan_tool",
                "expect_raise": True,
                "messages": [
                    {"role": "user", "content": t1[0]},
                    {"role": "tool", "name": t1[2], "tool_call_id": "call_x", "content": t1[4]},
                ],
                "add_generation_prompt": True,
            }
        )
    if include_assistant_first_raise:
        adversarial.append(
            {
                **base_kw,
                "name": "raise_assistant_first",
                "expect_raise": True,
                "messages": [
                    {"role": "assistant", "content": t1[1]},
                ],
                "add_generation_prompt": False,
            }
        )

    return {"basic": basic, "multi": multi, "adversarial": adversarial}


def compute_prompt_hash(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _dedent_template(src: str) -> str:
    return "\n".join(line.lstrip(" ") for line in src.splitlines())


def make_task_record(
    *,
    task_id: str,
    family: str,
    split: str,
    scenario_title: str,
    protocol_tokens: list[str],
    spec_text: str,
    buggy_template: str,
    gold_template: str,
    test_suite: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Assemble a canonical TemplateGuard task record."""
    buggy_template = _dedent_template(buggy_template)
    gold_template = _dedent_template(gold_template)
    user_msg = (
        f"Task: {scenario_title} (family: {family})\n\n"
        f"Wire-format specification:\n{spec_text.strip()}\n\n"
        f"Buggy draft Jinja2 chat_template:\n```jinja\n{buggy_template}\n```\n\n"
        "Repair all bugs so the template satisfies every rule in the specification.\n"
        "Output ONLY the repaired template inside a single ```jinja ... ``` code block."
    )
    prompt = [
        {"role": "system", "content": TEMPLATE_GUARD_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    gold_completion = f"```jinja\n{gold_template}\n```"
    return {
        "task_id": task_id,
        "family": family,
        "split": split,
        "scenario_title": scenario_title,
        "protocol_tokens": sorted(set(protocol_tokens)),
        "prompt_hash": compute_prompt_hash(prompt),
        "buggy_template": buggy_template,
        "gold_template": gold_template,
        "gold_completion": gold_completion,
        "test_suite": test_suite,
        "prompt": prompt,
    }
