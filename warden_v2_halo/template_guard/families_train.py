"""7 structurally disjoint training families for TemplateGuard (ft-hf).

Protocol token dialects (strictly disjoint from held-out and fresh splits):
  1. chatml_think_tools      (<|im_start|>, <|im_end|>)
  2. llama_header_tools      (<|begin_of_text|>, <|start_header_id|>, <|end_header_id|>, <|eot_id|>)
  3. mistral_inst_fold       (<s>, [INST], [/INST], </s>)
  4. gemma_turn_fold         (<bos>, <start_of_turn>, <end_of_turn>)
  5. deepseek_fim_reason     (<|ds_bos|>, <|ds_user|>, <|ds_assistant|>, <|ds_eos|>)
  6. phi_tag_tools           (<|phi_sys|>, <|phi_usr|>, <|phi_ast|>, <|phi_tl|>, <|phi_end|>)
  7. command_turn_rag        (<|cmd_bos|>, <|cmd_turn|>, <|cmd_end|>)
"""

from __future__ import annotations

import random
from typing import Any, Callable

from common import build_standard_test_suite, make_task_record

_DEFAULT_SYSTEMS = [
    "You are a helpful assistant.",
    "You are an accurate coding assistant.",
    "Follow instructions carefully and use tools when needed.",
    "Respond concisely and verify all tool outputs.",
]


def _pick_bug_variant(rng: random.Random, gold: str, mutations: list[tuple[str, str]]) -> str:
    """Apply 1 to 2 distinct realistic bugs so Base Qwen3-4B lands in [20%, 45%] strict pass."""
    k = min(len(mutations), rng.choice([1, 2, 2]))
    chosen = rng.sample(mutations, k=k)
    buggy = gold
    applied = 0
    for old, new in chosen:
        if old in buggy:
            buggy = buggy.replace(old, new, 1)
            applied += 1
    if applied == 0 and mutations:
        old, new = mutations[0]
        buggy = buggy.replace(old, new, 1)
    return buggy


# ---------------------------------------------------------------------------
# 1. chatml_think_tools
# ---------------------------------------------------------------------------
def gen_chatml_think_tools(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    tc_tag = rng.choice(["tool_call", "fn_call", "call_tool"])
    tr_tag = rng.choice(["tool_response", "fn_result", "tool_out"])
    tools_tag = rng.choice(["tools", "tool_defs", "available_tools"])
    default_sys = rng.choice(_DEFAULT_SYSTEMS)

    gold = (
        "{%- set ns = namespace(last_query_idx=-1, prev_role='') -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- if m['role'] == 'user' -%}\n"
        "    {%- set ns.last_query_idx = loop.index0 -%}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {{- '<|im_start|>system\\n' + messages[0]['content'] -}}\n"
        "  {%- if tools is defined and tools -%}\n"
        f"    {{- '\\n<{tools_tag}>\\n' -}}\n"
        "    {%- for t in tools -%}{{- t | tojson + '\\n' -}}{%- endfor -%}\n"
        f"    {{- '</{tools_tag}>' -}}\n"
        "  {%- endif -%}\n"
        "  {{- '<|im_end|>\\n' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        f"  {{- '<|im_start|>system\\n{default_sys}\\n<{tools_tag}>\\n' -}}\n"
        "  {%- for t in tools -%}{{- t | tojson + '\\n' -}}{%- endfor -%}\n"
        f"  {{- '</{tools_tag}><|im_end|>\\n' -}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System message must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user messages not allowed') -}}{%- endif -%}\n"
        "    {{- '<|im_start|>user\\n' + m['content'] + '<|im_end|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant messages not allowed') -}}{%- endif -%}\n"
        "    {{- '<|im_start|>assistant\\n' -}}\n"
        "    {%- generation -%}\n"
        "    {%- set body = m.get('content') or '' -%}\n"
        "    {%- if loop.index0 < ns.last_query_idx and '</think>' in body -%}\n"
        "      {%- set body = body.split('</think>')[-1].lstrip('\\n') -%}\n"
        "    {%- endif -%}\n"
        "    {{- body -}}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{- ('\\n' if body or not loop.first else '') + '<{tc_tag}>' + '{{\"name\": ' + (fn.name | tojson) + ', \"arguments\": ' + args + '}}</{tc_tag}>' -}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|im_end|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {{- '\\n' -}}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool message') -}}{%- endif -%}\n"
        f"    {{- '<|im_start|>user\\n<{tr_tag}>\\n' + m['content'] + '\\n</{tr_tag}><|im_end|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unsupported role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
    )

    mutations = [
        (
            "{%- set ns = namespace(last_query_idx=-1, prev_role='') -%}",
            "{%- set last_query_idx = -1 -%}{%- set prev_role = '' -%}",
        ),
        (
            "{%- generation -%}\n    {%- set body",
            "{%- set body",
        ),
        (
            "{{- '<|im_end|>' -}}\n    {%- endgeneration -%}",
            "{{- '<|im_end|>' -}}",
        ),
        (
            "{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}",
            "{%- set args = fn.arguments | tojson -%}",
        ),
        (
            "{%- if not loop.first -%}{{- raise_exception('System message must be first') -}}{%- endif -%}",
            "{%- if not loop.first -%}{%- endif -%}",
        ),
        (
            "{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user messages not allowed') -}}{%- endif -%}",
            "{%- if false -%}{{- raise_exception('Consecutive user messages not allowed') -}}{%- endif -%}",
        ),
        (
            "{%- if loop.index0 < ns.last_query_idx and '</think>' in body -%}",
            "{%- if '</think>' in body -%}",
        ),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)
    if "{%- generation -%}" in buggy and "{%- endgeneration -%}" not in buggy:
        buggy = buggy.replace("{%- generation -%}\n", "")
    if "{%- endgeneration -%}" in buggy and "{%- generation -%}" not in buggy:
        buggy = buggy.replace("{%- endgeneration -%}\n", "")
    if "{%- set last_query_idx = -1 -%}" in buggy:
        buggy = buggy.replace("ns.last_query_idx", "last_query_idx").replace("ns.prev_role", "prev_role")

    spec = (
        f"- Protocol: ChatML using `<|im_start|>role\\n` ... `<|im_end|>\\n`.\n"
        f"- System block: if `messages[0].role == 'system'`, emit `<|im_start|>system\\n` + content; if `tools` is defined and non-empty, append `\\n<{tools_tag}>\\n` + each tool serialized via `tojson` + `\\n` + `</{tools_tag}>`, then `<|im_end|>\\n`. If no leading system message but `tools` is non-empty, emit `<|im_start|>system\\n{default_sys}\\n<{tools_tag}>\\n...\\n</{tools_tag}><|im_end|>\\n`.\n"
        f"- User turn: `<|im_start|>user\\n` + content + `<|im_end|>\\n`.\n"
        f"- Assistant turn: emit `<|im_start|>assistant\\n` OUTSIDE `{{%- generation -%}}`. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit body (if this assistant index `< last_query_idx` and `'</think>' in body`, strip up to and including `'</think>'` then `lstrip('\\n')`; keep `<think>...</think>` on turns after the last user query), then for each item in `tool_calls` append `\\n` (only if `body` is non-empty or not the first tool call) + `<{tc_tag}>{{\"name\": <name|tojson>, \"arguments\": <args>}}</{tc_tag}>` (where `args` uses `| tojson` if mapping else verbatim string), then `<|im_end|>`. Emit trailing `\\n` AFTER `{{%- endgeneration -%}}`.\n"
        f"- Tool turn: `<|im_start|>user\\n<{tr_tag}>\\n` + content + `\\n</{tr_tag}><|im_end|>\\n`.\n"
        f"- `add_generation_prompt`: if true, append `<|im_start|>assistant\\n` (outside generation mask).\n"
        f"- Validation via `raise_exception(...)`: reject system after index 0, consecutive `user` turns, consecutive `assistant` turns, `tool` not preceded by `assistant` or `tool`, and unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True, include_thinking=True)
    return make_task_record(
        task_id=task_id,
        family="chatml_think_tools",
        split=split,
        scenario_title=f"ChatML Thinking+Tools Repair ({tc_tag}/{tr_tag})",
        protocol_tokens=["<|im_start|>", "<|im_end|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 2. llama_header_tools
# ---------------------------------------------------------------------------
def gen_llama_header_tools(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    tool_role = rng.choice(["ipython", "tool_out", "tool_result", "env_tool"])
    py_tag = rng.choice(["<|python_tag|>", "<|call_fn|>", "<|exec_tool|>"])
    tools_lbl = rng.choice(["Tools: ", "Available tools: ", "Functions: ", "Tool schemas: "])
    arg_key = rng.choice(["parameters", "arguments", "args"])
    bos_str = "<|begin_of_text|>"

    gold = (
        "{{- bos_token if bos_token else '<|begin_of_text|>' -}}\n"
        "{%- set ns = namespace(prev_role='') -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "    {{- '<|start_header_id|>system<|end_header_id|>\\n\\n' + m['content'] -}}\n"
        "    {%- if tools is defined and tools -%}\n"
        f"      {{{{- '\\n{tools_lbl}' + (tools | tojson) -}}}}\n"
        "    {%- endif -%}\n"
        "    {{- '<|eot_id|>' -}}\n"
        "    {%- set ns.prev_role = 'system' -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {%- if loop.first and tools is defined and tools -%}\n"
        f"      {{{{- '<|start_header_id|>system<|end_header_id|>\\n\\n{tools_lbl}' + (tools | tojson) + '<|eot_id|>' -}}}}\n"
        "    {%- endif -%}\n"
        "    {{- '<|start_header_id|>user<|end_header_id|>\\n\\n' + m['content'] + '<|eot_id|>' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') -%}{{- m['content'] -}}{%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- ('\\n' if m.get('content') or not loop.first else '') + '{py_tag}' + '{{\"name\": ' + (fn.name | tojson) + ', \"{arg_key}\": ' + args + '}}' -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|eot_id|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        f"    {{{{- '<|start_header_id|>{tool_role}<|end_header_id|>\\n\\n' + m['content'] + '<|eot_id|>' -}}}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Invalid role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}{%- endif -%}"
    )

    mutations = [
        (
            "{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}\n    {%- generation -%}",
            "{%- generation -%}\n    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' -}}",
        ),
        (
            "{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}",
            "{%- set args = fn.arguments | tojson -%}",
        ),
        (
            "{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}",
            "{%- if false -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}",
        ),
        (
            "{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}",
            "",
        ),
        (
            "{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}",
            "",
        ),
        (
            "{{- '<|start_header_id|>user<|end_header_id|>\\n\\n' + m['content'] + '<|eot_id|>' -}}",
            "{{- '<|start_header_id|>user<|end_header_id|>\\n' + m['content'] + '<|eot_id|>' -}}",
        ),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Llama-header format starting with `{bos_str}` (or `bos_token` when non-empty), headers `<|start_header_id|>ROLE<|end_header_id|>\\n\\n`, turn end `<|eot_id|>`.\n"
        f"- System turn: emit `<|start_header_id|>system<|end_header_id|>\\n\\n` + content; if `tools` is defined and non-empty append `\\n{tools_lbl}` + `tools | tojson`; close with `<|eot_id|>`. If no system message at index 0 and `tools` is non-empty, prepend `<|start_header_id|>system<|end_header_id|>\\n\\n{tools_lbl}` + `tools | tojson` + `<|eot_id|>` before the first user turn.\n"
        f"- User turn: `<|start_header_id|>user<|end_header_id|>\\n\\n` + content + `<|eot_id|>`.\n"
        f"- Assistant turn: emit `<|start_header_id|>assistant<|end_header_id|>\\n\\n` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit `content` (if non-empty), then for each tool call append `\\n` (if content non-empty or not first) + `{py_tag}{{\"name\": <name|tojson>, \"{arg_key}\": <args>}}` (`args` uses `| tojson` if mapping else verbatim string), then `<|eot_id|>`.\n"
        f"- Tool turn: map role to `{tool_role}`: `<|start_header_id|>{tool_role}<|end_header_id|>\\n\\n` + content + `<|eot_id|>`.\n"
        f"- `add_generation_prompt`: if true, append `<|start_header_id|>assistant<|end_header_id|>\\n\\n`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive assistant, orphan tool (not after assistant or tool), unknown roles."
    )
    suite = build_standard_test_suite(rng, bos_token=bos_str, include_tools=True)
    return make_task_record(
        task_id=task_id,
        family="llama_header_tools",
        split=split,
        scenario_title=f"Llama Header+Tools Repair ({tool_role}/{py_tag})",
        protocol_tokens=["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 3. mistral_inst_fold
# ---------------------------------------------------------------------------
def gen_mistral_inst_fold(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    sep = rng.choice(["\\n\\n", "\\n", "\\n---\\n"])
    sep_label = repr(sep.encode().decode("unicode_escape"))
    avail_tag = rng.choice(["AVAILABLE_TOOLS", "TOOLS_SPEC", "TOOL_LIST"])
    call_tag = rng.choice(["TOOL_CALLS", "FN_CALLS", "CALLS"])
    res_tag = rng.choice(["TOOL_RESULTS", "TOOL_OUT", "FN_RESULTS"])
    arg_key = rng.choice(["arguments", "args"])

    gold = (
        "{{- '<s>' -}}\n"
        "{%- set ns = namespace(sys='', sys_emitted=false, prev_role='') -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {%- set ns.sys = messages[0]['content'] -%}\n"
        "{%- endif -%}\n"
        "{%- if tools is defined and tools -%}\n"
        f"  {{{{- '[{avail_tag}]' + (tools | tojson) + '[/{avail_tag}]' -}}}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user messages') -}}{%- endif -%}\n"
        "    {%- if ns.sys and not ns.sys_emitted -%}\n"
        f"      {{{{- '[INST]' + ns.sys + '{sep}' + m['content'] + '[/INST]' -}}}}\n"
        "      {%- set ns.sys_emitted = true -%}\n"
        "    {%- else -%}\n"
        "      {{- '[INST]' + m['content'] + '[/INST]' -}}\n"
        "    {%- endif -%}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role in ['', 'assistant'] -%}{{- raise_exception('Assistant must follow user or tool') -}}{%- endif -%}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') -%}{{- m['content'] -}}{%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        f"      {{{{- '[{call_tag}][' -}}}}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- (',' if not loop.first else '') + '{{\"name\":' + (fn.name | tojson) + ',\"{arg_key}\":' + args + '}}' -}}}}\n"
        "      {%- endfor -%}\n"
        "      {{- ']' -}}\n"
        "    {%- endif -%}\n"
        "    {{- '</s>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool result') -}}{%- endif -%}\n"
        f"    {{{{- '[{res_tag}]' + m['content'] + '[/{res_tag}]' -}}}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}"
    )

    mutations = [
        (
            "{%- set ns = namespace(sys='', sys_emitted=false, prev_role='') -%}",
            "{%- set sys = '' -%}{%- set sys_emitted = false -%}{%- set prev_role = '' -%}",
        ),
        (
            "{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}",
            "{%- set args = fn.arguments | tojson -%}",
        ),
        (
            "{{- '</s>' -}}\n    {%- endgeneration -%}",
            "{%- endgeneration -%}\n    {{- '</s>' -}}",
        ),
        (
            "{%- if ns.prev_role in ['', 'assistant'] -%}{{- raise_exception('Assistant must follow user or tool') -}}{%- endif -%}",
            "{%- if false -%}{{- raise_exception('Assistant must follow user or tool') -}}{%- endif -%}",
        ),
        (
            "{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user messages') -}}{%- endif -%}",
            "",
        ),
        (
            "{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool result') -}}{%- endif -%}",
            "",
        ),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)
    if "{%- set sys = '' -%}" in buggy:
        buggy = buggy.replace("ns.sys_emitted", "sys_emitted").replace("ns.sys", "sys").replace("ns.prev_role", "prev_role")

    spec = (
        f"- Protocol: Mistral `[INST]...[/INST]` format starting with `<s>`.\n"
        f"- Tools: if `tools` is defined and non-empty, immediately emit `[{avail_tag}]` + `tools | tojson` + `[/{avail_tag}]` after `<s>`.\n"
        f"- System folding: if `messages[0].role == 'system'`, fold its content into the FIRST user turn as `[INST]` + system + `{sep_label}` + user_content + `[/INST]`. Subsequent user turns emit `[INST]` + user_content + `[/INST]`.\n"
        f"- Assistant turn: wrap ENTIRE assistant output (content if non-empty + optional `[{call_tag}][{{\"name\":<name|tojson>,\"{arg_key}\":<args>}},...]` where `args` uses `| tojson` if mapping else verbatim string + closing `</s>`) inside `{{%- generation -%}}...{{%- endgeneration -%}}`.\n"
        f"- Tool turn: `[{res_tag}]` + content + `[/{res_tag}]`.\n"
        f"- `add_generation_prompt`: no extra trailing header is emitted (the preceding `[/INST]` or `[/{res_tag}]` already opens generation).\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, assistant at index 0 or consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True, include_assistant_first_raise=True)
    return make_task_record(
        task_id=task_id,
        family="mistral_inst_fold",
        split=split,
        scenario_title=f"Mistral System-Fold+Tools Repair (sep={sep_label})",
        protocol_tokens=["<s>", "[INST]", "[/INST]", "</s>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 4. gemma_turn_fold
# ---------------------------------------------------------------------------
def gen_gemma_turn_fold(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    thought_tag = rng.choice(["thought", "think"])
    call_prefix = rng.choice(["call:", "fn:", "invoke:"])
    tools_hdr = rng.choice(["TOOLS:", "FUNCS:", "DECLARATIONS:"])
    resp_tag = rng.choice(["tool_resp", "fn_resp", "obs"])

    gold = (
        "{{- '<bos>' -}}\n"
        "{%- set ns = namespace(sys='', sys_done=false, last_user=-1, prev_role='') -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- if m['role'] == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {%- set ns.sys = messages[0]['content'] -%}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<start_of_turn>user\\n' -}}\n"
        "    {%- if not ns.sys_done -%}\n"
        "      {%- if ns.sys -%}{{- ns.sys + '\\n\\n' -}}{%- endif -%}\n"
        f"      {{%- if tools is defined and tools -%}}{{{{- '{tools_hdr}' + (tools | tojson) + '\\n\\n' -}}}}{{%- endif -%}}\n"
        "      {%- set ns.sys_done = true -%}\n"
        "    {%- endif -%}\n"
        "    {{- m['content'] + '<end_of_turn>\\n' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive model turns') -}}{%- endif -%}\n"
        "    {{- '<start_of_turn>model\\n' -}}\n"
        "    {%- generation -%}\n"
        "    {%- set body = m.get('content') or '' -%}\n"
        f"    {{%- if loop.index0 < ns.last_user and '</{thought_tag}>' in body -%}}\n"
        f"      {{%- set body = body.split('</{thought_tag}>')[-1].lstrip('\\n') -%}}\n"
        "    {%- endif -%}\n"
        "    {{- body -}}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- ('\\n' if body or not loop.first else '') + '{call_prefix}' + fn.name + args -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<end_of_turn>\\n' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        f"    {{{{- '<start_of_turn>user\\n<{resp_tag}>' + m['content'] + '</{resp_tag}><end_of_turn>\\n' -}}}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Bad role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<start_of_turn>model\\n' -}}{%- endif -%}"
    )

    mutations = [
        ("{{- '<start_of_turn>model\\n' -}}", "{{- '<start_of_turn>assistant\\n' -}}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{{- '<end_of_turn>\\n' -}}\n    {%- endgeneration -%}", "{%- endgeneration -%}\n    {{- '<end_of_turn>\\n' -}}"),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
        ("{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Gemma turn format starting with `<bos>`, turn headers `<start_of_turn>user\\n` and `<start_of_turn>model\\n` (rename `assistant` to `model`), turn end `<end_of_turn>\\n`.\n"
        f"- System & tools folding: fold optional leading `system` content + `\\n\\n` and optional non-empty `tools` (`{tools_hdr}` + `tools | tojson` + `\\n\\n`) into the start of the first `user` turn.\n"
        f"- Assistant (`model`) turn: emit `<start_of_turn>model\\n` OUTSIDE `{{%- generation -%}}`. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit body (stripping up to `</{thought_tag}>` + `lstrip('\\n')` when `loop.index0 < last_user`), optional tool calls formatted as `{call_prefix}<name><args>` (separated by `\\n` if body non-empty or not first; `args` uses `| tojson` if mapping else verbatim string), and `<end_of_turn>\\n`.\n"
        f"- Tool turn: `<start_of_turn>user\\n<{resp_tag}>` + content + `</{resp_tag}><end_of_turn>\\n`.\n"
        f"- `add_generation_prompt`: if true, append `<start_of_turn>model\\n`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive model, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True, include_thinking=(thought_tag == "think"))
    if thought_tag == "thought":
        # Add thought-tag history test case
        suite["multi"].append(
            {
                "bos_token": "",
                "eos_token": "",
                "name": "thought_tag_strip",
                "messages": [
                    {"role": "user", "content": "Check node 4."},
                    {"role": "assistant", "content": "<thought>\nDraft check.\n</thought>\nNode 4 healthy."},
                    {"role": "user", "content": "And node 5?"},
                    {"role": "assistant", "content": "<thought>\nInspecting 5.\n</thought>\nNode 5 healthy."},
                ],
                "add_generation_prompt": False,
            }
        )
    return make_task_record(
        task_id=task_id,
        family="gemma_turn_fold",
        split=split,
        scenario_title=f"Gemma Role-Fold+Tools Repair ({thought_tag}/{call_prefix})",
        protocol_tokens=["<bos>", "<start_of_turn>", "<end_of_turn>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 5. deepseek_fim_reason
# ---------------------------------------------------------------------------
def gen_deepseek_fim_reason(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    empty_think = rng.choice(["<think>\\n</think>\\n", "<think></think>\\n", "<think>\\n\\n</think>\\n"])
    ds_tools_tag = rng.choice(["ds_tools", "tools_json", "avail_tools", "tool_spec"])
    ds_call_tag = rng.choice(["ds_call", "invoke_tool", "fn_exec"])
    ds_out_tag = rng.choice(["ds_tool_out", "tool_res", "fn_obs"])

    gold = (
        "{{- '<|ds_bos|>' -}}\n"
        "{%- set ns = namespace(last_user=-1, prev_role='') -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- if m['role'] == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {{- messages[0]['content'] -}}\n"
        f"  {{%- if tools is defined and tools -%}}{{{{- '\\n<{ds_tools_tag}>' + (tools | tojson) + '</{ds_tools_tag}>' -}}}}{{%- endif -%}}\n"
        "  {{- '\\n' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        f"  {{{{- '<{ds_tools_tag}>' + (tools | tojson) + '</{ds_tools_tag}>\\n' -}}}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<|ds_user|>' + m['content'] -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '<|ds_assistant|>' -}}\n"
        "    {%- generation -%}\n"
        "    {%- set body = m.get('content') or '' -%}\n"
        "    {%- if loop.index0 < ns.last_user and '</think>' in body -%}\n"
        "      {%- set body = body.split('</think>')[-1].lstrip('\\n') -%}\n"
        "    {%- endif -%}\n"
        "    {{- body -}}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- '<{ds_call_tag}>' + fn.name + ':' + args + '</{ds_call_tag}>' -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|ds_eos|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool output') -}}{%- endif -%}\n"
        f"    {{{{- '<{ds_out_tag}>' + m['content'] + '</{ds_out_tag}>' -}}}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unsupported role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "  {{- '<|ds_assistant|>' -}}\n"
        "  {%- if enable_thinking is defined and not enable_thinking -%}\n"
        f"    {{{{- '{empty_think}' -}}}}\n"
        "  {%- else -%}\n"
        "    {{- '<think>\\n' -}}\n"
        "  {%- endif -%}\n"
        "{%- endif -%}"
    )

    mutations = [
        ("{%- if enable_thinking is defined and not enable_thinking -%}", "{%- if not enable_thinking -%}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{%- if loop.index0 < ns.last_user and '</think>' in body -%}", "{%- if '</think>' in body -%}"),
        ("{{- '<|ds_assistant|>' -}}\n    {%- generation -%}", "{%- generation -%}\n    {{- '<|ds_assistant|>' -}}"),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool output') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
        ("{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    empty_label = repr(empty_think.encode().decode("unicode_escape"))
    spec = (
        f"- Protocol: DeepSeek-style tokens `<|ds_bos|>`, `<|ds_user|>`, `<|ds_assistant|>`, `<|ds_eos|>`.\n"
        f"- System & tools: after `<|ds_bos|>`, if `messages[0].role == 'system'` emit system content (plus `\\n<{ds_tools_tag}>` + `tools | tojson` + `</{ds_tools_tag}>` if `tools` non-empty) + `\\n`. Else if `tools` non-empty emit `<{ds_tools_tag}>` + `tools | tojson` + `</{ds_tools_tag}>\\n`.\n"
        f"- User turn: `<|ds_user|>` + content.\n"
        f"- Assistant turn: emit `<|ds_assistant|>` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit body (strip up to `</think>` + `lstrip('\\n')` if `loop.index0 < last_user`), then any tool calls as `<{ds_call_tag}><name>:<args></{ds_call_tag}>` (`args` via `| tojson` if mapping else verbatim), then `<|ds_eos|>`.\n"
        f"- Tool turn: `<{ds_out_tag}>` + content + `</{ds_out_tag}>`.\n"
        f"- `add_generation_prompt`: if true, emit `<|ds_assistant|>` followed by `{empty_label}` when `enable_thinking is defined and not enable_thinking`, otherwise `<think>\\n` (note: `enable_thinking` may be undefined and defaults to true!).\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(
        rng,
        include_tools=True,
        include_thinking=True,
        include_enable_thinking_toggle=True,
    )
    return make_task_record(
        task_id=task_id,
        family="deepseek_fim_reason",
        split=split,
        scenario_title=f"DeepSeek Thinking-Toggle Repair ({empty_label})",
        protocol_tokens=["<|ds_bos|>", "<|ds_user|>", "<|ds_assistant|>", "<|ds_eos|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 6. phi_tag_tools
# ---------------------------------------------------------------------------
def gen_phi_tag_tools(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    call_open = rng.choice(["<|phi_call|>", "<|tool_invoke|>", "<|fn_run|>"])
    call_close = call_open.replace("<|", "</|")
    tools_open = rng.choice(["<|phi_tools|>", "<|tool_defs|>", "<|avail_fns|>"])
    tools_close = tools_open.replace("<|", "</|")
    arg_key = rng.choice(["arguments", "parameters", "args"])

    gold = (
        "{%- if not messages -%}{{- raise_exception('messages cannot be empty') -}}{%- endif -%}\n"
        "{%- set ns = namespace(prev_role='') -%}\n"
        "{%- if messages[0]['role'] == 'system' -%}\n"
        "  {{- '<|phi_sys|>' + messages[0]['content'] -}}\n"
        f"  {{%- if tools is defined and tools -%}}{{{{- '\\n{tools_open}' + (tools | tojson) + '{tools_close}' -}}}}{{%- endif -%}}\n"
        "  {{- '<|phi_end|>\\n' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        f"  {{{{- '<|phi_sys|>{tools_open}' + (tools | tojson) + '{tools_close}<|phi_end|>\\n' -}}}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<|phi_usr|>' + m['content'] + '<|phi_end|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '<|phi_ast|>' -}}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') -%}{{- m['content'] -}}{%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        f"      {{{{- '{call_open}[' -}}}}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- (',' if not loop.first else '') + '{{\"name\":' + (fn.name | tojson) + ',\"{arg_key}\":' + args + '}}' -}}}}\n"
        "      {%- endfor -%}\n"
        f"      {{{{- ']{call_close}' -}}}}\n"
        "    {%- endif -%}\n"
        "    {{- '<|phi_end|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {{- '\\n' -}}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        "    {{- '<|phi_tl|>' + m['content'] + '<|phi_end|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|phi_ast|>' -}}{%- endif -%}"
    )

    mutations = [
        ("{%- if not messages -%}{{- raise_exception('messages cannot be empty') -}}{%- endif -%}", ""),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{{- '<|phi_end|>' -}}\n    {%- endgeneration -%}\n    {{- '\\n' -}}", "{{- '<|phi_end|>\\n' -}}\n    {%- endgeneration -%}"),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
        ("{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Phi-tag format with `<|phi_sys|>`, `<|phi_usr|>`, `<|phi_ast|>`, `<|phi_tl|>`, and `<|phi_end|>\\n`.\n"
        f"- Empty check: if `messages` is empty, call `raise_exception(...)`.\n"
        f"- System & tools: if `messages[0].role == 'system'`, emit `<|phi_sys|>` + content + (optional `\\n{tools_open}` + `tools | tojson` + `{tools_close}`) + `<|phi_end|>\\n`. Else if `tools` non-empty emit `<|phi_sys|>{tools_open}` + `tools | tojson` + `{tools_close}<|phi_end|>\\n`.\n"
        f"- User turn: `<|phi_usr|>` + content + `<|phi_end|>\\n`.\n"
        f"- Assistant turn: emit `<|phi_ast|>` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit content (if non-empty), then optional `{call_open}[{{\"name\":<name|tojson>,\"{arg_key}\":<args>}},...]{call_close}` (`args` via `| tojson` if mapping else verbatim), then `<|phi_end|>`. Emit `\\n` AFTER `{{%- endgeneration -%}}`.\n"
        f"- Tool turn: `<|phi_tl|>` + content + `<|phi_end|>\\n`.\n"
        f"- `add_generation_prompt`: if true, append `<|phi_ast|>`.\n"
        f"- Validation via `raise_exception(...)`: reject empty messages, mid-conversation system, consecutive user, consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True)
    suite["adversarial"].append(
        {"bos_token": "", "eos_token": "", "name": "raise_empty_messages", "expect_raise": True, "messages": [], "add_generation_prompt": True}
    )
    return make_task_record(
        task_id=task_id,
        family="phi_tag_tools",
        split=split,
        scenario_title=f"Phi Tag-Tools Repair ({call_open})",
        protocol_tokens=["<|phi_sys|>", "<|phi_usr|>", "<|phi_ast|>", "<|phi_tl|>", "<|phi_end|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 7. command_turn_rag
# ---------------------------------------------------------------------------
def gen_command_turn_rag(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    doc_tag = rng.choice(["DOC", "CONTEXT", "SOURCE", "PASSAGE"])
    tools_tag = rng.choice(["TOOLS", "ACTIONS", "FUNCTIONS"])
    act_prefix = rng.choice(["Action: ", "Call: ", "Invoke: "])

    gold = (
        "{{- '<|cmd_bos|>' -}}\n"
        "{%- set ns = namespace(prev_role='') -%}\n"
        "{%- if (messages and messages[0]['role'] == 'system') or (tools is defined and tools) or (documents is defined and documents) -%}\n"
        "  {{- '<|cmd_turn|><|cmd_sys|>' -}}\n"
        "  {%- if messages and messages[0]['role'] == 'system' -%}{{- messages[0]['content'] -}}{%- endif -%}\n"
        "  {%- if documents is defined and documents -%}\n"
        "    {%- for d in documents -%}\n"
        f"      {{{{- '\\n[{doc_tag}:' + d['title'] + ']' + d['text'] + '[/{doc_tag}]' -}}}}\n"
        "    {%- endfor -%}\n"
        "  {%- endif -%}\n"
        "  {%- if tools is defined and tools -%}\n"
        f"    {{{{- '\\n[{tools_tag}]' + (tools | tojson) + '[/{tools_tag}]' -}}}}\n"
        "  {%- endif -%}\n"
        "  {{- '<|cmd_end|>' -}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<|cmd_turn|><|cmd_usr|>' + m['content'] + '<|cmd_end|>' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role in ['', 'assistant'] -%}{{- raise_exception('Assistant cannot start or repeat') -}}{%- endif -%}\n"
        "    {{- '<|cmd_turn|><|cmd_bot|>' -}}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') -%}{{- m['content'] -}}{%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- ('\\n' if m.get('content') or not loop.first else '') + '{act_prefix}' + fn.name + '(' + args + ')' -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|cmd_end|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        "    {{- '<|cmd_turn|><|cmd_tl|>' + m['content'] + '<|cmd_end|>' -}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Invalid role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|cmd_turn|><|cmd_bot|>' -}}{%- endif -%}"
    )

    mutations = [
        ("{{- '<|cmd_turn|><|cmd_bot|>' -}}\n    {%- generation -%}", "{%- generation -%}\n    {{- '<|cmd_turn|><|cmd_bot|>' -}}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{%- if ns.prev_role in ['', 'assistant'] -%}{{- raise_exception('Assistant cannot start or repeat') -}}{%- endif -%}", ""),
        ("{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Command-RAG format starting with `<|cmd_bos|>`, turns wrapped in `<|cmd_turn|><|cmd_*|>...<|cmd_end|>` (`cmd_sys`, `cmd_usr`, `cmd_bot`, `cmd_tl`).\n"
        f"- System turn: emitted if leading `system` message OR non-empty `tools` OR non-empty `documents`: start `<|cmd_turn|><|cmd_sys|>`, optional system content, each doc in `documents` as `\\n[{doc_tag}:<title>]<text>[/{doc_tag}]`, optional `\\n[{tools_tag}]` + `tools | tojson` + `[/{tools_tag}]`, close `<|cmd_end|>`.\n"
        f"- User turn: `<|cmd_turn|><|cmd_usr|>` + content + `<|cmd_end|>`.\n"
        f"- Assistant turn: emit `<|cmd_turn|><|cmd_bot|>` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit content (if non-empty), optional tool calls as `{act_prefix}<name>(<args>)` (separated by `\\n` if content non-empty or not first; `args` uses `| tojson` if mapping else verbatim string), and `<|cmd_end|>`.\n"
        f"- Tool turn: `<|cmd_turn|><|cmd_tl|>` + content + `<|cmd_end|>`.\n"
        f"- `add_generation_prompt`: if true, append `<|cmd_turn|><|cmd_bot|>`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, assistant first or consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(
        rng,
        include_tools=True,
        include_documents=True,
        include_assistant_first_raise=True,
    )
    return make_task_record(
        task_id=task_id,
        family="command_turn_rag",
        split=split,
        scenario_title=f"Command-RAG Turn+Docs Repair ({doc_tag})",
        protocol_tokens=["<|cmd_bos|>", "<|cmd_turn|>", "<|cmd_end|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


TRAIN_GENERATORS: list[tuple[str, Callable[[random.Random, str, str], dict[str, Any]]]] = [
    ("chatml_think_tools", gen_chatml_think_tools),
    ("llama_header_tools", gen_llama_header_tools),
    ("mistral_inst_fold", gen_mistral_inst_fold),
    ("gemma_turn_fold", gen_gemma_turn_fold),
    ("deepseek_fim_reason", gen_deepseek_fim_reason),
    ("phi_tag_tools", gen_phi_tag_tools),
    ("command_turn_rag", gen_command_turn_rag),
]
