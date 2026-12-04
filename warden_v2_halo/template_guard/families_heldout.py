"""5 structurally disjoint held-out families for TemplateGuard (ft-hf).

Protocol token dialects (strictly disjoint from train and fresh splits):
  8.  harmony_channel_tools        (<|h_start|>, <|h_msg|>, <|h_end|>, <|h_chan|>)
  9.  granite_role_json            (<|start_of_role|>, <|end_of_role|>, <|end_of_text|>)
  10. zephyr_xml_multimodal        (<|z_sys|>, <|z_usr|>, <|z_ast|>, <|z_tl|>, <|z_eot|>)
  11. nemotron_reasoning_budget    (<extra_id_0>, <extra_id_1>, <extra_id_2>)
  12. falcon_bracket_parallel_tools (<|f_bos|>, [|f_sys|], [|f_usr|], [|f_ast|], [|f_tl|], [|f_end|])
"""

from __future__ import annotations

import random
from typing import Any, Callable

from common import build_standard_test_suite, make_task_record
from families_train import _pick_bug_variant


# ---------------------------------------------------------------------------
# 8. harmony_channel_tools
# ---------------------------------------------------------------------------
def gen_harmony_channel_tools(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    chan_think = rng.choice(["analysis", "reasoning", "deliberation"])
    chan_final = rng.choice(["final", "answer", "response"])
    tools_hdr = rng.choice(["# Tools", "## Functions", "AVAILABLE_TOOLS:"])
    ns_prefix = rng.choice(["functions.", "tools.", "api."])

    gold = (
        "{%- set ns = namespace(last_user=-1, prev_role='') -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- if m['role'] == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {{- '<|h_start|>system<|h_msg|>' + messages[0]['content'] -}}\n"
        f"  {{%- if tools is defined and tools -%}}{{{{- '\\n{tools_hdr}\\n' + (tools | tojson) -}}}}{{%- endif -%}}\n"
        "  {{- '<|h_end|>' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        f"  {{{{- '<|h_start|>system<|h_msg|>{tools_hdr}\\n' + (tools | tojson) + '<|h_end|>' -}}}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<|h_start|>user<|h_msg|>' + m['content'] + '<|h_end|>' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '<|h_start|>assistant' -}}\n"
        "    {%- generation -%}\n"
        "    {%- set body = m.get('content') or '' -%}\n"
        "    {%- if '</think>' in body -%}\n"
        "      {%- set th = body.split('</think>')[0].replace('<think>', '').strip() -%}\n"
        "      {%- set fin = body.split('</think>')[-1].lstrip('\\n') -%}\n"
        "      {%- if loop.index0 > ns.last_user and th -%}\n"
        f"        {{{{- '<|h_chan|>{chan_think}<|h_msg|>' + th + '<|h_end|><|h_start|>assistant' -}}}}\n"
        "      {%- endif -%}\n"
        f"      {{{{- '<|h_chan|>{chan_final}<|h_msg|>' + fin -}}}}\n"
        "    {%- elif body -%}\n"
        f"      {{{{- '<|h_chan|>{chan_final}<|h_msg|>' + body -}}}}\n"
        "    {%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- '<|h_chan|>call to={ns_prefix}' + fn.name + '<|h_msg|>' + args -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|h_end|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        f"    {{{{- '<|h_start|>{ns_prefix}' + (m.get('name') or 'tool') + '<|h_msg|>' + m['content'] + '<|h_end|>' -}}}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|h_start|>assistant' -}}{%- endif -%}"
    )

    mutations = [
        ("{{- '<|h_start|>assistant' -}}\n    {%- generation -%}", "{%- generation -%}\n    {{- '<|h_start|>assistant' -}}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{%- if loop.index0 > ns.last_user and th -%}", "{%- if th -%}"),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
        ("{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Harmony-channel format with `<|h_start|>`, `<|h_chan|>`, `<|h_msg|>`, `<|h_end|>`.\n"
        f"- System & tools: if `messages[0].role == 'system'`, emit `<|h_start|>system<|h_msg|>` + content + (optional `\\n{tools_hdr}\\n` + `tools | tojson`) + `<|h_end|>`. Else if `tools` non-empty emit `<|h_start|>system<|h_msg|>{tools_hdr}\\n` + `tools | tojson` + `<|h_end|>`.\n"
        f"- User turn: `<|h_start|>user<|h_msg|>` + content + `<|h_end|>`.\n"
        f"- Assistant turn: emit `<|h_start|>assistant` OUTSIDE `{{%- generation -%}}`. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`:\n"
        f"  - If `'</think>' in body`: split `th = body.split('</think>')[0].replace('<think>', '').strip()` and `fin = body.split('</think>')[-1].lstrip('\\n')`. Only when `loop.index0 > last_user` and `th` is non-empty, emit `<|h_chan|>{chan_think}<|h_msg|>` + `th` + `<|h_end|><|h_start|>assistant`. Then emit `<|h_chan|>{chan_final}<|h_msg|>` + `fin`.\n"
        f"  - Else if `body` is non-empty, emit `<|h_chan|>{chan_final}<|h_msg|>` + `body`.\n"
        f"  - For each tool call, emit `<|h_chan|>call to={ns_prefix}<name><|h_msg|><args>` (`args` via `| tojson` if mapping else verbatim).\n"
        f"  - Close with `<|h_end|>` inside generation mask.\n"
        f"- Tool turn: `<|h_start|>{ns_prefix}` + `(m.get('name') or 'tool')` + `<|h_msg|>` + content + `<|h_end|>`.\n"
        f"- `add_generation_prompt`: if true, append `<|h_start|>assistant`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True, include_thinking=True)
    return make_task_record(
        task_id=task_id,
        family="harmony_channel_tools",
        split=split,
        scenario_title=f"Harmony Dual-Channel Repair ({chan_think}/{chan_final})",
        protocol_tokens=["<|h_start|>", "<|h_msg|>", "<|h_end|>", "<|h_chan|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 9. granite_role_json
# ---------------------------------------------------------------------------
def gen_granite_role_json(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    tool_resp_role = rng.choice(["tool_response", "tool_result", "fn_output"])
    tools_role = rng.choice(["available_tools", "tools", "tool_catalog"])
    call_tag = rng.choice(["<|tool_call|>", "<|granite_call|>", "<|call_list|>"])
    arg_key = rng.choice(["arguments", "args"])

    gold = (
        "{%- set ns = namespace(prev_role='') -%}\n"
        "{%- if tools is defined and tools -%}\n"
        f"  {{{{- '<|start_of_role|>{tools_role}<|end_of_role|>' + (tools | tojson) + '<|end_of_text|>\\n' -}}}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "    {{- '<|start_of_role|>system<|end_of_role|>' + m['content'] + '<|end_of_text|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'system' -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<|start_of_role|>user<|end_of_role|>' + m['content'] + '<|end_of_text|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '<|start_of_role|>assistant<|end_of_role|>' -}}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') -%}{{- m['content'] -}}{%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        f"      {{{{- '{call_tag}[' -}}}}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- (',' if not loop.first else '') + '{{\"name\":' + (fn.name | tojson) + ',\"{arg_key}\":' + args + '}}' -}}}}\n"
        "      {%- endfor -%}\n"
        "      {{- ']' -}}\n"
        "    {%- endif -%}\n"
        "    {{- '<|end_of_text|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {{- '\\n' -}}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool response') -}}{%- endif -%}\n"
        f"    {{{{- '<|start_of_role|>{tool_resp_role}<|end_of_role|>' + m['content'] + '<|end_of_text|>\\n' -}}}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Invalid role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|start_of_role|>assistant<|end_of_role|>' -}}{%- endif -%}"
    )

    mutations = [
        ("{{- '<|end_of_text|>' -}}\n    {%- endgeneration -%}\n    {{- '\\n' -}}", "{{- '<|end_of_text|>\\n' -}}\n    {%- endgeneration -%}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool response') -}}{%- endif -%}", ""),
        ("{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}", ""),
        (f"{{{{- '<|start_of_role|>{tool_resp_role}<|end_of_role|>' + m['content'] + '<|end_of_text|>\\n' -}}}}" if False else f"{{- '<|start_of_role|>{tool_resp_role}<|end_of_role|>' + m['content'] + '<|end_of_text|>\\n' -}}", "{{- '<|start_of_role|>tool<|end_of_role|>' + m['content'] + '<|end_of_text|>\\n' -}}"),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Granite role tags `<|start_of_role|>ROLE<|end_of_role|>` ... `<|end_of_text|>\\n`.\n"
        f"- Tools block: if `tools` is defined and non-empty, emit `<|start_of_role|>{tools_role}<|end_of_role|>` + `tools | tojson` + `<|end_of_text|>\\n` BEFORE all messages.\n"
        f"- System turn: `<|start_of_role|>system<|end_of_role|>` + content + `<|end_of_text|>\\n`. User turn: `<|start_of_role|>user<|end_of_role|>` + content + `<|end_of_text|>\\n`.\n"
        f"- Assistant turn: emit `<|start_of_role|>assistant<|end_of_role|>` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit content (if non-empty), optional `{call_tag}[{{\"name\":<name|tojson>,\"{arg_key}\":<args>}},...]` (`args` via `| tojson` if mapping else verbatim), and `<|end_of_text|>`. Emit trailing `\\n` AFTER `{{%- endgeneration -%}}`.\n"
        f"- Tool turn: map role to `{tool_resp_role}`: `<|start_of_role|>{tool_resp_role}<|end_of_role|>` + content + `<|end_of_text|>\\n`.\n"
        f"- `add_generation_prompt`: if true, append `<|start_of_role|>assistant<|end_of_role|>`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True)
    return make_task_record(
        task_id=task_id,
        family="granite_role_json",
        split=split,
        scenario_title=f"Granite Role-JSON Repair ({tool_resp_role}/{call_tag})",
        protocol_tokens=["<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 10. zephyr_xml_multimodal
# ---------------------------------------------------------------------------
def gen_zephyr_xml_multimodal(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    img_tok = rng.choice(["<image>", "<|img|>", "<img_tok>"])
    z_tools = rng.choice(["z_tools", "tools_xml", "fn_specs"])
    z_call = rng.choice(["z_call", "call_xml", "tool_exec"])

    gold = (
        "{%- set ns = namespace(prev_role='') -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {{- '<|z_sys|>' + messages[0]['content'] -}}\n"
        f"  {{%- if tools is defined and tools -%}}{{{{- '\\n<{z_tools}>' + (tools | tojson) + '</{z_tools}>' -}}}}{{%- endif -%}}\n"
        "  {{- '<|z_eot|>\\n' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        f"  {{{{- '<|z_sys|><{z_tools}>' + (tools | tojson) + '</{z_tools}><|z_eot|>\\n' -}}}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<|z_usr|>' -}}\n"
        "    {%- if m['content'] is string -%}\n"
        "      {{- m['content'] -}}\n"
        "    {%- else -%}\n"
        "      {%- for part in m['content'] -%}\n"
        f"        {{%- if part['type'] == 'image' -%}}{{{{- '{img_tok}' -}}}}{{%- elif part['type'] == 'text' -%}}{{{{- part['text'] -}}}}{{%- endif -%}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|z_eot|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '<|z_ast|>' -}}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') is string -%}\n"
        "      {{- m['content'] -}}\n"
        "    {%- elif m.get('content') -%}\n"
        "      {%- for part in m['content'] -%}\n"
        "        {%- if part['type'] == 'text' -%}{{- part['text'] -}}{%- endif -%}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- '<{z_call}>' + '{{\"name\":' + (fn.name | tojson) + ',\"arguments\":' + args + '}}' + '</{z_call}>' -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|z_eot|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {{- '\\n' -}}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        "    {{- '<|z_tl|>' + m['content'] + '<|z_eot|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|z_ast|>' -}}{%- endif -%}"
    )

    mutations = [
        (
            "{%- if m['content'] is string -%}\n      {{- m['content'] -}}\n    {%- else -%}\n      {%- for part in m['content'] -%}\n        "
            + f"{{%- if part['type'] == 'image' -%}}{{{{- '{img_tok}' -}}}}{{%- elif part['type'] == 'text' -%}}{{{{- part['text'] -}}}}{{%- endif -%}}\n"
            + "      {%- endfor -%}\n    {%- endif -%}",
            "{{- m['content'] -}}",
        ),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{{- '<|z_ast|>' -}}\n    {%- generation -%}", "{%- generation -%}\n    {{- '<|z_ast|>' -}}"),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
        ("{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Zephyr multimodal tags `<|z_sys|>`, `<|z_usr|>`, `<|z_ast|>`, `<|z_tl|>`, closed by `<|z_eot|>\\n`.\n"
        f"- System & tools: if `messages[0].role == 'system'`, emit `<|z_sys|>` + content + (optional `\\n<{z_tools}>` + `tools | tojson` + `</{z_tools}>`) + `<|z_eot|>\\n`. Else if `tools` non-empty emit `<|z_sys|><{z_tools}>` + `tools | tojson` + `</{z_tools}><|z_eot|>\\n`.\n"
        f"- Multimodal `content`: `user` and `assistant` `content` may be EITHER a plain string OR a list of parts (`{{'type': 'image'}}` emits `{img_tok}`; `{{'type': 'text', 'text': ...}}` emits `part['text']` in order).\n"
        f"- Assistant turn: emit `<|z_ast|>` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, render content (string or text parts), then each tool call as `<{z_call}>{{\"name\":<name|tojson>,\"arguments\":<args>}}</{z_call}>` (`args` via `| tojson` if mapping else verbatim), then `<|z_eot|>`. Emit `\\n` AFTER `{{%- endgeneration -%}}`.\n"
        f"- Tool turn: `<|z_tl|>` + content + `<|z_eot|>\\n`.\n"
        f"- `add_generation_prompt`: if true, append `<|z_ast|>`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True, include_multimodal=True)
    return make_task_record(
        task_id=task_id,
        family="zephyr_xml_multimodal",
        split=split,
        scenario_title=f"Zephyr Multimodal+Tools Repair ({img_tok})",
        protocol_tokens=["<|z_sys|>", "<|z_usr|>", "<|z_ast|>", "<|z_tl|>", "<|z_eot|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 11. nemotron_reasoning_budget
# ---------------------------------------------------------------------------
def gen_nemotron_reasoning_budget(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    tc_tag = rng.choice(["toolcall", "nemo_call", "fn_call"])
    tools_tag = rng.choice(["AVAILABLE_TOOLS", "TOOLS", "TOOL_SCHEMA"])
    off_prefix = rng.choice(["<think></think>\\n", "<think>\\n</think>\\n", "<think>\\n\\n</think>\\n"])

    gold = (
        "{%- set ns = namespace(last_user=-1, prev_role='') -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- if m['role'] == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {{- '<extra_id_0>System\\n' + messages[0]['content'] -}}\n"
        f"  {{%- if tools is defined and tools -%}}{{{{- '\\n<{tools_tag}>' + (tools | tojson) + '</{tools_tag}>' -}}}}{{%- endif -%}}\n"
        "  {{- '\\n' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        f"  {{{{- '<extra_id_0>System\\n<{tools_tag}>' + (tools | tojson) + '</{tools_tag}>\\n' -}}}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<extra_id_1>User\\n' + m['content'] + '\\n' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '<extra_id_1>Assistant\\n' -}}\n"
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
        f"        {{{{- ('\\n' if body or not loop.first else '') + '<{tc_tag}>' + '{{\"name\":' + (fn.name | tojson) + ',\"arguments\":' + args + '}}' + '</{tc_tag}>' -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<extra_id_2>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {{- '\\n' -}}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        "    {{- '<extra_id_1>Tool\\n' + m['content'] + '\\n' -}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "  {{- '<extra_id_1>Assistant\\n' -}}\n"
        "  {%- if enable_thinking is defined and not enable_thinking -%}\n"
        f"    {{{{- '{off_prefix}' -}}}}\n"
        "  {%- else -%}\n"
        "    {{- '<think>\\n' -}}\n"
        "  {%- endif -%}\n"
        "{%- endif -%}"
    )

    mutations = [
        ("{%- if enable_thinking is defined and not enable_thinking -%}", "{%- if not enable_thinking -%}"),
        ("{%- if loop.index0 < ns.last_user and '</think>' in body -%}", "{%- if '</think>' in body -%}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{{- '<extra_id_2>' -}}\n    {%- endgeneration -%}\n    {{- '\\n' -}}", "{{- '<extra_id_2>\\n' -}}\n    {%- endgeneration -%}"),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    off_label = repr(off_prefix.encode().decode("unicode_escape"))
    spec = (
        f"- Protocol: Extra-id format `<extra_id_0>System\\n`, `<extra_id_1>User\\n`, `<extra_id_1>Assistant\\n`, `<extra_id_1>Tool\\n`, assistant turn end `<extra_id_2>`.\n"
        f"- System & tools: if `messages[0].role == 'system'`, emit `<extra_id_0>System\\n` + content + (optional `\\n<{tools_tag}>` + `tools | tojson` + `</{tools_tag}>`) + `\\n`. Else if `tools` non-empty emit `<extra_id_0>System\\n<{tools_tag}>` + `tools | tojson` + `</{tools_tag}>\\n`.\n"
        f"- User / tool turns: `<extra_id_1>User\\n` or `<extra_id_1>Tool\\n` + content + `\\n`.\n"
        f"- Assistant turn: emit `<extra_id_1>Assistant\\n` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit body (strip up to `</think>` + `lstrip('\\n')` if `loop.index0 < last_user`), optional tool calls as `<{tc_tag}>{{\"name\":<name|tojson>,\"arguments\":<args>}}</{tc_tag}>` (separated by `\\n` if body non-empty or not first; `args` via `| tojson` if mapping else verbatim), and `<extra_id_2>`. Emit trailing `\\n` AFTER `{{%- endgeneration -%}}`.\n"
        f"- `add_generation_prompt`: if true, emit `<extra_id_1>Assistant\\n` + (`{off_label}` when `enable_thinking is defined and not enable_thinking`, else `<think>\\n`).\n"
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
        family="nemotron_reasoning_budget",
        split=split,
        scenario_title=f"Nemotron Extra-ID Reasoning Repair ({tc_tag})",
        protocol_tokens=["<extra_id_0>", "<extra_id_1>", "<extra_id_2>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 12. falcon_bracket_parallel_tools
# ---------------------------------------------------------------------------
def gen_falcon_bracket_parallel_tools(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    item_tag = rng.choice(["res", "obs", "out"])
    id_attr = rng.choice(["id", "call_id"])
    f_call = rng.choice(["[|f_call|]", "[|f_exec|]"])
    f_call_end = f_call.replace("[|", "[/|")

    gold = (
        "{{- '<|f_bos|>' -}}\n"
        "{%- set ns = namespace(prev_role='') -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {{- '[|f_sys|]' + messages[0]['content'] -}}\n"
        "  {%- if tools is defined and tools -%}{{- '\\n[|f_tools|]' + (tools | tojson) + '[/|f_tools|]' -}}{%- endif -%}\n"
        "  {{- '[|f_end|]' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        "  {{- '[|f_sys|][|f_tools|]' + (tools | tojson) + '[/|f_tools|][|f_end|]' -}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '[|f_usr|]' + m['content'] + '[|f_end|]' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '[|f_ast|]' -}}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') -%}{{- m['content'] -}}{%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- ('\\n' if m.get('content') or not loop.first else '') + '{f_call}' + fn.name + ':' + args + '{f_call_end}' -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '[|f_end|]' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        "    {%- if loop.first or messages[loop.index0 - 1]['role'] != 'tool' -%}\n"
        "      {{- '[|f_tl|]' -}}\n"
        "    {%- endif -%}\n"
        f"    {{{{- '<{item_tag} {id_attr}=\"' + (m.get('tool_call_id') or '') + '\">' + m['content'] + '</{item_tag}>' -}}}}\n"
        "    {%- if loop.last or messages[loop.index0 + 1]['role'] != 'tool' -%}\n"
        "      {{- '[|f_end|]' -}}\n"
        "    {%- endif -%}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '[|f_ast|]' -}}{%- endif -%}"
    )

    mutations = [
        (
            "{%- if loop.first or messages[loop.index0 - 1]['role'] != 'tool' -%}\n      {{- '[|f_tl|]' -}}\n    {%- endif -%}",
            "{{- '[|f_tl|]' -}}",
        ),
        (
            "{%- if loop.last or messages[loop.index0 + 1]['role'] != 'tool' -%}\n      {{- '[|f_end|]' -}}\n    {%- endif -%}",
            "{{- '[|f_end|]' -}}",
        ),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{{- '[|f_ast|]' -}}\n    {%- generation -%}", "{%- generation -%}\n    {{- '[|f_ast|]' -}}"),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Falcon bracket-pipe format starting with `<|f_bos|>`, role tags `[|f_sys|]`, `[|f_usr|]`, `[|f_ast|]`, `[|f_tl|]`, closing `[|f_end|]`.\n"
        f"- System & tools: if `messages[0].role == 'system'`, emit `[|f_sys|]` + content + (optional `\\n[|f_tools|]` + `tools | tojson` + `[/|f_tools|]`) + `[|f_end|]`. Else if `tools` non-empty emit `[|f_sys|][|f_tools|]` + `tools | tojson` + `[/|f_tools|][|f_end|]`.\n"
        f"- User turn: `[|f_usr|]` + content + `[|f_end|]`.\n"
        f"- Assistant turn: emit `[|f_ast|]` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit content (if non-empty), optional tool calls `{f_call}<name>:<args>{f_call_end}` (separated by `\\n` if content non-empty or not first; `args` via `| tojson` if mapping else verbatim), and `[|f_end|]`.\n"
        f"- Parallel tool-response grouping: consecutive `tool` messages MUST be merged into ONE `[|f_tl|]...[|f_end|]` block! Emit `[|f_tl|]` only if previous message is not `tool`; emit `<{item_tag} {id_attr}=\"<tool_call_id>\"><content></{item_tag}>` for each `tool` message; emit `[|f_end|]` only if `loop.last` or next message is not `tool`.\n"
        f"- `add_generation_prompt`: if true, append `[|f_ast|]`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True, include_parallel_tools=True)
    return make_task_record(
        task_id=task_id,
        family="falcon_bracket_parallel_tools",
        split=split,
        scenario_title=f"Falcon Parallel-Tool Grouping Repair ({item_tag})",
        protocol_tokens=["<|f_bos|>", "[|f_sys|]", "[|f_usr|]", "[|f_ast|]", "[|f_tl|]", "[|f_end|]"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


HELDOUT_GENERATORS: list[tuple[str, Callable[[random.Random, str, str], dict[str, Any]]]] = [
    ("harmony_channel_tools", gen_harmony_channel_tools),
    ("granite_role_json", gen_granite_role_json),
    ("zephyr_xml_multimodal", gen_zephyr_xml_multimodal),
    ("nemotron_reasoning_budget", gen_nemotron_reasoning_budget),
    ("falcon_bracket_parallel_tools", gen_falcon_bracket_parallel_tools),
]
