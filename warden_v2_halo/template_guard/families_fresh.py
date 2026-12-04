"""3 completely unseen fresh-seed-999 families for TemplateGuard (ft-hf).

Protocol token dialects (strictly disjoint from train and held-out splits):
  13. olmo_section_tools       (<|olmo_eos|>, <|olmo_sys|>, <|olmo_usr|>, <|olmo_ast|>, <|olmo_env|>)
  14. internlm_dialog_fold     (<|ilm_bos|>, <|ilm_turn|>, <|ilm_end|>)
  15. smollm_compact_reasoning (<|sm_bos|>, <|sm_s|>, <|sm_u|>, <|sm_a|>, <|sm_t|>, <|sm_e|>)
"""

from __future__ import annotations

import random
from typing import Any, Callable

from common import build_standard_test_suite, make_task_record
from families_train import _pick_bug_variant


# ---------------------------------------------------------------------------
# 13. olmo_section_tools
# ---------------------------------------------------------------------------
def gen_olmo_section_tools(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    fn_tag = rng.choice(["function_calls", "olmo_calls", "tool_invocations", "calls"])
    env_label = rng.choice(["<|olmo_env|>", "<|olmo_tool|>"])
    sep_nl = rng.choice(["\\n", "\\n\\n"])
    sep_repr = repr(sep_nl.encode().decode("unicode_escape"))

    gold = (
        "{%- set ns = namespace(last_user=-1, prev_role='') -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- if m['role'] == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        f"  {{{{- '<|olmo_sys|>{sep_nl}' + messages[0]['content'] -}}}}\n"
        "  {%- if tools is defined and tools -%}{{- '\\n<tools>' + (tools | tojson) + '</tools>' -}}{%- endif -%}\n"
        "  {{- '<|olmo_eos|>\\n' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        f"  {{{{- '<|olmo_sys|>{sep_nl}<tools>' + (tools | tojson) + '</tools><|olmo_eos|>\\n' -}}}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        f"    {{{{- '<|olmo_usr|>{sep_nl}' + m['content'] + '<|olmo_eos|>\\n' -}}}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        f"    {{{{- '<|olmo_ast|>{sep_nl}' -}}}}\n"
        "    {%- generation -%}\n"
        "    {%- set body = m.get('content') or '' -%}\n"
        "    {%- if loop.index0 < ns.last_user and '</think>' in body -%}\n"
        "      {%- set body = body.split('</think>')[-1].lstrip('\\n') -%}\n"
        "    {%- endif -%}\n"
        "    {{- body -}}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        f"      {{{{- ('\\n' if body else '') + '<{fn_tag}>[' -}}}}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        "        {{- (',' if not loop.first else '') + '{\"name\":' + (fn.name | tojson) + ',\"arguments\":' + args + '}' -}}\n"
        "      {%- endfor -%}\n"
        f"      {{{{- ']</{fn_tag}>' -}}}}\n"
        "    {%- endif -%}\n"
        "    {{- '<|olmo_eos|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {{- '\\n' -}}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        f"    {{{{- '{env_label}{sep_nl}' + m['content'] + '<|olmo_eos|>\\n' -}}}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        f"{{%- if add_generation_prompt -%}}{{{{- '<|olmo_ast|>{sep_nl}' -}}}}{{%- endif -%}}"
    )

    mutations = [
        ("{{- '<|olmo_eos|>' -}}\n    {%- endgeneration -%}\n    {{- '\\n' -}}", "{{- '<|olmo_eos|>\\n' -}}\n    {%- endgeneration -%}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{%- if loop.index0 < ns.last_user and '</think>' in body -%}", "{%- if '</think>' in body -%}"),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
        ("{%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: OLMo section format `<|olmo_sys|>`, `<|olmo_usr|>`, `<|olmo_ast|>`, `{env_label}` followed by `{sep_repr}`, closed by `<|olmo_eos|>\\n`.\n"
        f"- System & tools: if `messages[0].role == 'system'`, emit `<|olmo_sys|>{sep_repr}` + content + (optional `\\n<tools>` + `tools | tojson` + `</tools>`) + `<|olmo_eos|>\\n`. Else if `tools` non-empty emit `<|olmo_sys|>{sep_repr}<tools>` + `tools | tojson` + `</tools><|olmo_eos|>\\n`.\n"
        f"- User turn: `<|olmo_usr|>{sep_repr}` + content + `<|olmo_eos|>\\n`.\n"
        f"- Assistant turn: emit `<|olmo_ast|>{sep_repr}` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit body (strip up to `</think>` + `lstrip('\\n')` if `loop.index0 < last_user`), optional `\\n` (if body non-empty) + `<{fn_tag}>[{{\"name\":<name|tojson>,\"arguments\":<args>}},...]</{fn_tag}>` (`args` via `| tojson` if mapping else verbatim), and `<|olmo_eos|>`. Emit trailing `\\n` AFTER `{{%- endgeneration -%}}`.\n"
        f"- Tool turn: `{env_label}{sep_repr}` + content + `<|olmo_eos|>\\n`.\n"
        f"- `add_generation_prompt`: if true, append `<|olmo_ast|>{sep_repr}`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True, include_thinking=True)
    return make_task_record(
        task_id=task_id,
        family="olmo_section_tools",
        split=split,
        scenario_title=f"OLMo Section+Think Repair ({fn_tag}/{env_label})",
        protocol_tokens=["<|olmo_eos|>", "<|olmo_sys|>", "<|olmo_usr|>", "<|olmo_ast|>", "<|olmo_env|>", "<|olmo_tool|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 14. internlm_dialog_fold
# ---------------------------------------------------------------------------
def gen_internlm_dialog_fold(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    sys_open = rng.choice(["<<SYS>>", "<SYS_BLOCK>"])
    sys_close = sys_open.replace("<", "</", 1)
    plug_tag = rng.choice(["<|plugin|>", "<|action|>"])
    plug_close = plug_tag.replace("<|", "</|")

    gold = (
        "{{- '<|ilm_bos|>' -}}\n"
        "{%- set ns = namespace(sys='', sys_used=false, prev_role='') -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {%- set ns.sys = messages[0]['content'] -%}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<|ilm_turn|>user\\n' -}}\n"
        "    {%- if not ns.sys_used -%}\n"
        "      {%- if ns.sys or (tools is defined and tools) -%}\n"
        f"        {{{{- '{sys_open}\\n' + ns.sys -}}}}\n"
        "        {%- if tools is defined and tools -%}{{- ('\\n' if ns.sys else '') + 'PLUGINS:' + (tools | tojson) -}}{%- endif -%}\n"
        f"        {{{{- '\\n{sys_close}\\n\\n' -}}}}\n"
        "      {%- endif -%}\n"
        "      {%- set ns.sys_used = true -%}\n"
        "    {%- endif -%}\n"
        "    {{- m['content'] + '<|ilm_end|>\\n' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role in ['', 'assistant'] -%}{{- raise_exception('Assistant cannot start or repeat') -}}{%- endif -%}\n"
        "    {{- '<|ilm_turn|>assistant\\n' -}}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') -%}{{- m['content'] -}}{%- endif -%}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- ('\\n' if m.get('content') or not loop.first else '') + '{plug_tag}' + '{{\"name\":' + (fn.name | tojson) + ',\"args\":' + args + '}}' + '{plug_close}' -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|ilm_end|>\\n' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        f"    {{{{- '<|ilm_turn|>environment\\n{plug_tag}' + m['content'] + '{plug_close}<|ilm_end|>\\n' -}}}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|ilm_turn|>assistant\\n' -}}{%- endif -%}"
    )

    mutations = [
        ("{{- '<|ilm_turn|>assistant\\n' -}}\n    {%- generation -%}", "{%- generation -%}\n    {{- '<|ilm_turn|>assistant\\n' -}}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{%- if ns.prev_role in ['', 'assistant'] -%}{{- raise_exception('Assistant cannot start or repeat') -}}{%- endif -%}", ""),
        ("{%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}", ""),
        ("{%- set ns = namespace(sys='', sys_used=false, prev_role='') -%}", "{%- set sys = '' -%}{%- set sys_used = false -%}{%- set prev_role = '' -%}"),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)
    if "{%- set sys = '' -%}" in buggy:
        buggy = buggy.replace("ns.sys_used", "sys_used").replace("ns.sys", "sys").replace("ns.prev_role", "prev_role")

    spec = (
        f"- Protocol: InternLM dialog format starting with `<|ilm_bos|>`, turns `<|ilm_turn|>ROLE\\n...<|ilm_end|>\\n`.\n"
        f"- System & tools folding: fold leading `system` content and optional non-empty `tools` (`PLUGINS:` + `tools | tojson`) into the FIRST `user` turn wrapped in `{sys_open}\\n...\\n{sys_close}\\n\\n` (inserting `\\n` between system content and `PLUGINS:` only when both exist).\n"
        f"- Assistant turn: emit `<|ilm_turn|>assistant\\n` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit content (if non-empty), optional tool calls `{plug_tag}{{\"name\":<name|tojson>,\"args\":<args>}}{plug_close}` (separated by `\\n` if content non-empty or not first; `args` via `| tojson` if mapping else verbatim), and `<|ilm_end|>\\n`.\n"
        f"- Tool turn: `<|ilm_turn|>environment\\n{plug_tag}` + content + `{plug_close}<|ilm_end|>\\n`.\n"
        f"- `add_generation_prompt`: if true, append `<|ilm_turn|>assistant\\n`.\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, assistant first or consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(rng, include_tools=True, include_assistant_first_raise=True)
    return make_task_record(
        task_id=task_id,
        family="internlm_dialog_fold",
        split=split,
        scenario_title=f"InternLM Fold+Plugin Repair ({sys_open}/{plug_tag})",
        protocol_tokens=["<|ilm_bos|>", "<|ilm_turn|>", "<|ilm_end|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


# ---------------------------------------------------------------------------
# 15. smollm_compact_reasoning
# ---------------------------------------------------------------------------
def gen_smollm_compact_reasoning(rng: random.Random, task_id: str, split: str) -> dict[str, Any]:
    img_tok = rng.choice(["<|sm_img|>", "<img/>"])
    fn_tag = rng.choice(["fn", "act"])

    gold = (
        "{{- '<|sm_bos|>' -}}\n"
        "{%- set ns = namespace(last_user=-1, prev_role='') -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- if m['role'] == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if messages and messages[0]['role'] == 'system' -%}\n"
        "  {{- '<|sm_s|>' + messages[0]['content'] -}}\n"
        "  {%- if tools is defined and tools -%}{{- '\\n<sm_tools>' + (tools | tojson) + '</sm_tools>' -}}{%- endif -%}\n"
        "  {{- '<|sm_e|>' -}}\n"
        "{%- elif tools is defined and tools -%}\n"
        "  {{- '<|sm_s|><sm_tools>' + (tools | tojson) + '</sm_tools><|sm_e|>' -}}\n"
        "{%- endif -%}\n"
        "{%- for m in messages -%}\n"
        "  {%- set role = m['role'] -%}\n"
        "  {%- if role == 'system' -%}\n"
        "    {%- if not loop.first -%}{{- raise_exception('System must be first') -}}{%- endif -%}\n"
        "  {%- elif role == 'user' -%}\n"
        "    {%- if ns.prev_role == 'user' -%}{{- raise_exception('Consecutive user turns') -}}{%- endif -%}\n"
        "    {{- '<|sm_u|>' -}}\n"
        "    {%- if m['content'] is string -%}\n"
        "      {{- m['content'] -}}\n"
        "    {%- else -%}\n"
        "      {%- for part in m['content'] -%}\n"
        f"        {{%- if part['type'] == 'image' -%}}{{{{- '{img_tok}' -}}}}{{%- elif part['type'] == 'text' -%}}{{{{- part['text'] -}}}}{{%- endif -%}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|sm_e|>' -}}\n"
        "    {%- set ns.prev_role = 'user' -%}\n"
        "  {%- elif role == 'assistant' -%}\n"
        "    {%- if ns.prev_role == 'assistant' -%}{{- raise_exception('Consecutive assistant turns') -}}{%- endif -%}\n"
        "    {{- '<|sm_a|>' -}}\n"
        "    {%- generation -%}\n"
        "    {%- if m.get('content') is string -%}\n"
        "      {%- set body = m['content'] -%}\n"
        "    {%- elif m.get('content') -%}\n"
        "      {%- set parts = namespace(buf='') -%}\n"
        "      {%- for part in m['content'] -%}\n"
        "        {%- if part['type'] == 'text' -%}{%- set parts.buf = parts.buf + part['text'] -%}{%- endif -%}\n"
        "      {%- endfor -%}\n"
        "      {%- set body = parts.buf -%}\n"
        "    {%- else -%}\n"
        "      {%- set body = '' -%}\n"
        "    {%- endif -%}\n"
        "    {%- if loop.index0 < ns.last_user and '</think>' in body -%}\n"
        "      {%- set body = body.split('</think>')[-1].lstrip('\\n') -%}\n"
        "    {%- endif -%}\n"
        "    {{- body -}}\n"
        "    {%- if m.get('tool_calls') -%}\n"
        "      {%- for tc in m['tool_calls'] -%}\n"
        "        {%- set fn = tc.function if tc.function is defined else tc -%}\n"
        "        {%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}\n"
        f"        {{{{- '<{fn_tag}>' + fn.name + '=' + args + '</{fn_tag}>' -}}}}\n"
        "      {%- endfor -%}\n"
        "    {%- endif -%}\n"
        "    {{- '<|sm_e|>' -}}\n"
        "    {%- endgeneration -%}\n"
        "    {%- set ns.prev_role = 'assistant' -%}\n"
        "  {%- elif role == 'tool' -%}\n"
        "    {%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}\n"
        "    {{- '<|sm_t|>' + m['content'] + '<|sm_e|>' -}}\n"
        "    {%- set ns.prev_role = 'tool' -%}\n"
        "  {%- else -%}\n"
        "    {{- raise_exception('Unknown role: ' + role) -}}\n"
        "  {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "  {{- '<|sm_a|>' -}}\n"
        "  {%- if enable_thinking is defined and not enable_thinking -%}{{- '<think></think>' -}}{%- else -%}{{- '<think>\\n' -}}{%- endif -%}\n"
        "{%- endif -%}"
    )

    mutations = [
        ("{%- if enable_thinking is defined and not enable_thinking -%}", "{%- if not enable_thinking -%}"),
        ("{%- if loop.index0 < ns.last_user and '</think>' in body -%}", "{%- if '</think>' in body -%}"),
        ("{%- set args = fn.arguments | tojson if fn.arguments is mapping else fn.arguments -%}", "{%- set args = fn.arguments | tojson -%}"),
        ("{{- '<|sm_a|>' -}}\n    {%- generation -%}", "{%- generation -%}\n    {{- '<|sm_a|>' -}}"),
        ("{%- if ns.prev_role not in ['assistant', 'tool'] -%}{{- raise_exception('Orphan tool turn') -}}{%- endif -%}", ""),
    ]
    buggy = _pick_bug_variant(rng, gold, mutations)

    spec = (
        f"- Protocol: Compact SmolLM tags starting with `<|sm_bos|>`, role tags `<|sm_s|>`, `<|sm_u|>`, `<|sm_a|>`, `<|sm_t|>`, closing `<|sm_e|>`.\n"
        f"- System & tools: if `messages[0].role == 'system'`, emit `<|sm_s|>` + content + (optional `\\n<sm_tools>` + `tools | tojson` + `</sm_tools>`) + `<|sm_e|>`. Else if `tools` non-empty emit `<|sm_s|><sm_tools>` + `tools | tojson` + `</sm_tools><|sm_e|>`.\n"
        f"- Multimodal `content`: string OR list of parts (`image` -> `{img_tok}`, `text` -> `part['text']`).\n"
        f"- Assistant turn: emit `<|sm_a|>` OUTSIDE generation mask. Inside `{{%- generation -%}}...{{%- endgeneration -%}}`, emit body (concatenated text if list; strip up to `</think>` + `lstrip('\\n')` if `loop.index0 < last_user`), optional tool calls `<{fn_tag}><name>=<args></{fn_tag}>` (`args` via `| tojson` if mapping else verbatim), and `<|sm_e|>`.\n"
        f"- Tool turn: `<|sm_t|>` + content + `<|sm_e|>`.\n"
        f"- `add_generation_prompt`: if true, emit `<|sm_a|>` + (`<think></think>` if `enable_thinking is defined and not enable_thinking`, else `<think>\\n`).\n"
        f"- Validation via `raise_exception(...)`: reject mid-conversation system, consecutive user, consecutive assistant, orphan tool, unknown roles."
    )
    suite = build_standard_test_suite(
        rng,
        include_tools=True,
        include_thinking=True,
        include_enable_thinking_toggle=True,
        include_multimodal=True,
    )
    return make_task_record(
        task_id=task_id,
        family="smollm_compact_reasoning",
        split=split,
        scenario_title=f"SmolLM Compact Multimodal+Think Repair ({img_tok}/{fn_tag})",
        protocol_tokens=["<|sm_bos|>", "<|sm_s|>", "<|sm_u|>", "<|sm_a|>", "<|sm_t|>", "<|sm_e|>"],
        spec_text=spec,
        buggy_template=buggy,
        gold_template=gold,
        test_suite=suite,
    )


FRESH_GENERATORS: list[tuple[str, Callable[[random.Random, str, str], dict[str, Any]]]] = [
    ("olmo_section_tools", gen_olmo_section_tools),
    ("internlm_dialog_fold", gen_internlm_dialog_fold),
    ("smollm_compact_reasoning", gen_smollm_compact_reasoning),
]
