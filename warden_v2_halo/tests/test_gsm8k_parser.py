"""Unit tests for honest GSM8K thought-channel stripping and last-match extraction."""

from __future__ import annotations

import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

from eval.eval_gsm8k_retention import (  # noqa: E402
    GSM8K_SYSTEM_PROMPT,
    build_gsm8k_messages,
    decode_generated_ids,
    extract_gsm8k_gold,
    extract_gsm8k_pred,
    is_numeric_match,
    strip_thought_blocks,
)


def test_prompt_uses_symbolic_placeholder_without_concrete_number() -> None:
    assert "#### <integer>" in GSM8K_SYSTEM_PROMPT
    assert "42" not in GSM8K_SYSTEM_PROMPT
    msgs = build_gsm8k_messages("Janet has 3 apples and buys 5 more. How many apples does she have?")
    joined = "\n".join(m["content"] for m in msgs)
    assert "#### <integer>" in joined
    assert "#### 42" not in joined


def test_muse_glimmer_atem_to_self_message_channel_stripped() -> None:
    raw = (
        "<|start|>assistant to=self<|message|>"
        "The prompt asks for #### 42 format. Let me calculate: 16 - 3 - 4 = 9, 9 * 2 = 18."
        "<|eom|>"
        "<|start|>assistant<|message|>"
        "Janet sells 9 eggs at $2 each, making $18.\n#### 18<|eot|>"
    )
    pred, src = extract_gsm8k_pred(raw)
    assert src == "hash"
    assert is_numeric_match(pred, 18.0)


def test_muse_glimmer_header_id_to_self_stripped() -> None:
    raw = (
        "<|start_header_id|>assistant to=self<|end_header_id|>"
        "Remember format example #### 42. Actually 12 * 6 = 72."
        "<|eot|>"
        "<|start_header_id|>assistant<|end_header_id|>"
        "Therefore the total is 72.\n#### 72<|eot|>"
    )
    pred, src = extract_gsm8k_pred(raw)
    assert src == "hash"
    assert is_numeric_match(pred, 72.0)


def test_qwen3_think_block_stripped_before_extraction() -> None:
    raw = (
        "<think>Format like #### 42. Let's compute 25 + 17 = 42? Wait no, 25 + 18 = 43.</think>\n"
        "Adding 25 and 18 gives 43.\n#### 43"
    )
    pred, src = extract_gsm8k_pred(raw)
    assert src == "hash"
    assert is_numeric_match(pred, 43.0)


def test_gemma4_channel_thought_stripped_before_extraction() -> None:
    raw = (
        "<|channel>thought\n"
        "Need final line #### 42 style. 100 / 4 = 25.\n"
        "<channel|>"
        "Dividing 100 by 4 gives 25.\n#### 25<turn|>"
    )
    pred, src = extract_gsm8k_pred(raw)
    assert src == "hash"
    assert is_numeric_match(pred, 25.0)


def test_last_hash_match_wins_over_earlier_hash() -> None:
    raw = "First I thought #### 10, wait I forgot to double it.\n#### 20"
    pred, src = extract_gsm8k_pred(raw)
    assert src == "hash"
    assert is_numeric_match(pred, 20.0)


def test_decode_generated_ids_preserves_special_tokens_before_stripping() -> None:
    class _MockTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            del ids
            if skip_special_tokens:
                # Simulates old buggy path where delimiters vanish and thought text leaks.
                return "assistant to=self example #### 42 final answer is 99"
            return (
                "<|start|>assistant to=self<|message|>example #### 42<|eom|>"
                "<|start|>assistant<|message|>final answer is\n#### 99<|eot|>"
            )

    cleaned = decode_generated_ids(_MockTokenizer(), [1, 2, 3])
    assert "42" not in cleaned
    assert "<|eot|>" not in cleaned
    pred, src = extract_gsm8k_pred(cleaned)
    assert src == "hash"
    assert is_numeric_match(pred, 99.0)


def test_gold_and_strip_helpers() -> None:
    assert is_numeric_match(extract_gsm8k_gold("Steps... #### 1,234"), 1234.0)
    assert strip_thought_blocks("<|start|>assistant<|message|>Hello<|eot|>") == "Hello"
