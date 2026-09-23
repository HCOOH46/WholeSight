from __future__ import annotations

import copy

import pytest

from neutral_open.wsi_agent.native_prompt import (
    FULLTRACE_V5_FORCE_FINAL_MESSAGE,
    FULLTRACE_V5_SYSTEM_PROMPT_APPENDIX,
    FULLTRACE_V5_TERMINAL_CONTRACT,
    NATIVE_SYSTEM_PROMPT,
)
from neutral_open.wsi_agent.verl_val_reward import (
    normalize_fulltrace_v5_terminal_continuation,
    parse_fulltrace_v5_terminal_answer,
)
from scripts.trajectory_rl_wsi.prepare_stage1_fulltrace_rl_data import _migrate_row


def _source_row() -> dict:
    return {
        "agent_name": "wsi_trajectory_rl_rl",
        "prompt": [
            {"role": "system", "content": NATIVE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Case c\nQuestion: q\nQuestion kind: choice\nOptions:\n"
                    "A) x\nB) y\nAllowed option letters: A, B\n"
                    "End with a normal assistant response containing only the "
                    "allowed option letter."
                ),
            },
        ],
        "extra_info": {
            "question_kind": "choice",
            "rl_protocol": "legacy",
            "tools_kwargs": {
                "navigate_with_keep": {"create_kwargs": {"session_id": "s"}},
                "crop_view": {"create_kwargs": {"session_id": "s"}},
            },
        },
    }


def test_terminal_parser_is_exact_and_restores_prefilled_think() -> None:
    valid = "<think>evidence</think>\n<answer>B</answer>"
    assert parse_fulltrace_v5_terminal_answer(valid) == "B"
    assert normalize_fulltrace_v5_terminal_continuation(
        "evidence</think>\n<answer>B</answer>"
    ) == "<think>\nevidence</think>\n<answer>B</answer>"
    for invalid in (
        "B",
        "<answer>B</answer>",
        "<think></think><answer>B</answer>",
        "text <think>evidence</think><answer>B</answer>",
        "<think>evidence</think><answer>B</answer> text",
    ):
        assert parse_fulltrace_v5_terminal_answer(invalid) is None


def test_data_migration_preserves_question_and_tool_bindings() -> None:
    source = _source_row()
    source_copy = copy.deepcopy(source)
    migrated = _migrate_row(source, split="train")
    assert source == source_copy
    assert migrated["extra_info"]["tools_kwargs"] == source["extra_info"]["tools_kwargs"]
    assert migrated["prompt"][0]["content"].startswith(NATIVE_SYSTEM_PROMPT)
    assert FULLTRACE_V5_SYSTEM_PROMPT_APPENDIX in migrated["prompt"][0]["content"]
    assert migrated["prompt"][1]["content"].startswith(
        "Case c\nQuestion: q\nQuestion kind: choice"
    )
    assert migrated["prompt"][1]["content"].endswith(
        "The terminal <answer>...</answer> block must contain only one allowed "
        "option letter."
    )
    assert migrated["extra_info"]["terminal_contract"] == FULLTRACE_V5_TERMINAL_CONTRACT


def test_force_final_contract_is_tool_free_and_exact() -> None:
    assert "Tool budget reached." in FULLTRACE_V5_FORCE_FINAL_MESSAGE
    assert "Do not emit a tool call." in FULLTRACE_V5_FORCE_FINAL_MESSAGE
    assert "<think>" in FULLTRACE_V5_FORCE_FINAL_MESSAGE
    assert "<answer>answer only</answer>" in FULLTRACE_V5_FORCE_FINAL_MESSAGE


def test_data_migration_fails_closed_on_prompt_drift() -> None:
    row = _source_row()
    row["prompt"][0]["content"] += "drift"
    with pytest.raises(ValueError, match="system prompt"):
        _migrate_row(row, split="train")
