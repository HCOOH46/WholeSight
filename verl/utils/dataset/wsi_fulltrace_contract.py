"""Pure fulltrace-v5 message audit shared by SFT and RL.

The stored SFT representation is deliberately different from the rendered
Qwen text: reasoning lives in ``reasoning_content`` and ``content`` contains
only the tool payload (empty for structured calls) or ``<answer>`` payload.
This module validates that structured representation and converts raw RL
assistant continuations into it without duplicating ``<think>`` text.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any


CANONICAL_SYSTEM_SHA256 = (
    "4fbfabc123079a45831b0182fa12f287d49632e5db2c2e4874cd3af70ee035f9"
)
QWEN35_CHAT_TEMPLATE_SHA256 = (
    "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
)
_QWEN35_REASONING_ANCHOR = "{%- if loop.index0 > ns.last_query_index %}"
_QWEN35_FULLTRACE_REASONING_ANCHOR = (
    "{%- if reasoning_content or loop.index0 > ns.last_query_index %}"
)
CHOICE_TERMINAL_INSTRUCTION = (
    "The terminal <answer>...</answer> block must contain only one allowed "
    "option letter."
)
FREE_TEXT_TERMINAL_INSTRUCTION = (
    "The terminal <answer>...</answer> block must contain a concise free-text "
    "answer."
)
FORCE_FINAL_MESSAGE = """Tool budget reached. You have received all available evidence and no tools are available now.
Do not emit a tool call. final_answer is not a function.
Your next response is terminal and must use exactly this format:
<think>
brief evidence synthesis
</think>
<answer>answer only</answer>
No text may appear outside the thinking block and the answer tags."""

ALLOWED_TOOL_NAMES = frozenset({"navigate_with_keep", "crop_view"})
_PROTOCOL_TAGS = ("<think>", "</think>", "<answer>", "</answer>")
_CHATML_MARKERS = ("<|im_start|>", "<|im_end|>")
_ANSWER_RE = re.compile(r"\A<answer>(?P<answer>.+)</answer>\Z", re.DOTALL)
_RENDERED_TERMINAL_RE = re.compile(
    r"\A<think>\s*(?P<reasoning>.*?)\s*</think>\s*"
    r"<answer>(?P<answer>.*?)</answer>\Z",
    re.DOTALL,
)
_RENDERED_THINK_RE = re.compile(
    r"\A<think>\s*(?P<reasoning>.*?)\s*</think>\Z", re.DOTALL
)
_QUESTION_KIND_RE = re.compile(r"(?:\A|\n)Question kind:\s*([^\n]+)")
_ALLOWED_LETTERS_RE = re.compile(
    r"(?:\A|\n)Allowed option letters:\s*([A-Z]+(?:\s*,\s*[A-Z]+)*)\s*(?:\n|\Z)"
)


class FullTraceContractError(ValueError):
    """A structured or rendered message violates fulltrace-v5."""


def option_label(index: int) -> str:
    """Match the 1-host evaluator's Excel-style option labels exactly."""

    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("option index must be a non-negative integer")
    characters = []
    value = index + 1
    while value:
        value, remainder = divmod(value - 1, 26)
        characters.append(chr(ord("A") + remainder))
    return "".join(reversed(characters))


def fulltrace_chat_template(source: str) -> str:
    """Return the audited Qwen3.5 template that preserves every reasoning field."""

    if not isinstance(source, str) or not source:
        _fail("qwen_chat_template_missing")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if digest != QWEN35_CHAT_TEMPLATE_SHA256:
        _fail("qwen_chat_template_sha_drift")
    if source.count(_QWEN35_REASONING_ANCHOR) != 1:
        _fail("qwen_reasoning_anchor_count_invalid")
    return source.replace(
        _QWEN35_REASONING_ANCHOR,
        _QWEN35_FULLTRACE_REASONING_ANCHOR,
        1,
    )


def _fail(code: str, *, index: int | None = None) -> None:
    location = "" if index is None else f" at message {index}"
    raise FullTraceContractError(f"{code}{location}")


def _require_plain_reasoning(value: Any, *, index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail("assistant_reasoning_missing", index=index)
    if any(tag in value for tag in _PROTOCOL_TAGS):
        _fail("reasoning_contains_rendered_protocol_tag", index=index)
    if any(marker in value for marker in _CHATML_MARKERS):
        _fail("reasoning_contains_chatml_marker", index=index)
    return value.strip()


def structured_tool_assistant(
    rendered_thinking: str,
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Convert the rendered RL thinking prefix to canonical SFT storage."""

    if not isinstance(rendered_thinking, str):
        _fail("rendered_tool_reasoning_not_string")
    text = rendered_thinking.strip()
    match = _RENDERED_THINK_RE.fullmatch(text)
    if match is not None:
        reasoning = _require_plain_reasoning(match.group("reasoning"), index=0)
    elif text.count("</think>") == 1 and "<think>" not in text:
        # Qwen may prefill the opening tag outside the sampled continuation.
        reasoning = _require_plain_reasoning(text.removesuffix("</think>").strip(), index=0)
    elif text and not any(tag in text for tag in _PROTOCOL_TAGS):
        # Some parsers return only the sampled reasoning prefix. It is still
        # stored canonically as reasoning_content; never place it in content.
        reasoning = _require_plain_reasoning(text, index=0)
    else:
        _fail("rendered_tool_reasoning_envelope_invalid")
    return {
        "role": "assistant",
        "reasoning_content": reasoning,
        "content": "",
        "tool_calls": tool_calls,
    }


def structured_terminal_assistant(rendered_terminal: str) -> dict[str, Any]:
    """Convert one exact rendered terminal into canonical SFT storage."""

    if not isinstance(rendered_terminal, str):
        _fail("rendered_terminal_not_string")
    text = rendered_terminal.strip()
    if any(text.count(tag) != 1 for tag in _PROTOCOL_TAGS):
        _fail("rendered_terminal_tag_count_invalid")
    match = _RENDERED_TERMINAL_RE.fullmatch(text)
    if match is None:
        _fail("rendered_terminal_envelope_invalid")
    reasoning = _require_plain_reasoning(match.group("reasoning"), index=0)
    answer = match.group("answer").strip()
    if not answer or any(tag in answer for tag in _PROTOCOL_TAGS):
        _fail("rendered_terminal_answer_invalid")
    return {
        "role": "assistant",
        "reasoning_content": reasoning,
        "content": f"<answer>{answer}</answer>",
    }


def rendered_terminal_from_structured(message: dict[str, Any]) -> str:
    """Render the protocol-bearing part of one structured terminal message."""

    reasoning = _require_plain_reasoning(message.get("reasoning_content"), index=0)
    content = message.get("content")
    match = _ANSWER_RE.fullmatch(content) if isinstance(content, str) else None
    if match is None or not match.group("answer").strip():
        _fail("structured_terminal_answer_invalid")
    if any(tag in match.group("answer") for tag in _PROTOCOL_TAGS):
        _fail("structured_terminal_answer_nested_tag")
    return f"<think>\n{reasoning}\n</think>\n\n{content}"


def _initial_prompt_contract(messages: list[dict[str, Any]]) -> tuple[str, set[str]]:
    if len(messages) < 2:
        _fail("conversation_missing_system_user")
    system, user = messages[0], messages[1]
    if system.get("role") != "system" or not isinstance(system.get("content"), str):
        _fail("system_message_invalid", index=0)
    digest = hashlib.sha256(system["content"].encode("utf-8")).hexdigest()
    if digest != CANONICAL_SYSTEM_SHA256:
        _fail("system_prompt_drift", index=0)
    if user.get("role") != "user" or not isinstance(user.get("content"), str):
        _fail("initial_user_message_invalid", index=1)
    user_text = user["content"]
    if any(marker in user_text for marker in _CHATML_MARKERS):
        _fail("initial_user_contains_chatml_marker", index=1)
    kind_match = _QUESTION_KIND_RE.search(user_text)
    if kind_match is None:
        _fail("question_kind_missing", index=1)
    question_kind = kind_match.group(1).strip()
    allowed: set[str] = set()
    if question_kind == "choice":
        if CHOICE_TERMINAL_INSTRUCTION not in user_text:
            _fail("choice_terminal_instruction_drift", index=1)
        allowed_match = _ALLOWED_LETTERS_RE.search(user_text)
        if allowed_match is None:
            _fail("allowed_option_letters_missing", index=1)
        labels = [value.strip() for value in allowed_match.group(1).split(",")]
        expected = [option_label(index) for index in range(len(labels))]
        if len(labels) < 2 or labels != expected:
            _fail("choice_option_labels_not_evaluator_sequence", index=1)
        allowed = set(labels)
    elif FREE_TEXT_TERMINAL_INSTRUCTION not in user_text:
        _fail("free_text_terminal_instruction_drift", index=1)
    return question_kind, allowed


def validate_fulltrace_messages(
    messages: list[dict[str, Any]],
    *,
    complete: bool,
    allow_empty_region_terminal_reasoning: bool = False,
) -> None:
    """Validate one canonical SFT conversation or an in-progress RL prefix."""

    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        _fail("messages_not_object_list")
    question_kind, allowed_letters = _initial_prompt_contract(messages)
    calls: dict[str, str] = {}
    observed: set[str] = set()
    tool_names: list[str] = []
    force_final_seen = False
    terminal_seen = False

    for index, message in enumerate(messages[2:], start=2):
        role = message.get("role")
        if any(
            marker in str(value)
            for marker in _CHATML_MARKERS
            for value in message.values()
        ):
            _fail("message_contains_chatml_marker", index=index)
        if role == "assistant":
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                if terminal_seen or force_final_seen:
                    _fail("tool_call_after_terminal_phase", index=index)
                if len(tool_calls) != 1:
                    _fail("assistant_tool_call_count_not_one", index=index)
                if message.get("content") != "":
                    _fail("assistant_tool_content_not_empty", index=index)
                _require_plain_reasoning(message.get("reasoning_content"), index=index)
                call = tool_calls[0]
                function = call.get("function") if isinstance(call, dict) else None
                call_id = call.get("id") if isinstance(call, dict) else None
                name = function.get("name") if isinstance(function, dict) else None
                arguments = function.get("arguments") if isinstance(function, dict) else None
                if not isinstance(call, dict) or call.get("type") != "function":
                    _fail("tool_call_type_invalid", index=index)
                if not isinstance(call_id, str) or not call_id or call_id in calls:
                    _fail("tool_call_id_invalid", index=index)
                if name not in ALLOWED_TOOL_NAMES:
                    _fail("tool_name_invalid", index=index)
                if not isinstance(arguments, dict):
                    _fail("tool_arguments_not_object", index=index)
                if index + 1 < len(messages) and messages[index + 1].get("role") != "tool":
                    _fail("tool_observation_not_immediate", index=index)
                calls[call_id] = name
                tool_names.append(name)
            else:
                if terminal_seen:
                    _fail("multiple_terminal_assistants", index=index)
                if index != len(messages) - 1:
                    _fail("nonterminal_assistant_without_tool_call", index=index)
                reasoning = message.get("reasoning_content")
                if not allow_empty_region_terminal_reasoning or str(reasoning or "").strip():
                    _require_plain_reasoning(reasoning, index=index)
                content = message.get("content")
                match = _ANSWER_RE.fullmatch(content) if isinstance(content, str) else None
                if match is None or not match.group("answer").strip():
                    _fail("terminal_answer_envelope_invalid", index=index)
                answer = match.group("answer").strip()
                if any(tag in answer for tag in _PROTOCOL_TAGS):
                    _fail("terminal_answer_contains_protocol_tag", index=index)
                if question_kind == "choice" and answer not in allowed_letters:
                    _fail("choice_answer_not_allowed", index=index)
                if str(reasoning or "").strip():
                    rendered_terminal_from_structured(message)
                terminal_seen = True
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if (
                not isinstance(call_id, str)
                or call_id not in calls
                or call_id in observed
            ):
                _fail("tool_observation_call_id_invalid", index=index)
            if message.get("name") not in {None, calls[call_id]}:
                _fail("tool_observation_name_mismatch", index=index)
            observed.add(call_id)
        elif role == "user":
            if index == 1 or message.get("content") != FORCE_FINAL_MESSAGE:
                _fail("extra_user_prompt_drift", index=index)
            if force_final_seen or terminal_seen:
                _fail("force_final_position_invalid", index=index)
            if index == 2 or messages[index - 1].get("role") != "tool":
                _fail("force_final_must_follow_tool", index=index)
            force_final_seen = True
        else:
            _fail("message_role_invalid", index=index)

    if tool_names:
        if tool_names[0] != "navigate_with_keep":
            _fail("first_tool_not_navigation")
        if tool_names.count("navigate_with_keep") != 1:
            _fail("navigation_call_count_not_one")
    elif complete:
        _fail("conversation_missing_navigation")
    if calls != {call_id: calls[call_id] for call_id in observed}:
        if complete or (messages and messages[-1].get("role") != "assistant"):
            _fail("tool_call_observation_not_one_to_one")
    if complete and not terminal_seen:
        _fail("conversation_missing_terminal")


def validate_tools(tools: list[dict[str, Any]]) -> None:
    """Validate the shared two-tool catalog shape at the contract boundary."""

    if not isinstance(tools, list) or len(tools) != 2:
        _fail("tool_catalog_size_invalid")
    names = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if tool.get("type") != "function" or not isinstance(function, dict):
            _fail("tool_catalog_entry_invalid")
        names.append(function.get("name"))
    if set(names) != ALLOWED_TOOL_NAMES or len(set(names)) != 2:
        _fail("tool_catalog_names_invalid")
