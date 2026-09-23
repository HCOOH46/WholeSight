from __future__ import annotations

import re


_FULLTRACE_V5_TERMINAL_RE = re.compile(
    r"\A<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\Z",
    re.DOTALL,
)
_XML_LIKE_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_OPTION_LABEL_RE = re.compile(r"[A-Z]+")


def normalize_fulltrace_v5_terminal_continuation(content: str) -> str:
    """Restore Qwen's prefilled opening think tag exactly once."""

    if not isinstance(content, str):
        raise TypeError("content must be a string")
    stripped = content.strip()
    if stripped.count("<think>") == 0 and stripped.count("</think>") == 1:
        return "<think>\n" + stripped
    return stripped


def parse_fulltrace_v5_terminal_answer(solution_str: str) -> str | None:
    """Return the answer only for the Stage1 evaluator's exact envelope."""

    if not isinstance(solution_str, str):
        raise TypeError("solution_str must be a string")
    required_tags = ("<think>", "</think>", "<answer>", "</answer>")
    if any(solution_str.count(tag) != 1 for tag in required_tags):
        return None
    match = _FULLTRACE_V5_TERMINAL_RE.fullmatch(solution_str)
    if match is None:
        return None
    reasoning = match.group("think").strip()
    answer = match.group("answer").strip()
    if not reasoning or not answer:
        return None
    if _XML_LIKE_TAG_RE.search(reasoning) is not None:
        return None
    if _OPTION_LABEL_RE.fullmatch(answer) is None:
        return None
    return answer
