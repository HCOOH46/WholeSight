from __future__ import annotations

import re
from collections.abc import Sequence

NATIVE_SYSTEM_PROMPT = """You are a pathology visual reasoning agent operating on a whole-slide image.

Use only evidence returned by the provided tools. Do not use filenames, dataset
metadata, source labels, or prior knowledge about the benchmark as evidence.

Workflow:
1. Your first tool call must be navigate_with_keep. Generate 1-8 concise
   pathology keywords derived from the question and request up to 5 ranked views.
2. Review the returned ranked 1024x1024 navigation thumbnails.
3. Use crop_view with a returned view_id and bbox_2d in that thumbnail's
   0-1024 pixel coordinates when diagnostic high-power detail is needed.
4. For questions involving cellular morphology, nuclear atypia, histologic
   subtype, grade, or malignancy, normally inspect at least one 20x crop.
   Skip cropping only when the question is answerable from low-power evidence.
5. Inspect additional ranked views when current evidence is insufficient.
   Never invent a view_id or coordinates.
6. Before a tool call, provide at most one short public rationale. Do not output
   a JSON action wrapper or a plan list.
7. When enough evidence has been collected, answer directly without calling a
   tool. For a choice question, output exactly one allowed option letter and
   nothing else. For other questions, give a concise evidence-based answer.
"""

FULLTRACE_V5_TERMINAL_CONTRACT = "fulltrace_v5_think_answer"
FULLTRACE_V5_FORCE_FINAL_MESSAGE = """Tool budget reached. You have received all available evidence and no tools are available now.
Do not emit a tool call. final_answer is not a function.
Your next response is terminal and must use exactly this format:
<think>
brief evidence synthesis
</think>
<answer>answer only</answer>
No text may appear outside the thinking block and the answer tags."""
FULLTRACE_V5_SYSTEM_PROMPT_APPENDIX = """STRICT RUNTIME OUTPUT CONTRACT — this overrides any earlier wording about answering directly:
- The only callable functions are navigate_with_keep and crop_view.
- For intermediate actions, use the normal Qwen function-call XML.
- When the runtime says the tool budget is reached, all tools are disabled. Do not call any function and do not emit final_answer as a function.
- The terminal assistant response must be exactly a brief evidence synthesis in a closed thinking block followed by one tagged answer:
<think>
brief evidence synthesis
</think>
<answer>answer only</answer>
The <answer> tags are mandatory for both choice and open questions. Do not emit text outside these two blocks."""


def _validate_terminal_contract(terminal_contract: str | None) -> None:
    if terminal_contract not in {None, FULLTRACE_V5_TERMINAL_CONTRACT}:
        raise ValueError(f"unsupported terminal_contract: {terminal_contract}")

def render_native_system_prompt(
    *,
    min_crop_calls: int = 0,
    min_distinct_crop_views: int = 0,
    terminal_contract: str | None = None,
) -> str:
    """Render the native function-calling prompt for one loop contract."""

    _validate_terminal_contract(terminal_contract)
    if terminal_contract == FULLTRACE_V5_TERMINAL_CONTRACT:
        base_prompt = render_native_system_prompt(
            min_crop_calls=min_crop_calls,
            min_distinct_crop_views=min_distinct_crop_views,
        )
        return base_prompt + "\n" + FULLTRACE_V5_SYSTEM_PROMPT_APPENDIX + "\n"

    if min_crop_calls == 0 and min_distinct_crop_views == 0:
        return NATIVE_SYSTEM_PROMPT
    prompt = NATIVE_SYSTEM_PROMPT.replace(
        "   Skip cropping only when the question is answerable from low-power evidence.",
        "   High-power verification is required even when low-power evidence appears sufficient.",
    )
    return (
        prompt
        + "\nLong-exploration contract (enforced by the runtime):\n"
        + f"- Make at least {min_crop_calls} successful crop_view calls before "
        "answering, even when low-power evidence appears sufficient.\n"
        + f"- Use at least {min_distinct_crop_views} distinct returned view_id "
        "values. Until that budget is met, inspect a new navigation view on "
        "each crop.\n"
        "- Compare the high-power evidence across views. Use an additional crop "
        "when morphology is heterogeneous, conflicting, or ambiguous.\n"
    )


_QUESTION_KINDS = {"choice", "open", "judgement_yesno", "judgement_other"}
_INLINE_OPTION = re.compile(r"(?:^|\s)([A-Z]+)\)\s*", re.IGNORECASE)


def option_label(index: int) -> str:
    """Match the evaluator's Excel-style A..Z, AA.. option labels."""

    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("option index must be a non-negative integer")
    characters = []
    value = index + 1
    while value:
        value, remainder = divmod(value - 1, 26)
        characters.append(chr(ord("A") + remainder))
    return "".join(reversed(characters))


def render_native_user_task(
    *,
    case_id: str,
    question: str,
    question_kind: str | None,
    options: Sequence[str] | None,
    output_format: str | None,
    terminal_contract: str | None = None,
) -> tuple[str, set[str]]:
    """Render the exact user prompt contract used by native Qwen3.5 SFT."""
    _validate_terminal_contract(terminal_contract)
    if question_kind is None:
        return f"Case {case_id}\nQuestion: {question}", set()
    if question_kind not in _QUESTION_KINDS:
        raise ValueError(f"unsupported question_kind: {question_kind}")
    normalized_options = list(options or [])
    lines = [
        f"Case {case_id}",
        f"Question: {question}",
        f"Question kind: {question_kind}",
    ]
    allowed: set[str] = set()
    if question_kind == "choice":
        if len(normalized_options) < 2:
            raise ValueError("choice questions require at least 2 options")
        if any(
            not isinstance(option, str) or not option.strip()
            for option in normalized_options
        ):
            raise ValueError("choice options must be non-empty strings")
        labels = [option_label(index) for index in range(len(normalized_options))]
        allowed = set(labels)
        inline_labels = {match.upper() for match in _INLINE_OPTION.findall(question)}
        if not set(labels).issubset(inline_labels):
            lines.append("Options:")
            lines.extend(
                f"{label}) {option.strip()}"
                for label, option in zip(labels, normalized_options, strict=True)
            )
        lines.append("Allowed option letters: " + ", ".join(labels))
        if terminal_contract == FULLTRACE_V5_TERMINAL_CONTRACT:
            lines.append(
                "The terminal <answer>...</answer> block must contain only one "
                "allowed option letter."
            )
        else:
            lines.append(
                "End with a normal assistant response containing only the allowed "
                "option letter."
            )
    else:
        if output_format == "option_letter":
            raise ValueError("non-choice questions cannot use option_letter output")
        if normalized_options:
            lines.append(
                "Permitted response categories: " + ", ".join(normalized_options)
            )
        if terminal_contract == FULLTRACE_V5_TERMINAL_CONTRACT:
            lines.append(
                "The terminal <answer>...</answer> block must contain a concise "
                "free-text answer."
            )
        else:
            lines.append(
                "End with a normal assistant response containing a concise free-text "
                "answer."
            )
    return "\n".join(lines), allowed
