from __future__ import annotations

import copy
import math
from typing import Any, Literal

TRACE_KEY = "wsi_process_trace_v1"
TRACE_SCHEMA_VERSION = "wsi_process_trace_v1"

Role = Literal["PRIMARY", "REGION_FORK"]
ActionKind = Literal["tool_call", "evidence_report", "handoff", "terminal", "environment"]
RuntimeEvent = Literal[
    "navigate_success",
    "crop_success",
    "region_fork_control",
    "grounded_evidence_report",
    "handoff",
    "terminal",
    "environment_auto_merge",
    "invalid",
]

_ROLES = {"PRIMARY", "REGION_FORK"}
_ACTION_KINDS = {"tool_call", "evidence_report", "handoff", "terminal", "environment"}
_RUNTIME_EVENTS = {
    "navigate_success",
    "crop_success",
    "region_fork_control",
    "grounded_evidence_report",
    "handoff",
    "terminal",
    "environment_auto_merge",
    "invalid",
}


def initialize_process_trace(extra_fields: dict[str, Any], *, mode: str) -> None:
    if mode not in {"single", "mas"}:
        raise ValueError(f"unsupported WSI process trace mode: {mode}")
    extra_fields[TRACE_KEY] = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "mode": mode,
        "append_only": True,
        "termination_reason": None,
        "steps": [],
    }


def process_trace(extra_fields: dict[str, Any]) -> dict[str, Any]:
    trace = extra_fields.get(TRACE_KEY)
    if not isinstance(trace, dict) or trace.get("schema_version") != TRACE_SCHEMA_VERSION:
        raise RuntimeError("WSI process trace was not initialized")
    return trace


def assistant_span_after(mask: list[int], previous_length: int) -> list[int]:
    indices = [index for index in range(previous_length, len(mask)) if int(mask[index]) == 1]
    if not indices:
        raise RuntimeError("assistant generation did not add response_mask=1 tokens")
    start, end = indices[0], indices[-1] + 1
    if indices != list(range(start, end)):
        raise RuntimeError("assistant token span is not contiguous")
    return [start, end]


def append_process_step(
    agent_data: Any,
    *,
    role: Role,
    action_kind: ActionKind,
    runtime_event: RuntimeEvent,
    assistant_token_span: list[int] | None,
    assistant_text: str | None,
    target_potential: float | None = None,
    penalty: float = 0.0,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    arguments: dict[str, Any] | None = None,
    observation_call_id: str | None = None,
    schema_ok: bool = True,
    format_valid: bool = True,
    tool_ok: bool | None = None,
    error_code: str | None = None,
    image_count: int = 0,
    duplicate: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if role not in _ROLES or action_kind not in _ACTION_KINDS:
        raise ValueError("invalid WSI trace role or action_kind")
    if runtime_event not in _RUNTIME_EVENTS:
        raise ValueError(f"invalid WSI runtime_event: {runtime_event}")
    if assistant_token_span is None:
        if assistant_text is not None:
            raise ValueError("assistant_text must be None when no assistant span exists")
    else:
        if (
            len(assistant_token_span) != 2
            or assistant_token_span[0] < 0
            or assistant_token_span[1] <= assistant_token_span[0]
        ):
            raise ValueError("invalid assistant_token_span")
        start, end = assistant_token_span
        mask = agent_data.response_mask
        if end > len(mask) or any(int(value) != 1 for value in mask[start:end]):
            raise ValueError("assistant_token_span includes non-assistant response tokens")
        if not isinstance(assistant_text, str):
            raise ValueError("assistant_text is required for assistant spans")
    if arguments is not None and not isinstance(arguments, dict):
        raise ValueError("trace arguments must be a parsed dict or None")
    if action_kind == "tool_call":
        if (
            not isinstance(tool_call_id, str)
            or not isinstance(observation_call_id, str)
            or tool_call_id != observation_call_id
        ):
            raise ValueError("tool_call_id and observation_call_id must be equal strings")
    elif observation_call_id is not None:
        raise ValueError("non-tool trace steps cannot have observation_call_id")
    if image_count < 0:
        raise ValueError("image_count must be non-negative")

    current = float(getattr(agent_data, "_wsi_process_potential", 0.0))
    if target_potential is None:
        after = current
    else:
        target = float(target_potential)
        if not math.isfinite(target) or target < current:
            raise ValueError("process potential must be finite and monotonic")
        after = target
    reward = after - current + float(penalty)
    agent_data._wsi_process_potential = after

    trace = process_trace(agent_data.extra_fields)
    record = {
        "step_index": len(trace["steps"]),
        "role": role,
        "action_kind": action_kind,
        "runtime_event": runtime_event,
        "assistant_token_span": copy.deepcopy(assistant_token_span),
        "assistant_text": assistant_text,
        "process_reward": reward,
        "potential_after": after,
        "tool_name": tool_name,
        "tool_call_id": tool_call_id,
        "arguments": copy.deepcopy(arguments),
        "observation_call_id": observation_call_id,
        "schema_ok": bool(schema_ok),
        "format_valid": bool(format_valid),
        "tool_ok": tool_ok,
        "error_code": error_code,
        "image_count": int(image_count),
        "duplicate": bool(duplicate),
        "details": copy.deepcopy(details or {}),
    }
    trace["steps"].append(copy.deepcopy(record))
    return copy.deepcopy(record)


def finalize_process_trace(extra_fields: dict[str, Any], reason: str) -> None:
    process_trace(extra_fields)["termination_reason"] = str(reason)
