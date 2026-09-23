"""External fail-closed reward manager for WSI TrajectoryRL training."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from neutral_open.wsi_agent.mas_protocol import RegionForkInput
from neutral_open.wsi_agent.tool_catalog import validate_tool_arguments
from neutral_open.wsi_agent.verl_val_reward import (
    normalize_fulltrace_v5_terminal_continuation,
    parse_fulltrace_v5_terminal_answer,
)
from scripts.trajectory_rl_wsi.simplified_reward import compute_simplified_reward
from verl.utils.dataset.wsi_fulltrace_contract import option_label
from scripts.trajectory_rl_wsi.advantage import AssistantStepSignal, TrajectorySignal, encode_marker_row
from verl import DataProto
from verl.experimental.reward_loop.reward_manager import register
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase


TRACE_KEY = "wsi_process_trace_v1"
PAYLOAD_SCHEMA = "wsi_trajectory_rl_reward_v2"
NAVIGATE_TOOL = "navigate_with_keep"
CROP_TOOL = "crop_view"
REGION_FORK_TOOL = "region_fork"
ROLES = {"PRIMARY", "REGION_FORK"}
ACTIONS = {"tool_call", "evidence_report", "handoff", "terminal", "environment"}
TOOL_PROTOCOL_PENALTIES = {
    "generation_truncated": -0.50,
    "malformed_tool_xml": -0.50,
    "invalid_parameter_json": -0.50,
    "duplicate_parameter": -0.50,
    "unexpected_parameter_text": -0.50,
    "empty_tool_arguments": -0.50,
    "first_action_not_tool_call": -0.50,
    "first_tool_not_navigation": -0.50,
    "duplicate_navigation": -0.50,
    "unknown_tool": -0.50,
    "multiple_or_malformed_tool_calls": -0.50,
    "invalid_tool_schema": -0.35,
    "invalid_view_id": -0.35,
    "invalid_bbox": -0.35,
}
EVENTS = {
    "navigate_success",
    "crop_success",
    "region_fork_control",
    "grounded_evidence_report",
    "handoff",
    "terminal",
    "environment_auto_merge",
    "invalid",
}
TERMINATION_REASONS = {
    "terminal_answer",
    "terminal_before_navigation",
    "terminal_before_mas_handoff",
    "invalid_tool_action",
    "max_turns",
    "max_response_length",
    "invalid",
}
REQUIRED_STEP_FIELDS = {
    "step_index",
    "role",
    "action_kind",
    "runtime_event",
    "assistant_token_span",
    "assistant_text",
    "process_reward",
    "potential_after",
    "tool_name",
    "tool_call_id",
    "observation_call_id",
    "arguments",
    "schema_ok",
    "format_valid",
    "tool_ok",
    "error_code",
    "image_count",
    "duplicate",
    "details",
}
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _fields(value: Mapping[str, Any], required: set[str], label: str) -> None:
    missing = required - value.keys()
    if missing:
        raise ValueError(f"{label} missing required fields: {sorted(missing)}")


def _bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{label} must be bool")
    return value


def _string(value: Any, label: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value):
        raise ValueError(f"{label} must be a string")
    return value


def _assistant_text(value: Any, label: str) -> str:
    """Recover a scalar text value after Ray/NumPy object transport.

    Agent-loop traces are written with scalar strings. Ray/NumPy object transport
    can nevertheless deserialize an individual multimodal assistant content value
    as a one-element list. That is a representation change, not a model action;
    normalize only this unambiguous case before the normal strict parsers inspect
    the tool XML or fulltrace-v5 terminal envelope.
    """
    if isinstance(value, str):
        return _string(value, label)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], str):
        return _string(value[0], label)
    raise ValueError(f"{label} must be a string or a one-element text transport list")


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be finite numeric")
    return float(value)


def _choice(value: Any, label: str, *, option_count: int = 26, strip: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be exactly one uppercase choice label")
    normalized = value.strip() if strip else value
    if option_count < 2:
        raise ValueError("option_count must be at least 2")
    allowed = {option_label(index) for index in range(option_count)}
    if normalized not in allowed:
        raise ValueError(f"{label} must be exactly one allowed uppercase choice label")
    return normalized


def _fulltrace_v5_answer(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must use the fulltrace-v5 terminal envelope")
    normalized = normalize_fulltrace_v5_terminal_continuation(value)
    answer = parse_fulltrace_v5_terminal_answer(normalized)
    if answer is None:
        raise ValueError(f"{label} must use the fulltrace-v5 terminal envelope")
    return answer


def _fulltrace_v5_choice(value: Any, label: str, *, option_count: int) -> str:
    return _choice(
        _fulltrace_v5_answer(value, label),
        label,
        option_count=option_count,
    )


def _ground_truth_choice(value: Any) -> tuple[str, int]:
    ground_truth = _mapping(value, "reward_model.ground_truth")
    required = {"answer_index0", "answer_number", "answer_letter", "answer_text", "options"}
    _fields(ground_truth, required, "reward_model.ground_truth")
    options = ground_truth["options"]
    if (
        not isinstance(options, Sequence)
        or isinstance(options, str | bytes)
        or len(options) < 2
        or any(not isinstance(option, str) or not option for option in options)
    ):
        raise ValueError("ground_truth.options must contain at least 2 nonempty strings")
    index0 = ground_truth["answer_index0"]
    if isinstance(index0, bool) or not isinstance(index0, int) or not 0 <= index0 < len(options):
        raise ValueError("ground_truth.answer_index0 is invalid")
    letter = option_label(index0)
    answer_number = ground_truth["answer_number"]
    if (
        isinstance(answer_number, bool)
        or not isinstance(answer_number, int)
        or answer_number != index0 + 1
        or ground_truth["answer_letter"] != letter
        or ground_truth["answer_text"] != options[index0]
    ):
        raise ValueError("ground_truth choice fields are inconsistent")
    return _choice(letter, "ground_truth.answer_letter", option_count=len(options)), len(options)


def _shape(value: Any, label: str) -> tuple[int, int]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes) or len(value) != 2:
        raise ValueError(f"{label} must be a two-element shape")
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in value):
        raise ValueError(f"{label} must contain positive integers")
    return int(value[0]), int(value[1])


def _valid_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def _runtime_feature_binding(value: Any) -> dict[str, Any]:
    extra_info = _mapping(value, "extra_info")
    _fields(extra_info, {"feature_path", "feature_contract"}, "extra_info")
    path = _string(extra_info["feature_path"], "extra_info.feature_path")
    if not os.path.isabs(path) or not path.endswith(".h5"):
        raise ValueError("extra_info.feature_path must be an absolute .h5 path")
    contract = _mapping(extra_info["feature_contract"], "extra_info.feature_contract")
    _fields(
        contract,
        {
            "version",
            "contract_version",
            "pooled",
            "encoder",
            "mag",
            "target_magnification",
            "patch_read_size",
            "features",
            "coords",
            "h5_sha256",
            "coordinate_sha256",
        },
        "extra_info.feature_contract",
    )
    features = _mapping(contract["features"], "extra_info.feature_contract.features")
    coords = _mapping(contract["coords"], "extra_info.feature_contract.coords")
    h5_sha = _mapping(contract["h5_sha256"], "extra_info.feature_contract.h5_sha256")
    coord_sha = _mapping(
        contract["coordinate_sha256"],
        "extra_info.feature_contract.coordinate_sha256",
    )
    validated_h5_sha = {
        key: _valid_sha256(h5_sha.get(key), f"feature_contract.h5_sha256.{key}")
        for key in ("patch_features_h5", "patch_h5")
    }
    validated_coord_sha = {
        key: _valid_sha256(coord_sha.get(key), f"feature_contract.coordinate_sha256.{key}")
        for key in ("feature_coords", "patch_coords", "canonical")
    }
    if (
        contract["version"] != "keep-patch-features-mag20-v2"
        or contract["contract_version"] != "keep-runtime-contract-v2"
        or _bool(contract["pooled"], "extra_info.feature_contract.pooled")
        or contract["encoder"] != "keep"
        or contract["mag"] != 20
        or contract["target_magnification"] != 20
        or contract["patch_read_size"] != 256
        or features.get("dataset") != "features"
        or features.get("shape") != "[N,768]"
        or features.get("dtype") != "float32"
        or coords.get("dataset") != "coords"
        or coords.get("shape") != "[N,2]"
        or coords.get("dtype") != "int64"
    ):
        raise ValueError("extra_info does not bind an unpooled KEEP 20x patch feature H5")
    return {
        "feature_path": path,
        "h5_sha256": validated_h5_sha,
        "coordinate_sha256": validated_coord_sha,
    }


def _keep_contract(details_value: Any, label: str, expected_feature_binding: dict[str, Any]) -> None:
    details = _mapping(details_value, f"{label}.details")
    _fields(details, {"feature_path", "feature_contract"}, f"{label}.details")
    path = _string(details["feature_path"], f"{label}.details.feature_path")
    contract = _mapping(details["feature_contract"], f"{label}.details.feature_contract")
    required = {
        "contract_version",
        "kind",
        "features_shape",
        "coords_shape",
        "pooled",
        "encoder",
        "feature_magnification",
        "feature_patch_read_size",
        "coordinate_equality",
        "h5_sha256",
        "coordinate_sha256",
    }
    _fields(required=required, value=contract, label=f"{label}.details.feature_contract")
    h5_sha = _mapping(contract["h5_sha256"], f"{label}.details.feature_contract.h5_sha256")
    coord_sha = _mapping(
        contract["coordinate_sha256"],
        f"{label}.details.feature_contract.coordinate_sha256",
    )
    runtime_h5_sha = {
        key: _valid_sha256(h5_sha.get(key), f"{label}.details.feature_contract.h5_sha256.{key}")
        for key in ("patch_features_h5", "patch_h5")
    }
    runtime_coord_sha = {
        key: _valid_sha256(coord_sha.get(key), f"{label}.details.feature_contract.coordinate_sha256.{key}")
        for key in ("feature_coords", "patch_coords", "canonical")
    }
    expected_h5_sha = _mapping(
        expected_feature_binding.get("h5_sha256"),
        "expected feature binding h5_sha256",
    )
    expected_coord_sha = _mapping(
        expected_feature_binding.get("coordinate_sha256"),
        "expected feature binding coordinate_sha256",
    )
    if not os.path.isabs(path) or not path.endswith(".h5"):
        raise ValueError("navigate feature_path must be an absolute .h5 path")
    if (
        runtime_h5_sha != expected_h5_sha
        or runtime_coord_sha != expected_coord_sha
    ):
        raise ValueError("navigate feature digests differ from this rollout's dataset binding")
    if (
        contract["contract_version"] != "keep-runtime-contract-v2"
        or contract["kind"] != "patch_features_h5"
        or _bool(contract["pooled"], "pooled")
        or contract["encoder"] != "keep"
        or contract["feature_magnification"] != 20
        or contract["feature_patch_read_size"] != 256
        or contract["coordinate_equality"] != "exact_rowwise"
    ):
        raise ValueError("navigate requires KEEP mag20/256 unpooled patch_features_h5")
    feature_count, feature_dim = _shape(contract["features_shape"], "features_shape")
    coord_count, coord_dim = _shape(contract["coords_shape"], "coords_shape")
    if (
        feature_count <= 1
        or feature_dim != 768
        or coord_count != feature_count
        or coord_dim != 2
    ):
        raise ValueError("declared KEEP shapes are not aligned unpooled KEEP features")


def _span(value: Any, label: str) -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, str | bytes) or len(value) != 2:
        raise ValueError(f"{label} must be [start,end] or None")
    start, end = value
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (start, end)):
        raise ValueError(f"{label} must contain integers")
    if start < 0 or end <= start:
        raise ValueError(f"{label} is invalid")
    return start, end


def _parse_step(raw_value: Any, index: int) -> dict[str, Any]:
    label = f"trace.steps[{index}]"
    raw = _mapping(raw_value, label)
    _fields(raw, REQUIRED_STEP_FIELDS, label)
    step_index = raw["step_index"]
    if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index != index:
        raise ValueError(f"{label}.step_index must equal its append-only position")
    image_count = raw["image_count"]
    if isinstance(image_count, bool) or not isinstance(image_count, int) or image_count < 0:
        raise ValueError(f"{label}.image_count must be nonnegative int")
    action = _string(raw["action_kind"], f"{label}.action_kind")
    event = _string(raw["runtime_event"], f"{label}.runtime_event")
    role = _string(raw["role"], f"{label}.role")
    if action not in ACTIONS or event not in EVENTS or role not in ROLES:
        raise ValueError(
            f"{label} has unsupported role/action/event: "
            f"role={role!r} action={action!r} event={event!r}"
        )
    span = _span(raw["assistant_token_span"], f"{label}.assistant_token_span")
    assistant_text = raw["assistant_text"]
    if span is None:
        if action not in {"handoff", "environment"} or assistant_text is not None:
            raise ValueError(f"{label} span=None is only valid for runtime-only records")
    elif action in {"handoff", "environment"}:
        raise ValueError(f"{label} runtime-only record cannot have assistant span")
    else:
        assistant_text = _assistant_text(assistant_text, f"{label}.assistant_text")
    tool_ok = raw["tool_ok"]
    if action == "tool_call":
        tool_ok = _bool(tool_ok, f"{label}.tool_ok")
    elif tool_ok is not None:
        raise ValueError(f"{label}.tool_ok must be None for non-tool steps")
    details = _mapping(raw["details"], f"{label}.details")
    tool_call_count = details.get("tool_call_count")
    if action == "tool_call" and (
        isinstance(tool_call_count, bool) or not isinstance(tool_call_count, int) or tool_call_count < 1
    ):
        raise ValueError(f"{label}.details.tool_call_count must be positive int")
    return {
        "index": step_index,
        "role": role,
        "action": action,
        "event": event,
        "span": span,
        "text": assistant_text,
        "recorded_reward": _finite(raw["process_reward"], f"{label}.process_reward"),
        "recorded_potential": _finite(raw["potential_after"], f"{label}.potential_after"),
        "tool": raw["tool_name"],
        "tool_call_id": raw["tool_call_id"],
        "observation_call_id": raw["observation_call_id"],
        "args": raw["arguments"],
        "schema_ok": _bool(raw["schema_ok"], f"{label}.schema_ok"),
        "format": _bool(raw["format_valid"], f"{label}.format_valid"),
        "tool_ok": tool_ok,
        "error": raw["error_code"],
        "duplicate": _bool(raw["duplicate"], f"{label}.duplicate"),
        "image_count": image_count,
        "details": details,
        "tool_call_count": tool_call_count,
    }


def _tool_status(
    step: dict[str, Any], mode: str, label: str, expected_feature_binding: dict[str, Any]
) -> tuple[bool, bool]:
    tool = step["tool"]
    allowlist = (
        {NAVIGATE_TOOL, CROP_TOOL, REGION_FORK_TOOL}
        if mode == "mas" and step["role"] == "PRIMARY"
        else {NAVIGATE_TOOL, CROP_TOOL}
        if step["role"] == "PRIMARY"
        else {CROP_TOOL}
    )
    allowed = isinstance(tool, str) and tool in allowlist and (mode == "mas" or step["role"] == "PRIMARY")
    schema_valid = step["tool_call_count"] == 1 and allowed
    if schema_valid:
        try:
            if tool == REGION_FORK_TOOL:
                RegionForkInput.model_validate(step["args"])
            else:
                validate_tool_arguments(tool, step["args"])
        except (TypeError, ValueError):
            schema_valid = False
    if step["schema_ok"] != schema_valid:
        raise ValueError(f"{label}.schema_ok contradicts shared runtime schema")
    expected_format = isinstance(step["args"], dict)
    if step["format"] != expected_format:
        raise ValueError(f"{label}.format_valid contradicts parsed JSON-object contract")
    if not isinstance(step["tool_call_id"], str) or not step["tool_call_id"]:
        raise ValueError(f"{label}.tool_call_id must be nonempty")
    if (
        not isinstance(step["observation_call_id"], str)
        or not step["observation_call_id"]
        or step["observation_call_id"] != step["tool_call_id"]
    ):
        raise ValueError(f"{label} tool_call_id/observation_call_id must be nonempty and equal")
    if step["tool_call_count"] != 1:
        if (
            step["tool_ok"]
            or step["schema_ok"]
            or step["event"] != "invalid"
            or step["error"] != "multiple_or_malformed_tool_calls"
        ):
            raise ValueError(f"{label} multiple tool calls contradict runtime failure contract")
        return expected_format, False
    if step["tool_ok"]:
        expected_event = {
            NAVIGATE_TOOL: "navigate_success",
            CROP_TOOL: "crop_success",
            REGION_FORK_TOOL: "region_fork_control",
        }[tool]
        if step["error"] is not None or step["event"] != expected_event or not expected_format:
            raise ValueError(f"{label} has inconsistent tool success fields")
        if tool == NAVIGATE_TOOL:
            _keep_contract(step["details"], label, expected_feature_binding)
        return True, True
    if not isinstance(step["error"], str) or not step["error"] or step["event"] != "invalid":
        raise ValueError(f"{label} failed tool requires event=invalid and error_code")
    return expected_format, False


def _runtime_status(step: dict[str, Any], mode: str, label: str) -> tuple[bool, bool]:
    empty_tool_fields = (
        step["tool"] is None
        and step["tool_call_id"] is None
        and step["observation_call_id"] is None
        and step["args"] is None
        and step["tool_ok"] is None
        and not step["duplicate"]
    )
    if not empty_tool_fields:
        raise ValueError(f"{label} non-tool fields contradict protocol")
    expected_format = step["span"] is None or step["format"]
    if step["span"] is not None and not step["format"]:
        expected_format = False
    if step["event"] == "invalid":
        if step["schema_ok"]:
            raise ValueError(f"{label} invalid runtime event requires schema_ok=false")
        if not isinstance(step["error"], str) or not step["error"]:
            raise ValueError(f"{label} invalid event requires error_code")
        if step["action"] == "terminal":
            expected_error = (
                "terminal_before_navigation"
                if mode == "single"
                else "terminal_before_mas_handoff"
            )
            if step["role"] != "PRIMARY" or step["error"] != expected_error:
                raise ValueError(f"{label} invalid terminal contradicts mode/role/error contract")
        elif step["action"] == "evidence_report":
            if (
                mode != "mas"
                or step["role"] != "REGION_FORK"
                or step["error"]
                not in {"evidence_handoff_failed", "ungrounded_or_malformed_evidence_report"}
            ):
                raise ValueError(f"{label} invalid evidence contradicts mode/role/error contract")
        else:
            raise ValueError(f"{label} invalid runtime event is unsupported for this action")
        return expected_format, False
    if not step["schema_ok"]:
        raise ValueError(f"{label} valid runtime event requires schema_ok=true")
    if step["error"] is not None:
        raise ValueError(f"{label} valid runtime event cannot have error_code")
    expected = {
        "evidence_report": ("mas", "REGION_FORK", "grounded_evidence_report"),
        "handoff": ("mas", "REGION_FORK", "handoff"),
        "environment": ("mas", "PRIMARY", "environment_auto_merge"),
        "terminal": (mode, "PRIMARY", "terminal"),
    }.get(step["action"])
    if expected is None or (mode, step["role"], step["event"]) != expected:
        raise ValueError(f"{label} valid runtime event contradicts mode/role/action contract")
    if step["action"] in {"handoff", "environment"} and not step["format"]:
        raise ValueError(f"{label} runtime-only event must be format_valid")
    return expected_format, True


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6)


def _tool_violation_penalty(step: dict[str, Any]) -> float:
    if step["action"] != "tool_call" or step["tool_ok"]:
        return 0.0
    error_code = step["error"]
    return TOOL_PROTOCOL_PENALTIES.get(error_code, -0.25)


def _tool_efficiency_score(
    tool_action_count: int,
    invalid_actions: int,
    duplicate_actions: int,
) -> float:
    """Score a successful trajectory's tool budget without rewarding under-exploration.

    Every emitted tool action consumes one slot, including invalid or duplicate
    calls. Their protocol/process penalties remain independent from this
    budget score, so they cannot become free exploratory actions.
    """
    if tool_action_count <= 10:
        base = 1.0
    elif tool_action_count == 11:
        base = 0.9
    elif tool_action_count == 12:
        base = 0.8
    else:
        base = 0.0
    return max(0.0, base - 0.15 * invalid_actions - 0.10 * duplicate_actions)


def evaluate_trace(
    trace_value: Any, ground_truth: Any, expected_feature_binding: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, float]]:
    trace = _mapping(trace_value, TRACE_KEY)
    _fields(trace, {"schema_version", "mode", "append_only", "termination_reason", "steps"}, TRACE_KEY)
    if trace["schema_version"] != TRACE_KEY or not _bool(trace["append_only"], "trace.append_only"):
        raise ValueError("trace must be append-only wsi_process_trace_v1")
    mode = trace["mode"]
    if mode not in {"single", "mas"}:
        raise ValueError("trace.mode must be single or mas")
    termination_reason = trace["termination_reason"]
    if termination_reason not in TERMINATION_REASONS:
        raise ValueError("trace.termination_reason is unsupported")
    raw_steps = trace["steps"]
    if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, str | bytes) or not raw_steps:
        raise ValueError("trace.steps must be nonempty")
    steps = [_parse_step(raw, i) for i, raw in enumerate(raw_steps)]
    assistant_steps = [step for step in steps if step["span"] is not None]
    previous_end = 0
    for step in assistant_steps:
        start, end = step["span"]
        if start < previous_end:
            raise ValueError("assistant spans must be ordered and non-overlapping")
        previous_end = end
    truth_letter, option_count = _ground_truth_choice(ground_truth)
    terminal = steps[-1] if steps[-1]["action"] == "terminal" else None
    if terminal is not None and terminal["role"] != "PRIMARY":
        raise ValueError("terminal record must use role=PRIMARY")
    if termination_reason in {
        "terminal_answer", "terminal_before_navigation", "terminal_before_mas_handoff"
    } and terminal is None:
        raise ValueError("terminal termination reason requires a final terminal record")
    if termination_reason == "terminal_answer" and terminal is not None and terminal["event"] != "terminal":
        raise ValueError("terminal_answer requires runtime_event=terminal")
    if termination_reason in {"terminal_before_navigation", "terminal_before_mas_handoff"}:
        if (
            terminal is None
            or terminal["event"] != "invalid"
            or terminal["error"] != termination_reason
        ):
            raise ValueError("early terminal reason requires its matching invalid terminal record")
    terminal_choice = None
    if terminal is not None:
        try:
            _fulltrace_v5_answer(terminal["text"], "terminal assistant_text")
            observed_terminal_format = True
        except ValueError:
            observed_terminal_format = False
        if terminal["format"] is not observed_terminal_format:
            raise ValueError(
                "terminal format_valid contradicts the fulltrace-v5 parser"
            )
        try:
            terminal_choice = _fulltrace_v5_choice(
                terminal["text"],
                "terminal assistant_text",
                option_count=option_count,
            )
        except ValueError:
            terminal_choice = None
    answer = terminal_choice == truth_letter
    terminal_contract_ok = (
        termination_reason == "terminal_answer"
        and terminal is not None
        and terminal["event"] == "terminal"
        and terminal_choice is not None
    )

    potential = 0.0
    signals: list[AssistantStepSignal] = []
    navigate = primary_crop = region_fork = report = handoff = primary_terminal = False
    single_crops = fork_crops = 0
    violation_process_total = 0.0
    tool_actions = invalid_actions = duplicate_actions = 0
    tool_format_all = tool_schema_all = tool_state_all = True
    last_assistant_index = max(i for i, step in enumerate(steps) if step["span"] is not None)
    terminal_format_valid = bool(
        terminal_contract_ok and terminal is not None and terminal["format"]
    )
    for i, step in enumerate(steps):
        label, action = f"trace.steps[{i}]", step["action"]
        if mode == "single" and step["role"] != "PRIMARY":
            raise ValueError("single trace cannot contain REGION_FORK")
        if action == "tool_call":
            format_ok, execution_ok = _tool_status(step, mode, label, expected_feature_binding)
            tool_actions += 1
            tool_format_all &= format_ok
            tool_schema_all &= step["schema_ok"]
            tool_state_all &= execution_ok
        else:
            format_ok, execution_ok = _runtime_status(step, mode, label)
        action_invalid = not execution_ok
        if action_invalid:
            invalid_actions += 1
        if step["duplicate"]:
            duplicate_actions += 1

        # Audit the immutable trace using the original potential shaping. This
        # is deliberately separate from the marker below: historical positive
        # potential deltas never become trainable process rewards.
        raw_local = (
            _tool_violation_penalty(step)
            if action == "tool_call"
            else (-0.25 if action_invalid else 0.0)
        )
        if step["duplicate"]:
            raw_local -= 0.10
        eligible, next_potential = execution_ok and not step["duplicate"], potential

        if eligible and action == "tool_call":
            if step["tool"] == NAVIGATE_TOOL:
                if step["role"] != "PRIMARY":
                    raise ValueError("navigate is PRIMARY-only")
                navigate = True
                next_potential = max(next_potential, 0.2 if mode == "single" else 0.1)
            elif step["tool"] == REGION_FORK_TOOL:
                if mode != "mas" or step["role"] != "PRIMARY":
                    raise ValueError("region_fork is MAS PRIMARY-only")
                if not primary_crop:
                    raise ValueError("region_fork requires a successful PRIMARY crop")
                if region_fork:
                    raise ValueError("region_fork may succeed only once")
                region_fork = True
            elif mode == "single":
                if not navigate:
                    raise ValueError("successful crop before navigate")
                single_crops += 1
                next_potential = max(next_potential, 0.8 if single_crops == 1 else 1.0)
            elif step["role"] == "PRIMARY":
                if not navigate:
                    raise ValueError("successful PRIMARY crop before navigate")
                primary_crop = True
                next_potential = max(next_potential, 0.3)
            else:
                if not primary_crop or not region_fork:
                    raise ValueError("successful REGION_FORK crop before explicit region_fork")
                fork_crops += 1
                next_potential = max(next_potential, 0.55 if fork_crops == 1 else 0.7)
        elif eligible and action == "evidence_report":
            if mode != "mas" or step["role"] != "REGION_FORK" or step["event"] != "grounded_evidence_report":
                raise ValueError("grounded Evidence Report is MAS REGION_FORK-only")
            if fork_crops < 2:
                raise ValueError("grounded report requires two fork crops")
            report, next_potential = True, max(next_potential, 0.9)
        elif eligible and action == "handoff":
            if mode != "mas" or step["role"] != "REGION_FORK" or step["event"] != "handoff" or not report:
                raise ValueError("handoff requires grounded MAS REGION_FORK report")
            handoff = True
        elif eligible and action == "environment":
            if mode != "mas" or step["role"] != "PRIMARY" or step["event"] != "environment_auto_merge":
                raise ValueError("environment record must be MAS PRIMARY auto merge")
            if not handoff:
                raise ValueError("environment auto merge requires handoff")
        elif eligible and action == "terminal":
            if step["role"] != "PRIMARY" or step["event"] != "terminal":
                raise ValueError("terminal must be PRIMARY")
            primary_terminal = True
            if mode == "mas" and handoff:
                next_potential = max(next_potential, 1.0)

        termination_failed = not terminal_contract_ok
        if i == last_assistant_index and termination_failed:
            if not action_invalid and termination_reason != "terminal_answer":
                raw_local -= 0.25

        raw_local += next_potential - potential
        potential = next_potential
        if not _close(step["recorded_reward"], raw_local) or not _close(step["recorded_potential"], potential):
            raise ValueError(f"{label} recorded process_reward/potential_after disagrees with recomputation")

        if step["span"] is not None:
            violation = 0.0
            if action_invalid:
                violation += (
                    _tool_violation_penalty(step)
                    if action == "tool_call"
                    else -0.25
                )
            if step["duplicate"]:
                violation -= 0.10
            # A malformed non-terminal assistant action is a direct format
            # violation. The final action is covered once by the stricter
            # terminal contract below.
            if not format_ok and i != last_assistant_index and not action_invalid:
                violation += (
                    _tool_violation_penalty(step)
                    if action == "tool_call"
                    else -0.25
                )
            if i == last_assistant_index and terminal is None and not action_invalid:
                violation -= 0.25
            if action == "terminal" and not action_invalid and not terminal_format_valid:
                violation += (
                    _tool_violation_penalty(step)
                    if action == "tool_call"
                    else -0.25
                )
            violation_process_total += violation
            signals.append(AssistantStepSignal(step["span"][0], step["span"][1], violation))

    evidence = navigate and (
        single_crops >= 1 if mode == "single"
        else primary_crop
        and region_fork
        and fork_crops >= 2
        and report
        and handoff
        and primary_terminal
    )
    success = int(answer and evidence and terminal_format_valid)
    # Graded single-agent tool protocol: legal navigation, XML parsing,
    # schema/state validity, then a strict terminal transition. The transport
    # keeps the historical format_score key for marker compatibility.
    format_score = (
        0.30 * float(navigate)
        + 0.30 * float(tool_actions > 0 and tool_format_all)
        + 0.25 * float(tool_actions > 0 and tool_schema_all and tool_state_all)
        + 0.15 * float(terminal_format_valid)
    )
    evidence_quality = 0.0
    tool_efficiency = 0.0
    if success:
        evidence_quality = 0.8 if mode == "single" and single_crops == 1 else 1.0
        tool_efficiency = _tool_efficiency_score(
            tool_actions,
            invalid_actions,
            duplicate_actions,
        )
    payload = {
        "schema": PAYLOAD_SCHEMA,
        "gate": success,
        "format_score": format_score,
        "evidence_quality": evidence_quality,
        "tool_efficiency": tool_efficiency,
        "steps": [
            {"start": step.start, "end": step.end, "process_reward": step.process_reward}
            for step in signals
        ],
    }
    extras = {
        "r_answer": float(answer),
        "r_evidence": float(evidence),
        "r_format": float(terminal_format_valid),
        "r_tool_protocol": format_score,
        "r_process": violation_process_total,
        "r_gate": float(success),
    }
    return payload, extras



def _audit_trace(
    trace_value: Any,
    ground_truth: Any,
    extras: dict[str, float],
    runtime_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a non-training diagnostic record for one finished rollout."""
    trace = _mapping(trace_value, TRACE_KEY)
    steps = [_parse_step(raw, i) for i, raw in enumerate(trace["steps"])]
    truth_letter, option_count = _ground_truth_choice(ground_truth)
    terminal = steps[-1] if steps and steps[-1]["action"] == "terminal" else None
    terminal_text = terminal["text"] if terminal is not None else None
    tool_steps = [step for step in steps if step["action"] == "tool_call"]
    invalid_error_codes = [
        step["error"] for step in tool_steps if not step["tool_ok"] and step["error"]
    ]
    crop_steps = [step for step in tool_steps if step["tool"] == CROP_TOOL]
    crop_view_ids = {
        arguments.get("view_id")
        for step in crop_steps
        if isinstance((arguments := step["args"]), dict)
        and isinstance(arguments.get("view_id"), str)
    }
    runtime_fields = runtime_fields or {}
    assistant_turn_count = sum(step["span"] is not None for step in steps)
    context_image_count = runtime_fields.get("context_image_count", 0)
    context_image_max = runtime_fields.get("context_image_max", 0)
    parsed_choice = None
    if terminal is not None:
        try:
            parsed_choice = _fulltrace_v5_choice(
                terminal_text,
                "terminal assistant_text",
                option_count=option_count,
            )
        except ValueError:
            pass
    termination_reason = trace["termination_reason"]
    terminal_contract = bool(
        termination_reason == "terminal_answer"
        and terminal is not None
        and terminal["event"] == "terminal"
        and parsed_choice is not None
        and terminal["format"]
    )
    answer_correct = parsed_choice == truth_letter
    if int(extras["r_gate"]):
        category = "success"
    elif terminal is None:
        category = "terminal_missing"
    elif termination_reason != "terminal_answer":
        category = f"termination_{termination_reason}"
    elif parsed_choice is None:
        category = "terminal_not_fulltrace_v5_choice"
    elif not terminal_contract:
        category = "terminal_contract_invalid"
    elif not answer_correct:
        category = "wrong_choice"
    elif not int(extras["r_evidence"]):
        category = "evidence_incomplete"
    else:
        category = "gated_other"
    return {
        "termination_reason": termination_reason,
        "terminal_text": terminal_text,
        "terminal_choice": parsed_choice,
        "ground_truth_choice": truth_letter,
        "answer_correct": bool(answer_correct),
        "evidence_complete": bool(extras["r_evidence"]),
        "terminal_format_valid": bool(terminal_contract),
        "terminal_reached": terminal is not None,
        "tool_format_valid": bool(tool_steps and all(step["format"] for step in tool_steps)),
        "tool_schema_valid": bool(tool_steps and all(step["schema_ok"] for step in tool_steps)),
        "tool_state_valid": bool(tool_steps and all(step["tool_ok"] for step in tool_steps)),
        "tool_protocol_score": float(extras["r_tool_protocol"]),
        "invalid_action_error_code": invalid_error_codes[0] if invalid_error_codes else None,
        "invalid_action_error_codes": invalid_error_codes,
        "success": bool(extras["r_gate"]),
        "category": category,
        "assistant_turn_count": int(
            runtime_fields.get("assistant_turn_count", assistant_turn_count)
        ),
        "tool_action_count": int(
            runtime_fields.get("tool_action_count", len(tool_steps))
        ),
        "crop_count": int(runtime_fields.get("crop_count", len(crop_steps))),
        "distinct_crop_view_count": int(
            runtime_fields.get("distinct_crop_view_count", len(crop_view_ids))
        ),
        "duplicate_crop_count": int(
            runtime_fields.get(
                "duplicate_crop_count",
                sum(bool(step["duplicate"]) for step in crop_steps),
            )
        ),
        "force_final": bool(runtime_fields.get("force_final_injected", False)),
        "turn_limit_hit": bool(runtime_fields.get("turn_limit_hit", False)),
        "token_reserve_termination": bool(runtime_fields.get("token_reserve_termination", False)),
        "image_reserve_termination": bool(runtime_fields.get("image_reserve_termination", False)),
        "context_image_count": int(context_image_count or 0),
        "context_image_max": int(context_image_max or 0),
    }


def _choice_accuracy_from_terminal(
    terminal_text: Any,
    ground_truth: Any,
) -> float:
    """Score final-answer correctness independently from protocol validity."""

    truth_letter, option_count = _ground_truth_choice(ground_truth)
    if terminal_text is None:
        return 0.0
    try:
        text = _assistant_text(terminal_text, "terminal assistant_text")
    except ValueError:
        return 0.0
    answer_region = text.split("</think>")[-1]
    match = _ANSWER_RE.search(answer_region)
    if match is None:
        return 0.0
    try:
        predicted = _choice(
            match.group(1).strip(),
            "terminal answer",
            option_count=option_count,
        )
    except ValueError:
        return 0.0
    return float(predicted == truth_letter)


def _simplified_trajectory_reward(
    payload: Mapping[str, Any],
    extras: Mapping[str, float],
    audit: Mapping[str, Any],
    ground_truth: Any,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """Collapse effective signals into one trajectory-level scalar reward."""

    result = compute_simplified_reward(
        accuracy=_choice_accuracy_from_terminal(
            audit.get("terminal_text"), ground_truth
        ),
        protocol=float(extras["r_tool_protocol"]),
        process=float(extras["r_process"]),
    )
    score = result["score"]
    reward_payload = {
        "schema": PAYLOAD_SCHEMA,
        "reward_type": "simplified_effective_v1",
        # Reuse the existing graded scalar channel so the PO implementation is
        # unchanged. All other trainable channels are zeroed.
        "gate": 0,
        "format_score": score,
        "evidence_quality": 0.0,
        "tool_efficiency": 0.0,
        "source_process_steps": [dict(step) for step in payload["steps"]],
        "steps": [
            {
                "start": int(step["start"]),
                "end": int(step["end"]),
                "process_reward": 0.0,
            }
            for step in payload["steps"]
        ],
    }
    reward_extras = {
        "r_answer": result["acc"],
        "r_evidence": 0.0,
        "r_format": float(extras["r_format"]),
        "r_tool_protocol": result["protocol"],
        "r_process": result["process"],
        "r_gate": score,
    }
    reward_audit = dict(audit)
    reward_audit.update(
        {
            "training_reward": "simplified_effective_v1",
            "training_accuracy": bool(result["acc"]),
            "training_protocol": result["protocol"],
            "training_process": result["process"],
            "training_score": score,
            "success": bool(result["acc"]),
        }
    )
    return reward_payload, reward_extras, reward_audit


def _simplified_truncation_reward(
    payload: dict[str, Any],
    extras: dict[str, float],
    audit: dict[str, Any],
    trace_value: Any,
    response_length: int,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """Recompute the scalar when the optimization sample truncates the trace."""

    trace = _mapping(trace_value, TRACE_KEY)
    steps = [
        _parse_step(raw, index)
        for index, raw in enumerate(trace["steps"])
    ]
    visible_prefix: list[dict[str, Any]] = []
    truncated_action: dict[str, Any] | None = None
    for step in steps:
        span = step["span"]
        if span is not None and span[1] > response_length:
            truncated_action = step
            break
        visible_prefix.append(step)

    visible_tools = [
        step for step in visible_prefix if step["action"] == "tool_call"
    ]
    partial_tool = bool(
        truncated_action is not None
        and truncated_action["action"] == "tool_call"
    )
    navigation = any(
        step["tool"] == NAVIGATE_TOOL
        and step["event"] == "navigate_success"
        and step["tool_ok"] is True
        for step in visible_tools
    )
    arguments_valid = bool(
        visible_tools
        and not partial_tool
        and all(step["format"] for step in visible_tools)
    )
    schema_state_valid = bool(
        visible_tools
        and not partial_tool
        and all(
            step["schema_ok"] and step["tool_ok"] is True
            for step in visible_tools
        )
    )
    protocol = (
        0.30 * float(navigation)
        + 0.30 * float(arguments_valid)
        + 0.25 * float(schema_state_valid)
    )

    source_steps = payload.get("source_process_steps")
    if not isinstance(source_steps, Sequence):
        raise ValueError("simplified payload is missing source process steps")
    process = sum(
        float(step["process_reward"])
        for step in source_steps
        if int(step["end"]) <= response_length
    )
    process -= 0.50
    result = compute_simplified_reward(
        accuracy=0.0,
        protocol=protocol,
        process=process,
    )
    payload = dict(payload)
    payload["format_score"] = result["score"]
    payload["truncation_adjusted"] = True
    extras = dict(extras)
    extras.update(
        {
            "r_answer": 0.0,
            "r_format": 0.0,
            "r_tool_protocol": protocol,
            "r_process": process,
            "r_gate": result["score"],
        }
    )
    audit = dict(audit)
    audit.update(
        {
            "training_accuracy": False,
            "training_protocol": protocol,
            "training_process": process,
            "training_score": result["score"],
            "success": False,
            "category": "response_truncated",
        }
    )
    return payload, extras, audit

def _signal(payload_value: Any) -> TrajectorySignal:
    payload = _mapping(payload_value, "reward payload")
    _fields(
        payload,
        {"schema", "gate", "format_score", "evidence_quality", "tool_efficiency", "steps"},
        "reward payload",
    )
    gate = payload["gate"]
    if payload["schema"] != PAYLOAD_SCHEMA or type(gate) is not int or gate not in (0, 1):
        raise ValueError("invalid reward payload schema/gate")
    format_score = _finite(payload["format_score"], "reward payload format_score")
    scores: dict[str, float] = {"format_score": format_score}
    for name in ("evidence_quality", "tool_efficiency"):
        value = payload[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"reward payload {name} must be in [0,1]")
        scores[name] = float(value)
    if gate == 0 and (
        scores["evidence_quality"] != 0.0 or scores["tool_efficiency"] != 0.0
    ):
        raise ValueError("failed reward payload must not carry positive ranking scores")
    raw_steps = payload["steps"]
    if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, str | bytes) or not raw_steps:
        raise ValueError("reward payload steps must be nonempty")
    result = []
    for i, raw_value in enumerate(raw_steps):
        raw = _mapping(raw_value, f"payload.steps[{i}]")
        _fields(raw, {"start", "end", "process_reward"}, f"payload.steps[{i}]")
        start, end, reward = raw["start"], raw["end"], raw["process_reward"]
        if any(isinstance(x, bool) or not isinstance(x, int) for x in (start, end)):
            raise ValueError("payload span must be integer")
        process_reward = _finite(reward, "payload process_reward")
        if not -16.0 <= process_reward <= 0.0:
            raise ValueError("payload process_reward must be a non-positive violation penalty")
        result.append(AssistantStepSignal(start, end, process_reward))
    return TrajectorySignal(
        gate=gate,
        format_score=scores["format_score"],
        steps=tuple(result),
        evidence_quality=scores["evidence_quality"],
        tool_efficiency=scores["tool_efficiency"],
    )


def _response_mask(data: DataProto) -> torch.Tensor:
    responses = data.batch["responses"]
    if responses.ndim != 2:
        raise ValueError("responses must be rank-2")
    if "response_mask" in data.batch:
        mask = data.batch["response_mask"]
    else:
        attention = data.batch["attention_mask"]
        if attention.ndim != 2 or attention.shape[1] < responses.shape[1]:
            raise ValueError("attention_mask cannot define response mask")
        mask = attention[:, -responses.shape[1] :]
    if mask.shape != responses.shape or not bool(torch.logical_or(mask == 0, mask == 1).all()):
        raise ValueError("response mask must be binary and match responses")
    return mask


def _project_signal_to_visible_response(
    signal: TrajectorySignal, response_mask: torch.Tensor
) -> TrajectorySignal:
    """Fail closed when rollout text extends beyond the trainable response.

    The agent trace is recorded before verl truncates a response to
    ``data.max_response_length``. A terminal beyond that boundary is not a
    valid terminal in the optimisation sample, even when the untruncated
    runtime trace was well formed. Keep only visible assistant spans, force
    the correctness gate and all ranking scores to zero, and ensure the last
    visible assistant action has a non-positive terminal-format penalty.
    """

    response_length = response_mask.numel()
    if all(step.end <= response_length for step in signal.steps):
        return signal

    visible_steps: list[AssistantStepSignal] = []
    for step in signal.steps:
        if step.start >= response_length:
            break
        end = min(step.end, response_length)
        if end > step.start:
            visible_steps.append(AssistantStepSignal(step.start, end, step.process_reward))
    if not visible_steps:
        raise ValueError("response truncation removed every assistant action span")

    last = visible_steps[-1]
    visible_steps[-1] = AssistantStepSignal(
        last.start,
        last.end,
        min(last.process_reward, -0.25),
    )
    return TrajectorySignal(
        gate=0,
        format_score=0.0,
        steps=tuple(visible_steps),
        evidence_quality=0.0,
        tool_efficiency=0.0,
    )


def _constraint_failure_result(
    data: DataProto, error: Exception
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """Turn rollout-authored trace violations into finite negative reward.

    Dataset bindings and ground truth are validated before this fallback.  This
    path is only for inconsistencies authored by model/runtime trace fields, so
    one malformed rollout cannot abort the complete PPO batch.
    """

    mask = _response_mask(data)[0].detach().to(device="cpu")
    active = mask.to(dtype=torch.bool).tolist()
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for index, enabled in enumerate(active + [False]):
        if enabled and start is None:
            start = index
        elif not enabled and start is not None:
            spans.append((start, index))
            start = None
    if not spans:
        raise ValueError("constraint fallback requires at least one trainable response span") from error
    steps = [
        {"start": begin, "end": end, "process_reward": -0.5}
        for begin, end in spans
    ]
    payload = {
        "schema": PAYLOAD_SCHEMA,
        "gate": 0,
        "format_score": 0.0,
        "evidence_quality": 0.0,
        "tool_efficiency": 0.0,
        "steps": steps,
    }
    extras = {
        "r_answer": 0.0,
        "r_evidence": 0.0,
        "r_format": 0.0,
        "r_tool_protocol": 0.0,
        "r_process": float(-0.5 * len(spans)),
        "r_gate": 0.0,
    }
    audit = {
        "termination_reason": "reward_constraint_violation",
        "terminal_text": None,
        "terminal_choice": None,
        "ground_truth_choice": None,
        "answer_correct": False,
        "evidence_complete": False,
        "terminal_format_valid": False,
        "terminal_reached": False,
        "tool_format_valid": False,
        "tool_schema_valid": False,
        "tool_state_valid": False,
        "tool_protocol_score": 0.0,
        "invalid_action_error_code": "reward_constraint_violation",
        "invalid_action_error_codes": ["reward_constraint_violation"],
        "success": False,
        "category": "reward_constraint_violation",
        "assistant_turn_count": len(spans),
        "tool_action_count": 0,
        "crop_count": 0,
        "distinct_crop_view_count": 0,
        "duplicate_crop_count": 0,
        "force_final": False,
        "turn_limit_hit": False,
        "token_reserve_termination": False,
        "image_reserve_termination": False,
        "context_image_count": 0,
        "context_image_max": 0,
        "constraint_error": f"{type(error).__name__}: {error}",
    }
    return payload, extras, audit


@register("wsi_trajectory_rl")
class WsiTrajectoryRLRewardManager(RewardManagerBase):
    """Importlib RewardManagerBase implementation for canonical WSI traces."""

    def __init__(self, config, tokenizer, compute_score=None, **_: Any):
        super().__init__(config, tokenizer, compute_score)
        reward_cfg = config.get("reward", {}) if hasattr(config, "get") else {}
        reward_kwargs = (
            reward_cfg.get("reward_kwargs", {})
            if hasattr(reward_cfg, "get")
            else {}
        )
        self.simplified_reward = bool(
            reward_kwargs.get("simplified_effective", False)
        )

    async def run_single(self, data: DataProto) -> dict[str, Any]:
        # The first call occurs inside AgentLoopWorker on an unflattened
        # multi-turn trajectory.  A structured score would be passed to
        # torch.tensor(scores) there, and zero extra columns would later collide
        # with driver-computed values.  Defer both until the colocate phase.
        if "tool_extra_fields" in data.non_tensor_batch:
            return {"reward_score": None, "reward_extra_info": {}}
        if len(data) != 1:
            raise ValueError("run_single expects exactly one trajectory")
        item = data[0]
        if TRACE_KEY not in item.non_tensor_batch:
            raise ValueError(f"missing non_tensor trace: {TRACE_KEY}")
        reward_model = _mapping(item.non_tensor_batch.get("reward_model"), "reward_model")
        if "ground_truth" not in reward_model:
            raise ValueError("missing reward_model.ground_truth")
        _ground_truth_choice(reward_model["ground_truth"])
        expected_feature_binding = _runtime_feature_binding(item.non_tensor_batch.get("extra_info"))
        try:
            payload, extras = evaluate_trace(
                item.non_tensor_batch[TRACE_KEY], reward_model["ground_truth"], expected_feature_binding
            )
            audit = _audit_trace(
                item.non_tensor_batch[TRACE_KEY],
                reward_model["ground_truth"],
                extras,
                item.non_tensor_batch,
            )
        except (ValueError, AssertionError) as error:
            payload, extras, audit = _constraint_failure_result(data, error)
        if self.simplified_reward:
            payload, extras, audit = _simplified_trajectory_reward(
                payload,
                extras,
                audit,
                reward_model["ground_truth"],
            )
            response_length = _response_mask(data)[0].numel()
            if any(
                int(step["end"]) > response_length
                for step in payload["steps"]
            ):
                payload, extras, audit = _simplified_truncation_reward(
                    payload,
                    extras,
                    audit,
                    item.non_tensor_batch[TRACE_KEY],
                    response_length,
                )
        return {
            "reward_score": payload,
            "reward_extra_info": extras,
            "wsi_trajectory_rl_audit": audit,
        }

    @classmethod
    def assemble_rm_scores(cls, data: DataProto, scores: list[Any]) -> torch.Tensor:
        if len(scores) != len(data):
            raise ValueError("reward payload count must match batch")
        mask = _response_mask(data)
        encoded_rows = []
        for i, payload in enumerate(scores):
            signal = _signal(payload)
            response_truncated = any(
                step.end > mask[i].numel() for step in signal.steps
            )
            signal = _project_signal_to_visible_response(signal, mask[i])
            if (
                isinstance(payload, Mapping)
                and payload.get("reward_type") == "simplified_effective_v1"
            ):
                signal = TrajectorySignal(
                    gate=0,
                    format_score=(
                        float(payload["format_score"])
                        if response_truncated
                        else signal.format_score
                    ),
                    steps=tuple(
                        AssistantStepSignal(step.start, step.end, 0.0)
                        for step in signal.steps
                    ),
                    evidence_quality=0.0,
                    tool_efficiency=0.0,
                )
            try:
                encoded_rows.append(
                    encode_marker_row(signal, mask[i], dtype=torch.float32, device=mask.device)
                )
            except ValueError as exc:
                raise ValueError(
                    "invalid WSI TrajectoryRL trajectory signal at "
                    f"row={i}, response_length={mask[i].numel()}, signal={signal}"
                ) from exc
        return torch.stack(encoded_rows)
