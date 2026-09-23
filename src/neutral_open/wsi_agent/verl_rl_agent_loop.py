from __future__ import annotations

import json
from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop

from .mas_protocol import RegionForkInput
from .native_prompt import (
    FULLTRACE_V5_FORCE_FINAL_MESSAGE,
    FULLTRACE_V5_TERMINAL_CONTRACT,
)
from .tool_catalog import validate_tool_arguments
from .verl_eval_agent_loop import SftAlignedEvalToolAgentLoop
from .verl_val_reward import (
    normalize_fulltrace_v5_terminal_continuation,
    parse_fulltrace_v5_terminal_answer,
)
from .wsi_process_trace import (
    append_process_step,
    assistant_span_after,
    finalize_process_trace,
    initialize_process_trace,
)


class WsiProcessTraceMixin:
    """Capture verl-native tool results without changing verl core modules."""

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        result = await super()._call_tool(tool_call, tools_kwargs, agent_data)
        raw_metrics = result[2] if len(result) > 2 else {}
        metrics = dict(raw_metrics) if isinstance(raw_metrics, dict) else {}
        if metrics.get("ok") is not True and not metrics.get("error_code"):
            arguments, format_valid = self._parsed_tool_arguments(tool_call.arguments)
            active_tools = getattr(agent_data, "_active_tools", self.tools)
            known = tool_call.name in active_tools
            schema_ok = self._shared_schema_ok(tool_call.name, arguments, known and format_valid)
            if not known:
                error_code = "unknown_or_disallowed_tool"
            elif not schema_ok:
                error_code = "invalid_arguments"
            else:
                error_code = "tool_execution_error"
            metrics.update(
                {
                    "ok": False,
                    "schema_ok": schema_ok,
                    "call_id": (
                        agent_data._pending_tool_call_ids[0]
                        if agent_data._pending_tool_call_ids
                        else None
                    ),
                    "image_count": 0,
                    "error_code": error_code,
                }
            )
            result = (result[0], result[1], metrics)
        agent_data._wsi_last_tool_metrics = metrics
        return result

    @staticmethod
    def _parsed_tool_arguments(raw_arguments: Any) -> tuple[dict[str, Any] | None, bool]:
        try:
            parsed = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError):
            return None, False
        return (parsed, True) if isinstance(parsed, dict) else (None, False)

    @staticmethod
    def _shared_schema_ok(
        tool_name: str, arguments: dict[str, Any] | None, candidate: bool
    ) -> bool:
        if not candidate or arguments is None:
            return False
        try:
            if tool_name == "region_fork":
                RegionForkInput.model_validate(arguments)
            else:
                validate_tool_arguments(tool_name, arguments)
        except (TypeError, ValueError):
            return False
        return True

    def _assistant_text_from_span(self, agent_data: AgentData, span: list[int]) -> str:
        response_start = len(agent_data.prompt_ids) - len(agent_data.response_mask)
        if response_start < 0:
            raise RuntimeError("response mask exceeds the cumulative prompt sequence")
        response_ids = agent_data.prompt_ids[response_start:]
        start, end = span
        if end > len(response_ids):
            raise RuntimeError("assistant span exceeds the cumulative response sequence")
        text = self.tokenizer.decode(
            response_ids[start:end], skip_special_tokens=True
        )
        if not isinstance(text, str) or not text:
            raise RuntimeError("assistant token span did not decode to nonempty text")
        return text

    def _assistant_payload(self, agent_data: AgentData, previous_length: int) -> dict[str, Any]:
        span = assistant_span_after(agent_data.response_mask, previous_length)
        return {
            "assistant_token_span": span,
            "assistant_text": self._assistant_text_from_span(agent_data, span),
        }

    def _pending_tool_payload(
        self,
        agent_data: AgentData,
        assistant_payload: dict[str, Any],
        *,
        role: str,
    ) -> dict[str, Any]:
        tool_call_count = len(agent_data.tool_calls)
        call = agent_data.tool_calls[0]
        arguments, format_valid = self._parsed_tool_arguments(call.arguments)
        active_tools = getattr(agent_data, "_active_tools", self.tools)
        schema_ok = self._shared_schema_ok(
            call.name,
            arguments,
            tool_call_count == 1 and format_valid and call.name in active_tools,
        )
        return {
            **assistant_payload,
            "role": role,
            "tool_call_count": tool_call_count,
            "tool_name": call.name,
            "tool_call_id": (agent_data._pending_tool_call_ids[0] if agent_data._pending_tool_call_ids else None),
            "arguments": arguments,
            "format_valid": format_valid,
            "schema_ok": schema_ok,
        }

    @staticmethod
    def _action_signature(tool_name: str, arguments: dict[str, Any] | None) -> str:
        return json.dumps(
            [tool_name, arguments],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def _append_tool_trace(
        self,
        agent_data: AgentData,
        pending: dict[str, Any],
        metrics: dict[str, Any],
    ) -> None:
        tool_call_count = pending.get("tool_call_count")
        if isinstance(tool_call_count, bool) or not isinstance(tool_call_count, int) or tool_call_count < 1:
            raise ValueError("pending tool_call_count must be a positive integer")

        tool_ok = metrics.get("ok") is True
        schema_ok = bool(pending["schema_ok"] and metrics.get("schema_ok", True))
        format_valid = bool(pending["format_valid"])
        signature = self._action_signature(pending["tool_name"], pending["arguments"])
        seen = agent_data._wsi_successful_tool_signatures
        duplicate = bool(tool_ok and signature in seen)
        target_potential: float | None = None
        penalty = 0.0
        runtime_event = "invalid"
        if tool_ok and schema_ok and format_valid:
            if duplicate:
                penalty = -0.10
            else:
                seen.add(signature)
                target_potential = self._tool_target_potential(agent_data, pending["role"], pending["tool_name"])
            runtime_event = {
                "navigate_with_keep": "navigate_success",
                "crop_view": "crop_success",
                "region_fork": "region_fork_control",
            }.get(pending["tool_name"], "invalid")
        else:
            penalty = -0.25
        penalty += float(metrics.get("termination_penalty", 0.0) or 0.0)
        details: dict[str, Any] = {}
        for key in (
            "feature_path",
            "feature_contract",
            "tool_timing_seconds",
            "render_cache",
        ):
            if key in metrics:
                details[key] = metrics[key]
        details["tool_call_count"] = tool_call_count
        if metrics.get("call_id") is not None:
            details["backend_call_id"] = metrics["call_id"]
        append_process_step(
            agent_data,
            role=pending["role"],
            action_kind="tool_call",
            runtime_event=runtime_event,
            assistant_token_span=pending["assistant_token_span"],
            assistant_text=pending["assistant_text"],
            target_potential=target_potential,
            penalty=penalty,
            tool_name=pending["tool_name"],
            observation_call_id=metrics.get("call_id") or pending["tool_call_id"],
            tool_call_id=pending["tool_call_id"],
            arguments=pending["arguments"],
            schema_ok=schema_ok,
            format_valid=format_valid,
            tool_ok=tool_ok,
            error_code=metrics.get("error_code"),
            image_count=int(metrics.get("image_count", 0) or 0),
            duplicate=duplicate,
            details=details,
        )

    @staticmethod
    def _canonical_termination_reason(reason: str) -> str:
        if reason == "final_answer":
            return "terminal_answer"
        if "response_length" in reason:
            return "max_response_length"
        if "last_turn" in reason or "turn_limit" in reason or "max_turn" in reason:
            return "max_turns"
        if reason in {
            "terminal_before_navigation",
            "terminal_before_mas_handoff",
            "invalid_tool_action",
        }:
            return reason
        return "invalid"


class TrajectoryRLRlToolAgentLoop(WsiProcessTraceMixin, SftAlignedEvalToolAgentLoop):
    """TrajectoryRL rollout matching the standalone Stage1 evaluator contract."""

    def __init__(self, *args, **kwargs):
        ToolAgentLoop.__init__(self, *args, **kwargs)
        if self.max_parallel_calls != 1:
            raise ValueError("WSI TrajectoryRL RL requires max_parallel_calls=1")
        if self.max_assistant_turns != 3:
            raise ValueError("Stage1 TrajectoryRL RL requires max_assistant_turns=3")
        if self.apply_chat_template_kwargs.get("enable_thinking") is not True:
            raise RuntimeError(
                "Stage1 TrajectoryRL RL requires "
                "data.apply_chat_template_kwargs.enable_thinking=true"
            )

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        state = await super()._handle_pending_state(agent_data, sampling_params)
        initialize_process_trace(agent_data.extra_fields, mode="single")
        agent_data._wsi_process_potential = 0.0
        agent_data._wsi_successful_tool_signatures = set()
        agent_data._wsi_single_crop_successes = 0
        agent_data._wsi_pending_trace_step = None
        agent_data._fulltrace_v5_terminal_only = False
        agent_data.extra_fields["terminal_contract"] = FULLTRACE_V5_TERMINAL_CONTRACT
        return state

    async def _append_force_final_if_needed(self, agent_data: AgentData) -> None:
        if agent_data._force_final_injected or not self.max_assistant_turns:
            return
        if agent_data.assistant_turns != self.max_assistant_turns - 1:
            return
        if not self._navigation_complete(agent_data):
            return

        message = {"role": "user", "content": FULLTRACE_V5_FORCE_FINAL_MESSAGE}
        agent_data.messages.append(message)
        response_ids = await self.apply_chat_template(
            [message], remove_system_prompt=True
        )
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)

        agent_data._active_tools = {}
        agent_data._active_tool_schemas = []
        agent_data._fulltrace_v5_terminal_only = True
        agent_data._generation_prompt_ids = await self._render_generation_context(
            agent_data
        )
        agent_data._force_final_injected = True
        agent_data.extra_fields["force_final_injected"] = True
        agent_data.extra_fields["tools_disabled_after_budget"] = True

    def _tool_target_potential(self, agent_data: AgentData, role: str, tool_name: str) -> float:
        del role
        if tool_name == "navigate_with_keep":
            return max(float(agent_data._wsi_process_potential), 0.20)
        agent_data._wsi_single_crop_successes += 1
        return 0.80 if agent_data._wsi_single_crop_successes == 1 else 1.00

    def _terminate(self, agent_data: AgentData, reason: str) -> AgentState:
        state = super()._terminate(agent_data, reason)
        canonical = self._canonical_termination_reason(reason)
        agent_data.extra_fields["termination_reason"] = canonical
        if "wsi_process_trace_v1" in agent_data.extra_fields:
            finalize_process_trace(agent_data.extra_fields, canonical)
        return state

    async def _handle_generating_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
        ignore_termination: bool = False,
    ) -> AgentState:
        previous_length = len(agent_data.response_mask)
        state = await super()._handle_generating_state(
            agent_data, sampling_params, ignore_termination=ignore_termination
        )
        payload = self._assistant_payload(agent_data, previous_length)
        if agent_data.tool_calls:
            pending = self._pending_tool_payload(agent_data, payload, role="PRIMARY")
            if len(agent_data.tool_calls) != 1 or not pending["format_valid"]:
                append_process_step(
                    agent_data,
                    role="PRIMARY",
                    action_kind="tool_call",
                    runtime_event="invalid",
                    assistant_token_span=payload["assistant_token_span"],
                    assistant_text=payload["assistant_text"],
                    penalty=-0.25,
                    tool_name=pending["tool_name"],
                    tool_call_id=pending["tool_call_id"],
                    arguments=pending["arguments"],
                    schema_ok=False,
                    format_valid=pending["format_valid"],
                    observation_call_id=pending["tool_call_id"],
                    tool_ok=False,
                    error_code="multiple_or_malformed_tool_calls",
                    details={"tool_call_count": pending["tool_call_count"]},
                )
                return self._terminate(agent_data, "invalid_tool_action")
            if state == AgentState.TERMINATED:
                reason = agent_data.extra_fields.get("termination_reason", "max_response_length")
                append_process_step(
                    agent_data,
                    role="PRIMARY",
                    action_kind="tool_call",
                    runtime_event="invalid",
                    assistant_token_span=payload["assistant_token_span"],
                    assistant_text=payload["assistant_text"],
                    penalty=-0.25,
                    tool_name=pending["tool_name"],
                    tool_call_id=pending["tool_call_id"],
                    observation_call_id=pending["tool_call_id"],
                    arguments=pending["arguments"],
                    schema_ok=pending["schema_ok"],
                    format_valid=pending["format_valid"],
                    tool_ok=False,
                    error_code=str(reason),
                    details={"tool_call_count": pending["tool_call_count"]},
                )
                return state
            agent_data._wsi_pending_trace_step = pending
            return state

        valid_terminal = self._navigation_complete(agent_data)
        terminal_text = normalize_fulltrace_v5_terminal_continuation(
            payload["assistant_text"]
        )
        payload["assistant_text"] = terminal_text
        terminal_format_valid = (
            parse_fulltrace_v5_terminal_answer(terminal_text) is not None
        )
        agent_data.extra_fields["fulltrace_v5_terminal_content"] = terminal_text
        append_process_step(
            agent_data,
            role="PRIMARY",
            action_kind="terminal",
            runtime_event="terminal" if valid_terminal else "invalid",
            assistant_token_span=payload["assistant_token_span"],
            assistant_text=terminal_text,
            penalty=0.0 if valid_terminal else -0.25,
            schema_ok=valid_terminal,
            format_valid=terminal_format_valid,
            error_code=None if valid_terminal else "terminal_before_navigation",
        )
        finalize_process_trace(
            agent_data.extra_fields,
            "terminal_answer" if valid_terminal else "terminal_before_navigation",
        )
        return state

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        pending = agent_data._wsi_pending_trace_step
        if not isinstance(pending, dict):
            raise RuntimeError("missing pending WSI tool trace step")
        agent_data._wsi_last_tool_metrics = {}
        state = await super()._handle_processing_tools_state(agent_data)
        metrics = agent_data._wsi_last_tool_metrics
        if not isinstance(metrics, dict):
            metrics = {}
        if metrics.get("retryable") is True:
            raise RuntimeError(
                "retryable Stage1 tool infrastructure failure: "
                f"{metrics.get('error_code') or 'unknown'}"
            )
        if state == AgentState.TERMINATED and metrics.get("ok") is True:
            metrics = dict(metrics)
            metrics["termination_penalty"] = -0.25
        self._append_tool_trace(agent_data, pending, metrics)
        agent_data._wsi_pending_trace_step = None
        if metrics.get("ok") is not True:
            return self._terminate(agent_data, "invalid_tool_action")
        return state
