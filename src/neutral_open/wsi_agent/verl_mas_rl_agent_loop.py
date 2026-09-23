from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop

from .mas_protocol import EvidenceReport
from .verl_mas_eval_agent_loop import MasSftAlignedEvalToolAgentLoop
from .verl_rl_agent_loop import WsiProcessTraceMixin
from .wsi_process_trace import (
    append_process_step,
    finalize_process_trace,
    initialize_process_trace,
)


class MasTrajectoryRLRlToolAgentLoop(WsiProcessTraceMixin, MasSftAlignedEvalToolAgentLoop):
    """RL-safe PRIMARY/REGION_FORK loop with gated process trace."""

    def __init__(
        self,
        *args,
        fork_max_crop_calls: int = 2,
        fork_max_turns: int = 4,
        **kwargs,
    ):
        ToolAgentLoop.__init__(self, *args, **kwargs)
        if self.max_parallel_calls != 1:
            raise ValueError("MAS TrajectoryRL RL requires max_parallel_calls=1")
        if isinstance(fork_max_crop_calls, bool) or fork_max_crop_calls != 2:
            raise ValueError("MAS TrajectoryRL RL requires exactly two Region Fork crops")
        if isinstance(fork_max_turns, bool) or fork_max_turns < 2:
            raise ValueError("fork_max_turns must be at least 2")
        self.fork_max_crop_calls = fork_max_crop_calls
        self.fork_max_turns = fork_max_turns

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        state = await super()._handle_pending_state(agent_data, sampling_params)
        initialize_process_trace(agent_data.extra_fields, mode="mas")
        agent_data._wsi_process_potential = 0.0
        agent_data._wsi_successful_tool_signatures = set()
        agent_data._wsi_region_crop_successes = 0
        agent_data._wsi_pending_trace_step = None
        agent_data._wsi_recorded_evidence_span = None
        agent_data.extra_fields["mas_protocol"]["fork_min_crop_calls"] = 2
        return state

    def _tool_target_potential(self, agent_data: AgentData, role: str, tool_name: str) -> float:
        current = float(agent_data._wsi_process_potential)
        if tool_name == "navigate_with_keep":
            return max(current, 0.10)
        if role == "PRIMARY":
            return max(current, 0.30)
        agent_data._wsi_region_crop_successes += 1
        target = 0.55 if agent_data._wsi_region_crop_successes == 1 else 0.70
        return max(current, target)

    def _terminate(self, agent_data: AgentData, reason: str) -> AgentState:
        state = super()._terminate(agent_data, reason)
        canonical = self._canonical_termination_reason(reason)
        agent_data.extra_fields["termination_reason"] = canonical
        if "wsi_process_trace_v1" in agent_data.extra_fields:
            finalize_process_trace(agent_data.extra_fields, canonical)
        return state

    @staticmethod
    def _latest_assistant_span(agent_data: AgentData) -> list[int]:
        end = len(agent_data.response_mask)
        start = end
        while start > 0 and int(agent_data.response_mask[start - 1]) == 1:
            start -= 1
        if start == end:
            raise RuntimeError("MAS Evidence Report has no assistant token span")
        return [start, end]

    async def _complete_region_fork(self, agent_data: AgentData, report: EvidenceReport) -> AgentState:
        span = self._latest_assistant_span(agent_data)
        assistant_text = self._assistant_text_from_span(agent_data, span)
        state = await super()._complete_region_fork(agent_data, report)
        completed = bool(agent_data._mas_fork_completed)
        append_process_step(
            agent_data,
            role="REGION_FORK",
            action_kind="evidence_report",
            runtime_event="grounded_evidence_report" if completed else "invalid",
            assistant_token_span=span,
            assistant_text=assistant_text,
            target_potential=0.90 if completed else None,
            penalty=0.0 if completed else -0.25,
            schema_ok=completed,
            format_valid=True,
            error_code=None if completed else "evidence_handoff_failed",
            details={"report": report.model_dump(mode="json")},
        )
        agent_data._wsi_recorded_evidence_span = tuple(span)
        if completed:
            append_process_step(
                agent_data,
                role="REGION_FORK",
                action_kind="handoff",
                runtime_event="handoff",
                assistant_token_span=None,
                assistant_text=None,
                details={"protocol": agent_data.extra_fields["mas_protocol"]},
            )
            append_process_step(
                agent_data,
                role="PRIMARY",
                action_kind="environment",
                runtime_event="environment_auto_merge",
                assistant_token_span=None,
                assistant_text=None,
                image_count=int(agent_data.extra_fields.get("mas_handoff", {}).get("merged_image_count", 0)),
            )
        return state

    async def _handle_generating_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
        ignore_termination: bool = False,
    ) -> AgentState:
        del ignore_termination
        previous_length = len(agent_data.response_mask)
        phase = agent_data._mas_phase
        fork_was_completed = bool(agent_data._mas_fork_completed)
        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination=False)
        payload = self._assistant_payload(agent_data, previous_length)
        if agent_data.tool_calls:
            pending = self._pending_tool_payload(agent_data, payload, role=phase)
            if len(agent_data.tool_calls) != 1 or not pending["format_valid"]:
                append_process_step(
                    agent_data,
                    role=phase,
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
            agent_data._wsi_pending_trace_step = pending
            if state == AgentState.TERMINATED:
                reason = agent_data.extra_fields.get("termination_reason", "max_response_length")
                append_process_step(
                    agent_data,
                    role=phase,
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
            return state

        span = tuple(payload["assistant_token_span"])
        if phase == "REGION_FORK":
            if agent_data._wsi_recorded_evidence_span != span:
                append_process_step(
                    agent_data,
                    role="REGION_FORK",
                    action_kind="evidence_report",
                    runtime_event="invalid",
                    assistant_token_span=payload["assistant_token_span"],
                    assistant_text=payload["assistant_text"],
                    penalty=-0.25,
                    schema_ok=False,
                    format_valid=self._parsed_tool_arguments(payload["assistant_text"])[1],
                    error_code="ungrounded_or_malformed_evidence_report",
                )
            return state

        valid_terminal = fork_was_completed
        append_process_step(
            agent_data,
            role="PRIMARY",
            action_kind="terminal",
            runtime_event="terminal" if valid_terminal else "invalid",
            assistant_token_span=payload["assistant_token_span"],
            assistant_text=payload["assistant_text"],
            target_potential=1.00 if valid_terminal else None,
            penalty=0.0 if valid_terminal else -0.25,
            schema_ok=valid_terminal,
            format_valid=bool(payload["assistant_text"].strip()),
            error_code=None if valid_terminal else "terminal_before_mas_handoff",
        )
        if valid_terminal:
            finalize_process_trace(agent_data.extra_fields, "terminal_answer")
        return state

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        pending = agent_data._wsi_pending_trace_step
        if not isinstance(pending, dict):
            raise RuntimeError("missing pending MAS WSI tool trace step")
        agent_data._wsi_last_tool_metrics = {}
        state = await super()._handle_processing_tools_state(agent_data)
        metrics = agent_data._wsi_last_tool_metrics
        if not isinstance(metrics, dict):
            metrics = {}
        if pending.get("tool_name") == "region_fork":
            control_ok = (
                state == AgentState.GENERATING
                and agent_data._mas_phase == "REGION_FORK"
                and bool(pending.get("schema_ok"))
            )
            metrics = {
                "ok": control_ok,
                "schema_ok": bool(pending.get("schema_ok")),
                "call_id": pending.get("tool_call_id"),
                "image_count": 0,
                "error_code": None if control_ok else "region_fork_control_failed",
            }
        if state == AgentState.TERMINATED and metrics.get("ok") is True:
            metrics = dict(metrics)
            metrics["termination_penalty"] = -0.25
        self._append_tool_trace(agent_data, pending, metrics)
        agent_data._wsi_pending_trace_step = None
        return state
