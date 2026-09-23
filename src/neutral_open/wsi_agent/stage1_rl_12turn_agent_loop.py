"""Independent 12-turn Stage1 RL rollout policy.

The historical three-turn :class:`Stage1RLRolloutAgentLoop` remains unchanged.
This variant reuses its strict parser, tool execution and trace contract while
allowing up to ten crop actions before a reserved terminal turn.
"""

from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import (
    AgentData,
    AgentState,
    ToolAgentLoop,
)

from .stage1_rl_agent_loop import (
    _TOOL_MARKERS,
    ParsedToolCall,
    ProtocolError,
    Stage1RLRolloutAgentLoop,
    parse_qwen_xml_tool_call,
    validate_crop_arguments,
)
from .tool_catalog import validate_tool_arguments


class Stage1RL12TurnRolloutAgentLoop(Stage1RLRolloutAgentLoop):
    """Strict ``1 navigate + up to 10 crops + terminal`` rollout loop."""

    def __init__(
        self,
        *args,
        max_crop_calls: int,
        terminal_reserve_tokens: int,
        **kwargs,
    ) -> None:
        # Deliberately bypass Stage1RLRolloutAgentLoop.__init__: the historical
        # class correctly rejects anything other than its exact three turns.
        ToolAgentLoop.__init__(self, *args, **kwargs)
        self._install_fulltrace_runtime_contract()
        if self.max_parallel_calls != 1:
            raise ValueError("12-turn Stage1 RL requires max_parallel_calls=1")
        if self.max_assistant_turns != 12:
            raise ValueError("12-turn Stage1 RL requires max_assistant_turns=12")
        if self.max_user_turns != 12:
            raise ValueError("12-turn Stage1 RL requires max_user_turns=12")
        if isinstance(max_crop_calls, bool) or max_crop_calls != 10:
            raise ValueError("12-turn Stage1 RL requires max_crop_calls=10")
        if (
            isinstance(terminal_reserve_tokens, bool)
            or terminal_reserve_tokens != 4096
        ):
            raise ValueError(
                "12-turn Stage1 RL requires terminal_reserve_tokens=4096"
            )
        limit_images = self.rollout_config.get("limit_images")
        if isinstance(limit_images, bool) or limit_images != 16:
            raise ValueError("12-turn Stage1 RL requires rollout.limit_images=16")
        if self.apply_chat_template_kwargs.get("enable_thinking") is not True:
            raise RuntimeError(
                "12-turn Stage1 RL requires "
                "data.apply_chat_template_kwargs.enable_thinking=true"
            )
        self.max_crop_calls = max_crop_calls
        self.terminal_reserve_tokens = terminal_reserve_tokens
        self.limit_images = limit_images

    async def _handle_pending_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
    ) -> AgentState:
        state = await super()._handle_pending_state(agent_data, sampling_params)
        if len(agent_data._context_image_data) > self.limit_images:
            raise ValueError("initial image count exceeds rollout.limit_images")
        agent_data._stage1_crop_calls = 0
        agent_data._suppress_legacy_crop_force_final = False
        agent_data.extra_fields.update(
            {
                "stage1_rollout_contract": "standalone-fulltrace-v5-12turn-v1",
                "max_crop_calls": self.max_crop_calls,
                "terminal_reserve_tokens": self.terminal_reserve_tokens,
                "force_final_trigger": None,
                "turn_limit_hit": False,
                "token_reserve_termination": False,
                "image_reserve_termination": False,
                "assistant_turn_count": 0,
                "tool_action_count": 0,
                "crop_count": 0,
                "distinct_crop_view_count": 0,
                "duplicate_crop_count": 0,
                "context_image_count": len(agent_data._context_image_data),
                "context_image_max": self.limit_images,
            }
        )
        return state

    def _update_runtime_telemetry(self, agent_data: AgentData) -> None:
        trace = agent_data.extra_fields.get("wsi_process_trace_v1", {})
        steps = trace.get("steps", []) if isinstance(trace, dict) else []
        tool_steps = [
            step
            for step in steps
            if isinstance(step, dict) and step.get("action_kind") == "tool_call"
        ]
        crop_steps = [
            step for step in tool_steps if step.get("tool_name") == "crop_view"
        ]
        crop_view_ids = {
            arguments.get("view_id")
            for step in crop_steps
            if isinstance((arguments := step.get("arguments")), dict)
            and isinstance(arguments.get("view_id"), str)
        }
        context_images = list(getattr(agent_data, "_context_image_data", []) or [])
        agent_data.extra_fields.update(
            {
                "assistant_turn_count": int(
                    getattr(agent_data, "assistant_turns", 0)
                ),
                "tool_action_count": len(tool_steps),
                "crop_count": len(crop_steps),
                "distinct_crop_view_count": len(crop_view_ids),
                "duplicate_crop_count": sum(
                    bool(step.get("duplicate")) for step in crop_steps
                ),
                "context_image_count": len(context_images),
                "context_image_max": self.limit_images,
            }
        )

    def _terminate(self, agent_data: AgentData, reason: str) -> AgentState:
        state = super()._terminate(agent_data, reason)
        self._update_runtime_telemetry(agent_data)
        return state

    def _remaining_response_tokens(self, agent_data: AgentData) -> int:
        return self.response_length - len(agent_data.response_mask)

    def _force_final_reason(self, agent_data: AgentData) -> str | None:
        if agent_data.assistant_turns >= self.max_assistant_turns - 1:
            return "turn_limit"
        if agent_data._stage1_crop_calls >= self.max_crop_calls:
            return "crop_budget"

        # Reserve both the configured terminal budget and the worst-case next
        # tool observation. Otherwise a legal crop could consume the terminal
        # reserve immediately after the model emitted its call.
        projected_terminal_budget = (
            self._remaining_response_tokens(agent_data)
            - self.max_tool_response_length
        )
        if projected_terminal_budget < self.terminal_reserve_tokens:
            return "token_reserve"
        if len(agent_data._context_image_data) + 1 > self.limit_images:
            return "image_reserve"
        return None

    async def _force_final(
        self,
        agent_data: AgentData,
        trigger: str,
    ) -> None:
        if agent_data.extra_fields.get("force_final_injected"):
            return
        agent_data.extra_fields["force_final_trigger"] = trigger
        agent_data.extra_fields["turn_limit_hit"] = trigger == "turn_limit"
        agent_data.extra_fields["token_reserve_termination"] = (
            trigger == "token_reserve"
        )
        agent_data.extra_fields["image_reserve_termination"] = (
            trigger == "image_reserve"
        )
        await super()._inject_force_final(agent_data)

    async def _inject_force_final(self, agent_data: AgentData) -> None:
        # The three-turn parent forces a terminal immediately after every crop.
        # Suppress only that legacy hook; explicit 12-turn force-final calls use
        # ``super()._inject_force_final`` above and are unaffected.
        if getattr(agent_data, "_suppress_legacy_crop_force_final", False):
            return
        await super()._inject_force_final(agent_data)

    async def _generate_once(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
    ):
        params = dict(sampling_params)
        remaining = self._remaining_response_tokens(agent_data)
        tools_active = bool(getattr(agent_data, "_active_tool_schemas", []))
        if tools_active:
            max_tokens = (
                remaining
                - self.terminal_reserve_tokens
                - self.max_tool_response_length
            )
        else:
            max_tokens = remaining
        max_tokens = max(1, max_tokens)
        configured = params.get("max_tokens", params.get("max_new_tokens"))
        if configured is not None:
            max_tokens = min(max_tokens, int(configured))
        params.pop("max_new_tokens", None)
        params["max_tokens"] = max_tokens
        return await super()._generate_once(agent_data, params)

    async def _handle_generating_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
        ignore_termination: bool = False,
    ) -> AgentState:
        if agent_data.assistant_turns == 0:
            # Preserve the exact historical turn-1 mandatory-navigation path.
            return await super()._handle_generating_state(
                agent_data,
                sampling_params,
                ignore_termination=ignore_termination,
            )

        del ignore_termination
        output, normalized, span = await self._generate_once(
            agent_data,
            sampling_params,
        )
        turn = agent_data.assistant_turns
        if (
            output.stop_reason == "length"
            or len(agent_data.response_mask) >= self.response_length
        ):
            return self._invalid_tool_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
                error_code="generation_truncated",
            )

        if agent_data.extra_fields.get("force_final_injected") or turn == 12:
            return self._terminal_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
            )
        if not 2 <= turn <= 11:
            raise RuntimeError(f"12-turn Stage1 RL generated unexpected turn {turn}")
        if not any(marker in normalized for marker in _TOOL_MARKERS):
            return self._terminal_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
            )
        try:
            call = parse_qwen_xml_tool_call(normalized)
        except ProtocolError as exc:
            return self._invalid_tool_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
                error_code=str(exc),
            )
        if call is None:
            return self._invalid_tool_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
                error_code="malformed_tool_xml",
            )
        if call.name == "navigate_with_keep":
            try:
                arguments = validate_tool_arguments(call.name, call.arguments)
                schema_ok = True
            except ValueError:
                arguments, schema_ok = call.arguments, False
            return self._invalid_tool_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
                error_code="duplicate_navigation",
                tool_name=call.name,
                arguments=arguments,
                format_valid=True,
                schema_ok=schema_ok,
            )
        if call.name != "crop_view":
            return self._invalid_tool_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
                error_code="unknown_tool",
                tool_name=call.name,
                arguments=call.arguments,
                format_valid=True,
            )
        try:
            arguments = validate_tool_arguments(call.name, call.arguments)
        except ValueError:
            return self._invalid_tool_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
                error_code="invalid_tool_schema",
                tool_name=call.name,
                arguments=call.arguments,
                format_valid=True,
            )
        try:
            arguments = validate_crop_arguments(
                arguments,
                self._allowed_view_ids(agent_data),
            )
        except ProtocolError as exc:
            return self._invalid_tool_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
                error_code=str(exc),
                tool_name=call.name,
                arguments=arguments,
                format_valid=True,
                schema_ok=True,
            )
        return self._prepare_tool_call(
            agent_data,
            call=ParsedToolCall(call.name, arguments, call.content),
            assistant_text=normalized,
            assistant_span=span,
        )

    async def _handle_processing_tools_state(
        self,
        agent_data: AgentData,
    ) -> AgentState:
        pending = agent_data._stage1_pending_trace
        if not isinstance(pending, dict):
            raise RuntimeError("missing exact 12-turn Stage1 pending tool call")
        tool_name = pending["tool_name"]
        agent_data._suppress_legacy_crop_force_final = True
        try:
            state = await super()._handle_processing_tools_state(agent_data)
        finally:
            agent_data._suppress_legacy_crop_force_final = False
        if state != AgentState.GENERATING:
            return state
        if tool_name == "crop_view":
            agent_data._stage1_crop_calls += 1

        trigger = self._force_final_reason(agent_data)
        if trigger is not None:
            await self._force_final(agent_data, trigger)
        elif tool_name == "crop_view":
            agent_data._generation_prompt_ids = (
                await self._render_generation_context(agent_data)
            )
        agent_data.extra_fields["context_image_count"] = len(
            agent_data._context_image_data
        )
        return AgentState.GENERATING
