"""Stage1 RL rollout with the standalone evaluator's exact three-turn contract."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import (
    AgentData,
    AgentState,
    ToolAgentLoop,
)
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.dataset.wsi_fulltrace_contract import (
    CHOICE_TERMINAL_INSTRUCTION,
    FORCE_FINAL_MESSAGE as SHARED_FORCE_FINAL_MESSAGE,
    FREE_TEXT_TERMINAL_INSTRUCTION,
    FullTraceContractError,
    fulltrace_chat_template,
    structured_terminal_assistant,
    structured_tool_assistant,
    validate_fulltrace_messages,
    validate_tools as validate_fulltrace_tools,
)
from verl.utils.profiler import simple_timer
from verl.workers.rollout.replica import TokenOutput

from .native_prompt import (
    FULLTRACE_V5_FORCE_FINAL_MESSAGE,
    FULLTRACE_V5_TERMINAL_CONTRACT,
    render_native_system_prompt,
)
from .tool_catalog import model_tool_schemas, validate_tool_arguments
from .verl_compat import build_tool_response_message
from .verl_rl_agent_loop import WsiProcessTraceMixin
from .verl_val_reward import parse_fulltrace_v5_terminal_answer
from .wsi_process_trace import (
    append_process_step,
    assistant_span_after,
    finalize_process_trace,
    initialize_process_trace,
)

_TOOL_MARKERS = ("<tool_call>", "<function=")
_TOOL_CALL_RE = re.compile(
    r"\A(?P<content>.*?)<tool_call>\s*<function=(?P<name>[^<>\s]+)>"
    r"(?P<parameters>.*?)</function>\s*</tool_call>\s*\Z",
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r"<parameter=(?P<name>[^<>\s]+)>\s*\n?(?P<value>.*?)"
    r"\n?\s*</parameter>",
    re.DOTALL,
)
_WSI_STATE_KEY = "wsi_tool_state_v1"
_STAGE1_TOOL_NAMES = ("navigate_with_keep", "crop_view")
_INVALID_ACTION_PENALTIES = {
    "generation_truncated": -0.50,
    "malformed_tool_xml": -0.50,
    "invalid_parameter_json": -0.50,
    "duplicate_parameter": -0.50,
    "unexpected_parameter_text": -0.50,
    "empty_tool_arguments": -0.50,
    "first_action_not_tool_call": -0.50,
    "first_tool_not_navigation": -0.50,
    "duplicate_navigation": -0.25,  # Standard failed-tool penalty.
    "unknown_tool": -0.50,
    "invalid_tool_schema": -0.35,
    "invalid_view_id": -0.35,
    "invalid_bbox": -0.35,
}


class ProtocolError(ValueError):
    """The generated continuation violates the standalone Stage1 protocol."""


@dataclass(frozen=True)
class ParsedToolCall:
    name: str
    arguments: dict[str, Any]
    content: str


def normalize_thinking_continuation(content: str) -> str:
    """Restore Qwen's chat-template-prefilled opening think tag exactly once."""

    stripped = content.strip()
    if stripped.count("<think>") == 0 and stripped.count("</think>") == 1:
        return "<think>\n" + stripped
    return stripped


def _decode_parameter(name: str, value: str) -> Any:
    stripped = value.strip()
    if name in {"keywords", "bbox_2d", "max_views"}:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ProtocolError("invalid_parameter_json") from exc
    return stripped


def parse_qwen_xml_tool_call(content: str) -> ParsedToolCall | None:
    """Parse exactly one complete Qwen XML function call."""

    if not any(marker in content for marker in _TOOL_MARKERS):
        return None
    match = _TOOL_CALL_RE.fullmatch(content)
    if match is None:
        raise ProtocolError("malformed_tool_xml")
    raw_parameters = match.group("parameters")
    arguments: dict[str, Any] = {}
    cursor = 0
    for parameter in _PARAMETER_RE.finditer(raw_parameters):
        if raw_parameters[cursor : parameter.start()].strip():
            raise ProtocolError("unexpected_parameter_text")
        parameter_name = parameter.group("name")
        if parameter_name in arguments:
            raise ProtocolError("duplicate_parameter")
        arguments[parameter_name] = _decode_parameter(
            parameter_name, parameter.group("value")
        )
        cursor = parameter.end()
    if raw_parameters[cursor:].strip():
        raise ProtocolError("unexpected_parameter_text")
    if not arguments:
        raise ProtocolError("empty_tool_arguments")
    return ParsedToolCall(
        name=match.group("name"),
        arguments=arguments,
        content=match.group("content").strip(),
    )


def validate_crop_arguments(
    arguments: dict[str, Any], allowed_view_ids: set[str]
) -> dict[str, Any]:
    """Apply the standalone evaluator's view registry and 1024px bounds checks."""

    view_id = arguments.get("view_id")
    if not isinstance(view_id, str) or view_id not in allowed_view_ids:
        raise ProtocolError("invalid_view_id")
    bbox = arguments.get("bbox_2d")
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in bbox
        )
        or any(not math.isfinite(float(value)) for value in bbox)
    ):
        raise ProtocolError("invalid_bbox")
    x0, y0, x1, y1 = (float(value) for value in bbox)
    if not (0 <= x0 < x1 <= 1024 and 0 <= y0 < y1 <= 1024):
        raise ProtocolError("invalid_bbox")
    try:
        return validate_tool_arguments("crop_view", arguments)
    except ValueError as exc:
        raise ProtocolError("invalid_bbox") from exc


class Stage1RLRolloutAgentLoop(WsiProcessTraceMixin, ToolAgentLoop):
    """VERL-native generation with the standalone Stage1 evaluator state machine.

    The class deliberately does not inherit the validation-only
    SftAlignedEvalToolAgentLoop and never calls VERL's generic tool parser.
    Generation, response masks and rollout log-prob collection remain native to
    VERL; only protocol parsing and state transitions are specialized.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._install_fulltrace_runtime_contract()
        if self.max_parallel_calls != 1:
            raise ValueError("Stage1 RL requires max_parallel_calls=1")
        if self.max_assistant_turns != 3:
            raise ValueError("Stage1 RL requires max_assistant_turns=3")
        if self.max_user_turns != 3:
            raise ValueError("Stage1 RL requires max_user_turns=3")

    def _install_fulltrace_runtime_contract(self) -> None:
        """Install the same reasoning-preserving Qwen template used by SFT."""

        if FULLTRACE_V5_FORCE_FINAL_MESSAGE != SHARED_FORCE_FINAL_MESSAGE:
            raise RuntimeError("Stage1 RL force-final prompt differs from shared contract")
        template_owner = self.processor if self.processor is not None else self.tokenizer
        source_template = getattr(template_owner, "chat_template", None)
        if not source_template and self.processor is not None:
            source_template = getattr(getattr(self.processor, "tokenizer", None), "chat_template", None)
        self.apply_chat_template_kwargs = dict(self.apply_chat_template_kwargs)
        self.apply_chat_template_kwargs["chat_template"] = fulltrace_chat_template(source_template)
        if self.apply_chat_template_kwargs.get("enable_thinking") is not True:
            raise RuntimeError(
                "Stage1 RL requires "
                "data.apply_chat_template_kwargs.enable_thinking=true"
            )

    def _activate_stage1_tools(self, agent_data: AgentData) -> None:
        missing = [name for name in _STAGE1_TOOL_NAMES if name not in self.tools]
        if missing:
            raise RuntimeError(f"Stage1 RL tool config is missing: {missing}")
        active = {name: self.tools[name] for name in _STAGE1_TOOL_NAMES}
        schemas = [
            active[name].tool_schema.model_dump(
                exclude_unset=True,
                exclude_none=True,
            )
            for name in _STAGE1_TOOL_NAMES
        ]
        expected = [
            OpenAIFunctionToolSchema.model_validate(schema).model_dump(
                exclude_unset=True,
                exclude_none=True,
            )
            for schema in model_tool_schemas()
        ]
        if schemas != expected:
            raise RuntimeError("Stage1 RL tool schemas differ from tool_catalog.py")
        validate_fulltrace_tools(schemas)
        agent_data._active_tools = active
        agent_data._active_tool_schemas = schemas

    @staticmethod
    def _validate_tool_bindings(agent_data: AgentData) -> None:
        bindings = []
        required = {"session_id", "slide_id", "slide_path", "feature_path", "artifacts_path"}
        for tool_name in _STAGE1_TOOL_NAMES:
            tool_kwargs = agent_data.tools_kwargs.get(tool_name)
            binding = (
                tool_kwargs.get("create_kwargs")
                if isinstance(tool_kwargs, dict)
                else None
            )
            if (
                not isinstance(binding, dict)
                or not required.issubset(binding)
                or any(
                    not isinstance(binding[key], str) or not binding[key]
                    for key in required
                )
            ):
                raise ValueError(
                    f"Stage1 RL sample has invalid {tool_name} create_kwargs"
                )
            bindings.append(binding)
        if bindings[0] != bindings[1]:
            raise ValueError("Stage1 RL navigate/crop bindings differ")

    @staticmethod
    def _validate_authoritative_prompt(agent_data: AgentData) -> None:
        messages = agent_data.messages
        if len(messages) != 2:
            raise ValueError(
                "Stage1 RL requires the authoritative system+user Parquet prompt"
            )
        expected_system = render_native_system_prompt(
            terminal_contract=FULLTRACE_V5_TERMINAL_CONTRACT
        )
        if messages[0]["content"] != expected_system:
            raise ValueError("Stage1 RL system prompt drift")
        validate_fulltrace_messages(messages, complete=False)
        user_text = messages[1]["content"]
        if (
            CHOICE_TERMINAL_INSTRUCTION not in user_text
            and FREE_TEXT_TERMINAL_INSTRUCTION not in user_text
        ):
            raise ValueError("Stage1 RL user prompt terminal contract drift")
        prompt_payload = json.dumps(
            messages,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        agent_data.extra_fields["stage1_prompt_sha256"] = hashlib.sha256(
            prompt_payload
        ).hexdigest()

    async def _handle_pending_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
    ) -> AgentState:
        self._activate_stage1_tools(agent_data)
        self._validate_tool_bindings(agent_data)
        self._validate_authoritative_prompt(agent_data)
        state = await ToolAgentLoop._handle_pending_state(
            self,
            agent_data,
            sampling_params,
        )
        initial_images = list(agent_data.image_data or [])
        agent_data._context_image_data = list(initial_images)
        agent_data._all_image_data = list(initial_images)
        agent_data._generation_prompt_ids = list(agent_data.prompt_ids)
        agent_data._pending_tool_call_ids = []
        agent_data._stage1_pending_trace = None
        agent_data._wsi_process_potential = 0.0
        agent_data._wsi_successful_tool_signatures = set()
        agent_data._wsi_single_crop_successes = 0
        initialize_process_trace(agent_data.extra_fields, mode="single")
        agent_data.extra_fields.update(
            {
                "terminal_contract": FULLTRACE_V5_TERMINAL_CONTRACT,
                "context_contract": "cumulative-tool-images-v1",
                "stage1_rollout_contract": "standalone-fulltrace-v5-exact-v1",
                "stage1_rollout_events": [],
                "force_final_injected": False,
                "tools_disabled_after_budget": False,
            }
        )
        return state

    async def _render_generation_context(
        self,
        agent_data: AgentData,
    ) -> list[int]:
        schemas = getattr(agent_data, "_active_tool_schemas", self.tool_schemas)
        return await self.apply_chat_template(
            agent_data.messages,
            tools=schemas,
            images=agent_data._context_image_data or None,
            videos=agent_data.video_data,
            audios=agent_data.audio_data,
            mm_processor_kwargs=agent_data.mm_processor_kwargs,
        )

    async def _generate_once(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
    ) -> tuple[TokenOutput, str, list[int]]:
        previous_length = len(agent_data.response_mask)
        with simple_timer("generate_sequences", agent_data.metrics):
            output: TokenOutput = await self.server_manager.generate(
                request_id=agent_data.request_id,
                prompt_ids=agent_data._generation_prompt_ids,
                sampling_params=sampling_params,
                image_data=agent_data._context_image_data or None,
                video_data=agent_data.video_data,
                audio_data=agent_data.audio_data,
                mm_processor_kwargs=agent_data.mm_processor_kwargs,
            )
        preempted = output.num_preempted if output.num_preempted is not None else 0
        if agent_data.metrics.get("num_preempted") is None:
            agent_data.metrics["num_preempted"] = (
                preempted if output.num_preempted is not None else -1
            )
        else:
            agent_data.metrics["num_preempted"] += preempted
        for key, value in output.extra_fields.items():
            if key == "max_global_steps" and value:
                previous = agent_data.extra_fields.get(key)
                agent_data.extra_fields[key] = (
                    max(previous, value) if previous is not None else value
                )
            else:
                agent_data.extra_fields.setdefault(key, value)

        agent_data.assistant_turns += 1
        agent_data.response_ids = output.token_ids
        agent_data.prompt_ids += output.token_ids
        agent_data.response_mask += [1] * len(output.token_ids)
        if output.log_probs:
            agent_data.response_logprobs += output.log_probs
        if output.routed_experts is not None:
            agent_data.routed_experts = output.routed_experts

        raw = self.tokenizer.decode(
            output.token_ids,
            skip_special_tokens=True,
        )
        normalized = normalize_thinking_continuation(raw)
        span = assistant_span_after(agent_data.response_mask, previous_length)
        agent_data.extra_fields["stage1_rollout_events"].append(
            {
                "type": "generation",
                "turn": agent_data.assistant_turns,
                "raw_continuation": raw,
                "normalized_continuation": normalized,
                "stop_reason": output.stop_reason,
            }
        )
        return output, normalized, span

    @staticmethod
    def _call_id(agent_data: AgentData, turn: int, tool_name: str) -> str:
        return f"verl_{agent_data.request_id}_{turn:02d}_00_{tool_name}"

    def _append_assistant_call(
        self,
        agent_data: AgentData,
        call: ParsedToolCall,
        call_id: str,
    ) -> None:
        tool_calls = [
            {
                "type": "function",
                "id": call_id,
                "function": {
                    "name": call.name,
                    "arguments": call.arguments,
                },
            }
        ]
        agent_data.messages.append(structured_tool_assistant(call.content, tool_calls))
        validate_fulltrace_messages(agent_data.messages, complete=False)
        agent_data._pending_tool_call_ids = [call_id]

    def _terminate(self, agent_data: AgentData, reason: str) -> AgentState:
        agent_data.image_data = list(agent_data._all_image_data) or None
        agent_data.extra_fields["termination_reason"] = reason
        # Fully async batching concatenates ``extra_fields`` as a strict
        # non-tensor schema. Tool failures and terminal answers must therefore
        # expose the same top-level keys even when no tool or terminal ran.
        for key, default in (
            ("fulltrace_v5_terminal_content", None),
            ("stage1_terminal_turn", None),
            (_WSI_STATE_KEY, {}),
            ("wsi_runtime_binding_v1", {}),
        ):
            agent_data.extra_fields.setdefault(key, default)
        if "wsi_process_trace_v1" in agent_data.extra_fields:
            finalize_process_trace(agent_data.extra_fields, reason)
        closed: set[tuple[int, str]] = set()
        runtime_binding = agent_data.extra_fields.get("wsi_runtime_binding_v1", {})
        runtime_session_id = runtime_binding.get("runtime_session_id")
        for name in _STAGE1_TOOL_NAMES:
            tool = self.tools.get(name)
            server = getattr(tool, "_server", None)
            close_rollout = getattr(tool, "close_rollout", None)
            key = (id(server), str(runtime_session_id))
            if (
                server is None
                or not callable(close_rollout)
                or key in closed
            ):
                continue
            close_rollout(agent_data)
            closed.add(key)
        return AgentState.TERMINATED

    def _invalid_tool_action(
        self,
        agent_data: AgentData,
        *,
        assistant_text: str,
        assistant_span: list[int],
        error_code: str,
        tool_name: str | None = None,
        arguments: dict[str, Any] | None = None,
        format_valid: bool = False,
        schema_ok: bool = False,
    ) -> AgentState:
        if error_code not in _INVALID_ACTION_PENALTIES:
            raise RuntimeError(f"unclassified Stage1 protocol error: {error_code}")
        call_id = self._call_id(
            agent_data,
            agent_data.assistant_turns,
            tool_name or "invalid",
        )
        append_process_step(
            agent_data,
            role="PRIMARY",
            action_kind="tool_call",
            runtime_event="invalid",
            assistant_token_span=assistant_span,
            assistant_text=assistant_text,
            penalty=_INVALID_ACTION_PENALTIES[error_code],
            tool_name=tool_name,
            tool_call_id=call_id,
            observation_call_id=call_id,
            arguments=arguments,
            schema_ok=schema_ok,
            format_valid=format_valid,
            tool_ok=False,
            error_code=error_code,
            details={
                "synthetic_trace_call_id": True,
                "tool_call_count": 1,
                "tool_xml_parsed": format_valid,
                "tool_schema_valid": schema_ok,
                "tool_state_valid": False,
            },
        )
        return self._terminate(agent_data, "invalid_tool_action")

    def _terminal_action(
        self,
        agent_data: AgentData,
        *,
        assistant_text: str,
        assistant_span: list[int],
    ) -> AgentState:
        navigation_complete = self._navigation_complete(agent_data)
        has_tool_marker = any(
            marker in assistant_text for marker in _TOOL_MARKERS
        )
        answer = (
            None
            if has_tool_marker
            else parse_fulltrace_v5_terminal_answer(assistant_text)
        )
        format_valid = answer is not None
        valid = navigation_complete and format_valid
        reason = (
            "terminal_answer"
            if valid
            else (
                "terminal_before_navigation"
                if not navigation_complete
                else "invalid"
            )
        )
        if format_valid:
            agent_data.messages.append(structured_terminal_assistant(assistant_text))
            validate_fulltrace_messages(agent_data.messages, complete=True)
        else:
            agent_data.messages.append({"role": "assistant", "content": assistant_text})
        agent_data.extra_fields["fulltrace_v5_terminal_content"] = assistant_text
        agent_data.extra_fields["stage1_terminal_turn"] = (
            agent_data.assistant_turns
        )
        append_process_step(
            agent_data,
            role="PRIMARY",
            action_kind="terminal",
            runtime_event="terminal" if navigation_complete else "invalid",
            assistant_token_span=assistant_span,
            assistant_text=assistant_text,
            penalty=0.0 if valid else -0.25,
            schema_ok=navigation_complete,
            format_valid=format_valid,
            error_code=None if navigation_complete else reason,
        )
        return self._terminate(agent_data, reason)

    def _tool_target_potential(
        self, agent_data: AgentData, role: str, tool_name: str
    ) -> float:
        del role
        if tool_name == "navigate_with_keep":
            return max(float(agent_data._wsi_process_potential), 0.20)
        agent_data._wsi_single_crop_successes += 1
        return 0.80 if agent_data._wsi_single_crop_successes == 1 else 1.00

    def _navigation_complete(self, agent_data: AgentData) -> bool:
        state = agent_data.extra_fields.get(_WSI_STATE_KEY, {})
        return isinstance(state, dict) and bool(state.get("navigation_complete"))

    def _allowed_view_ids(self, agent_data: AgentData) -> set[str]:
        state = agent_data.extra_fields.get(_WSI_STATE_KEY, {})
        if not isinstance(state, dict):
            return set()
        return {
            value
            for value in state.get("view_ids", [])
            if isinstance(value, str) and value
        }

    def _prepare_tool_call(
        self,
        agent_data: AgentData,
        *,
        call: ParsedToolCall,
        assistant_text: str,
        assistant_span: list[int],
    ) -> AgentState:
        call_id = self._call_id(
            agent_data,
            agent_data.assistant_turns,
            call.name,
        )
        try:
            self._append_assistant_call(agent_data, call, call_id)
        except FullTraceContractError:
            # A parsed function call can still have an invalid/incomplete
            # thinking envelope. Do not coerce it into history: score this
            # rollout as malformed and allow the rest of the PPO batch to run.
            return self._invalid_tool_action(
                agent_data,
                assistant_text=assistant_text,
                assistant_span=assistant_span,
                error_code="malformed_tool_xml",
                tool_name=call.name,
                arguments=call.arguments,
                # format_valid is the parsed tool-argument JSON contract used
                # by the reward manager; the thinking envelope failure is
                # represented by event=invalid + error_code and penalty.
                format_valid=True,
                schema_ok=True,
            )
        agent_data.tool_calls = [
            FunctionCall(
                name=call.name,
                arguments=json.dumps(
                    call.arguments,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            )
        ]
        agent_data._stage1_pending_trace = {
            "role": "PRIMARY",
            "assistant_token_span": assistant_span,
            "assistant_text": assistant_text,
            "tool_call_id": call_id,
            "tool_call_count": 1,
            "format_valid": True,
            "schema_ok": True,
            "tool_name": call.name,
            "arguments": call.arguments,
        }
        return AgentState.PROCESSING_TOOLS

    async def _handle_generating_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
        ignore_termination: bool = False,
    ) -> AgentState:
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

        if turn == 1:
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
                    error_code="first_action_not_tool_call",
                )
            if call.name != "navigate_with_keep":
                schema_ok = False
                try:
                    validate_tool_arguments(call.name, call.arguments)
                    schema_ok = call.name in _STAGE1_TOOL_NAMES
                except ValueError:
                    pass
                return self._invalid_tool_action(
                    agent_data,
                    assistant_text=normalized,
                    assistant_span=span,
                    error_code="first_tool_not_navigation",
                    tool_name=call.name,
                    arguments=call.arguments,
                    format_valid=True,
                    schema_ok=schema_ok,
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
            return self._prepare_tool_call(
                agent_data,
                call=ParsedToolCall(call.name, arguments, call.content),
                assistant_text=normalized,
                assistant_span=span,
            )

        if turn == 2:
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

        if turn == 3:
            return self._terminal_action(
                agent_data,
                assistant_text=normalized,
                assistant_span=span,
            )
        raise RuntimeError(f"Stage1 RL generated unexpected turn {turn}")

    async def _inject_force_final(self, agent_data: AgentData) -> None:
        message = {"role": "user", "content": FULLTRACE_V5_FORCE_FINAL_MESSAGE}
        agent_data.messages.append(message)
        validate_fulltrace_messages(agent_data.messages, complete=False)
        response_ids = await self.apply_chat_template(
            [message],
            remove_system_prompt=True,
        )
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data.user_turns += 1
        agent_data._active_tools = {}
        agent_data._active_tool_schemas = []
        agent_data._generation_prompt_ids = await self._render_generation_context(
            agent_data
        )
        agent_data.extra_fields["force_final_injected"] = True
        agent_data.extra_fields["tools_disabled_after_budget"] = True

    async def _handle_processing_tools_state(
        self,
        agent_data: AgentData,
    ) -> AgentState:
        pending = agent_data._stage1_pending_trace
        if not isinstance(pending, dict) or len(agent_data.tool_calls) != 1:
            raise RuntimeError("missing exact Stage1 pending tool call")
        agent_data._wsi_last_tool_metrics = {}
        with simple_timer("tool_calls", agent_data.metrics):
            responses = await asyncio.gather(
                self._call_tool(
                    agent_data.tool_calls[0],
                    agent_data.tools_kwargs,
                    agent_data,
                )
            )
        tool_response, tool_reward, raw_metrics = responses[0]
        metrics = dict(raw_metrics) if isinstance(raw_metrics, dict) else {}
        if metrics.get("retryable") is True:
            raise RuntimeError(
                "retryable Stage1 tool infrastructure failure: "
                f"{metrics.get('error_code') or 'unknown'}"
            )

        message, new_images = build_tool_response_message(tool_response)
        if isinstance(message.get("content"), list):
            text_blocks = [
                block
                for block in message["content"]
                if block.get("type") == "text"
            ]
            other_blocks = [
                block
                for block in message["content"]
                if block.get("type") != "text"
            ]
            message["content"] = text_blocks + other_blocks
        message["tool_call_id"] = pending["tool_call_id"]
        if new_images and not getattr(self.processor, "image_processor", None):
            raise ValueError("A VLM processor is required for Stage1 tool images")
        if tool_response.video:
            raise NotImplementedError("Stage1 RL supports tool images only")
        if tool_reward is not None:
            agent_data.tool_rewards.append(tool_reward)

        if new_images:
            agent_data._context_image_data.extend(new_images)
            agent_data._all_image_data.extend(new_images)
        agent_data.messages.append(message)
        validate_fulltrace_messages(agent_data.messages, complete=False)
        response_ids = await self.apply_chat_template(
            [message],
            images=new_images or None,
            videos=None,
            remove_system_prompt=True,
        )
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data.user_turns += 1

        self._append_tool_trace(agent_data, pending, metrics)
        agent_data._stage1_pending_trace = None
        if metrics.get("ok") is not True:
            return self._terminate(agent_data, "invalid_tool_action")
        if len(agent_data.response_mask) >= self.response_length:
            return self._terminate(agent_data, "max_response_length")

        if pending["tool_name"] == "navigate_with_keep":
            if not self._allowed_view_ids(agent_data) or not new_images:
                return self._terminate(agent_data, "invalid_tool_action")
            agent_data._generation_prompt_ids = (
                await self._render_generation_context(agent_data)
            )
        elif pending["tool_name"] == "crop_view":
            if len(new_images) != 1:
                return self._terminate(agent_data, "invalid_tool_action")
            await self._inject_force_final(agent_data)
        else:
            raise RuntimeError(
                f"unexpected Stage1 tool: {pending['tool_name']}"
            )
        agent_data.image_data = list(agent_data._context_image_data)
        return AgentState.GENERATING
