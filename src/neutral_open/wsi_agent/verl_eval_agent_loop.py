from __future__ import annotations

import asyncio
import json
from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import (
    AgentData,
    AgentState,
    ToolAgentLoop,
)
from verl.utils.profiler import simple_timer
from verl.workers.rollout.replica import TokenOutput

from .verl_compat import build_tool_response_message

FORCE_FINAL_MESSAGE = (
    "Turn limit reached. Your next action must be a normal terminal assistant answer."
)
_WSI_STATE_KEY = "wsi_tool_state_v1"


class SftAlignedEvalToolAgentLoop(ToolAgentLoop):
    """Validation-only loop matching cumulative-image SFT snapshots.

    Tool images stay in chronological context, matching verl's official
    ``ToolAgentLoop`` rollout behavior. Tool loading, BaseTool lifecycle,
    parsing, processing and generation still use verl's official extension
    interfaces.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not bool(self.config.trainer.get("val_only", False)):
            raise RuntimeError(
                "SftAlignedEvalToolAgentLoop is validation-only. For PPO/RL, "
                "use ToolAgentLoop with cumulative-image SFT data."
            )
        if self.max_parallel_calls != 1:
            raise ValueError("SFT-aligned WSI evaluation requires max_parallel_calls=1")

    def _initial_tool_names(self) -> tuple[str, ...]:
        return ("navigate_with_keep", "crop_view")

    def _activate_initial_tools(self, agent_data: AgentData) -> None:
        names = self._initial_tool_names()
        missing = [name for name in names if name not in self.tools]
        if missing:
            raise RuntimeError(
                f"SFT-aligned WSI tool config is missing required tools: {missing}"
            )
        active = {name: self.tools[name] for name in names}
        agent_data._active_tools = active
        agent_data._active_tool_schemas = [
            tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True)
            for tool in active.values()
        ]

    async def _handle_pending_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any]
    ) -> AgentState:
        self._activate_initial_tools(agent_data)
        state = await super()._handle_pending_state(agent_data, sampling_params)
        initial_images = list(agent_data.image_data or [])
        agent_data._initial_image_data = initial_images
        agent_data._context_image_data = list(initial_images)
        agent_data._all_image_data = list(initial_images)
        agent_data._generation_prompt_ids = list(agent_data.prompt_ids)
        agent_data._force_final_injected = False
        agent_data._pending_tool_call_ids = []
        agent_data.extra_fields["context_contract"] = "cumulative-tool-images-v1"
        return state

    def _navigation_complete(self, agent_data: AgentData) -> bool:
        state = agent_data.extra_fields.get(_WSI_STATE_KEY, {})
        return isinstance(state, dict) and bool(state.get("navigation_complete"))

    async def _render_generation_context(self, agent_data: AgentData) -> list[int]:
        schemas = getattr(agent_data, "_active_tool_schemas", self.tool_schemas)
        return await self.apply_chat_template(
            agent_data.messages,
            tools=schemas,
            images=agent_data._context_image_data or None,
            videos=agent_data.video_data,
            audios=agent_data.audio_data,
            mm_processor_kwargs=agent_data.mm_processor_kwargs,
        )

    async def _append_force_final_if_needed(self, agent_data: AgentData) -> None:
        if agent_data._force_final_injected or not self.max_assistant_turns:
            return
        if agent_data.assistant_turns != self.max_assistant_turns - 1:
            return
        if not self._navigation_complete(agent_data):
            return
        message = {"role": "user", "content": FORCE_FINAL_MESSAGE}
        agent_data.messages.append(message)
        response_ids = await self.apply_chat_template(
            [message], remove_system_prompt=True
        )
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data._generation_prompt_ids = await self._render_generation_context(
            agent_data
        )
        agent_data._force_final_injected = True
        agent_data.extra_fields["force_final_injected"] = True

    def _assistant_message(self, content: str, agent_data: AgentData) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": content.strip()}
        call_ids: list[str] = []
        if agent_data.tool_calls:
            calls = []
            for index, call in enumerate(agent_data.tool_calls):
                call_id = f"verl_{agent_data.request_id}_{agent_data.assistant_turns:02d}_{index:02d}"
                call_ids.append(call_id)
                try:
                    arguments: Any = json.loads(call.arguments)
                except (json.JSONDecodeError, TypeError):
                    arguments = call.arguments
                calls.append(
                    {
                        "type": "function",
                        "id": call_id,
                        "function": {"name": call.name, "arguments": arguments},
                    }
                )
            message["tool_calls"] = calls
        agent_data._pending_tool_call_ids = call_ids
        return message

    def _terminate(self, agent_data: AgentData, reason: str) -> AgentState:
        all_images = list(agent_data._all_image_data)
        agent_data.image_data = all_images or None
        agent_data.extra_fields["termination_reason"] = reason
        closed: set[tuple[int, str]] = set()
        runtime_binding = agent_data.extra_fields.get("wsi_runtime_binding_v1", {})
        runtime_session_id = runtime_binding.get("runtime_session_id")
        active_tools = getattr(agent_data, "_active_tools", self.tools)
        for tool in active_tools.values():
            server = getattr(tool, "_server", None)
            close_rollout = getattr(tool, "close_rollout", None)
            key = (id(server), str(runtime_session_id))
            if server is None or not callable(close_rollout) or key in closed:
                continue
            close_rollout(agent_data)
            closed.add(key)
        return AgentState.TERMINATED

    async def _handle_generating_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
        ignore_termination: bool = False,
    ) -> AgentState:
        await self._append_force_final_if_needed(agent_data)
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
        active_tools = getattr(agent_data, "_active_tools", self.tools)
        tools = [tool.tool_schema for tool in active_tools.values()]
        content, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(
            output.token_ids, tools
        )
        agent_data.messages.append(self._assistant_message(content, agent_data))
        if (
            not ignore_termination
            and len(agent_data.response_mask) >= self.response_length
        ):
            reason = (
                "tool_call_at_response_length"
                if agent_data.tool_calls
                else "response_length"
            )
            return self._terminate(agent_data, reason)
        if agent_data.tool_calls:
            return AgentState.PROCESSING_TOOLS
        return self._terminate(agent_data, "final_answer")

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        tasks = []
        for tool_call in agent_data.tool_calls[: self.max_parallel_calls]:
            tasks.append(
                self._call_tool(tool_call, agent_data.tools_kwargs, agent_data)
            )
        with simple_timer("tool_calls", agent_data.metrics):
            responses = await asyncio.gather(*tasks)

        add_messages: list[dict[str, Any]] = []
        new_images: list[Any] = []
        for index, (tool_response, tool_reward, _) in enumerate(responses):
            message, response_images = build_tool_response_message(tool_response)
            if isinstance(message.get("content"), list):
                text_blocks = [
                    block for block in message["content"] if block.get("type") == "text"
                ]
                other_blocks = [
                    block for block in message["content"] if block.get("type") != "text"
                ]
                message["content"] = text_blocks + other_blocks
            if index < len(agent_data._pending_tool_call_ids):
                message["tool_call_id"] = agent_data._pending_tool_call_ids[index]
            if response_images and not getattr(self.processor, "image_processor", None):
                raise ValueError("A VLM processor is required for image tool responses")
            if tool_response.video:
                raise NotImplementedError(
                    "SFT-aligned WSI evaluation supports images only"
                )
            add_messages.append(message)
            new_images.extend(response_images)
            if tool_reward is not None:
                agent_data.tool_rewards.append(tool_reward)

        if new_images:
            agent_data._context_image_data.extend(new_images)
            agent_data._all_image_data.extend(new_images)
        agent_data.messages.extend(add_messages)

        response_ids = await self.apply_chat_template(
            add_messages,
            images=new_images or None,
            videos=None,
            remove_system_prompt=True,
        )
        if len(agent_data.response_mask) + len(response_ids) >= self.response_length:
            return self._terminate(
                agent_data, "response_length_before_tool_observation"
            )
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data.user_turns += 1

        if (
            self.max_assistant_turns
            and agent_data.assistant_turns >= self.max_assistant_turns
        ):
            return self._terminate(agent_data, "tool_call_on_last_turn")
        agent_data._generation_prompt_ids = await self._render_generation_context(
            agent_data
        )
        agent_data.image_data = list(agent_data._context_image_data)
        return AgentState.GENERATING
