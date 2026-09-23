from __future__ import annotations

import copy
import json
from typing import Any

from verl.experimental.agent_loop.tool_agent_loop import (
    AgentData,
    AgentState,
)
from verl.utils.profiler import simple_timer

from .mas_protocol import (
    MAS_PROTOCOL_VERSION,
    NATIVE_REGION_FORK_SYSTEM_PROMPT,
    REGION_FORK_CROP_OUTPUT_SENTINEL,
    REGION_FORK_REPORT_OUTPUT_SENTINEL,
    EvidenceReport,
    RegionForkInput,
    bbox_within,
    parse_region_fork_response,
    same_bbox,
)
from .verl_compat import build_tool_response_message
from .verl_eval_agent_loop import FORCE_FINAL_MESSAGE, SftAlignedEvalToolAgentLoop


class MasSftAlignedEvalToolAgentLoop(SftAlignedEvalToolAgentLoop):
    """Validation-only PRIMARY/REGION_FORK loop matching MAS SFT."""

    def __init__(
        self,
        *args,
        fork_max_crop_calls: int = 2,
        fork_max_turns: int = 4,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if isinstance(fork_max_crop_calls, bool) or not 1 <= fork_max_crop_calls <= 2:
            raise ValueError("fork_max_crop_calls must be 1 or 2")
        if isinstance(fork_max_turns, bool) or fork_max_turns < 2:
            raise ValueError("fork_max_turns must be at least 2")
        self.fork_max_crop_calls = fork_max_crop_calls
        self.fork_max_turns = fork_max_turns

    def _initial_tool_names(self) -> tuple[str, ...]:
        return ("navigate_with_keep", "crop_view", "region_fork")

    async def _handle_pending_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any]
    ) -> AgentState:
        state = await super()._handle_pending_state(agent_data, sampling_params)
        agent_data._mas_phase = "PRIMARY"
        agent_data._mas_primary_messages = agent_data.messages
        agent_data._mas_primary_images = agent_data._context_image_data
        agent_data._mas_primary_assistant_turns = 0
        agent_data._mas_fork_turns = 0
        agent_data._mas_fork_crop_calls = 0
        agent_data._mas_fork_crops = []
        agent_data._mas_fork_crop_signatures = set()
        agent_data._mas_fork_completed = False
        agent_data._mas_parent = None
        agent_data._mas_parent_candidates = []
        agent_data._mas_region_fork_call_id = None
        agent_data._mas_all_tools = getattr(agent_data, "_active_tools", self.tools)
        agent_data._mas_all_tool_schemas = getattr(
            agent_data, "_active_tool_schemas", self.tool_schemas
        )
        agent_data.extra_fields.update(
            {
                "context_contract": "cumulative-tool-images-v1",
                "mas_protocol": {
                    "protocol_version": MAS_PROTOCOL_VERSION,
                    "roles": ["PRIMARY", "REGION_FORK"],
                    "fork_count": 1,
                    "fork_min_crop_calls": 1,
                    "fork_max_crop_calls": self.fork_max_crop_calls,
                    "fork_max_turns": self.fork_max_turns,
                },
                "mas_generation_trace": [],
            }
        )
        return state

    async def _append_force_final_if_needed(self, agent_data: AgentData) -> None:
        if agent_data._mas_phase != "PRIMARY" or not agent_data._mas_fork_completed:
            return
        if agent_data._force_final_injected or not self.max_assistant_turns:
            return
        if agent_data._mas_primary_assistant_turns != self.max_assistant_turns - 1:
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

    async def _append_runtime_instruction(
        self, agent_data: AgentData, content: str
    ) -> None:
        agent_data.messages.append({"role": "user", "content": content})
        agent_data._generation_prompt_ids = await self._render_generation_context(
            agent_data
        )

    @staticmethod
    def _tool_arguments(agent_data: AgentData) -> dict[str, Any]:
        if not agent_data.tool_calls:
            return {}
        try:
            payload = json.loads(agent_data.tool_calls[0].arguments)
        except (json.JSONDecodeError, TypeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _observation_payload(text: str | None) -> dict[str, Any] | None:
        prefix = "Tool observation: "
        if not isinstance(text, str) or not text.startswith(prefix):
            return None
        try:
            payload = json.loads(text.removeprefix(prefix))
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def _set_fork_tools(self, agent_data: AgentData) -> None:
        crop = {
            name: tool
            for name, tool in agent_data._mas_all_tools.items()
            if name == "crop_view"
        }
        agent_data._active_tools = crop
        agent_data._active_tool_schemas = [
            tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True)
            for tool in crop.values()
        ]

    def _restore_primary_tools(self, agent_data: AgentData) -> None:
        agent_data._active_tools = agent_data._mas_all_tools
        agent_data._active_tool_schemas = agent_data._mas_all_tool_schemas

    async def _append_fork_mode(self, agent_data: AgentData) -> None:
        if agent_data._mas_fork_crop_calls >= self.fork_max_crop_calls:
            content = (
                f"{REGION_FORK_REPORT_OUTPUT_SENTINEL}\n"
                "The local crop budget is exhausted. Return the grounded "
                "Evidence Report JSON now."
            )
        else:
            content = (
                f"{REGION_FORK_CROP_OUTPUT_SENTINEL}\n"
                "Return exactly one crop_view action JSON now. Do not return "
                "an Evidence Report on this turn."
            )
        await self._append_runtime_instruction(agent_data, content)

    async def _start_region_fork(
        self,
        agent_data: AgentData,
        *,
        parent_message: dict[str, Any],
        parent_images: list[Any],
        parent_arguments: dict[str, Any],
        parent_response_text: str,
        region_fork_call_id: str,
    ) -> AgentState:
        view_id = parent_arguments.get("view_id")
        bbox = parent_arguments.get("bbox_2d")
        if not isinstance(view_id, str) or not isinstance(bbox, list) or len(bbox) != 4:
            return self._terminate(agent_data, "mas_invalid_parent_crop")
        parent_bbox = [float(value) for value in bbox]
        primary_content = next(
            (
                message.get("content")
                for message in agent_data._mas_primary_messages
                if message.get("role") == "user"
            ),
            "",
        )
        primary_summary = (
            primary_content
            if isinstance(primary_content, str)
            else json.dumps(primary_content, ensure_ascii=False)
        )
        inherited = (
            "Inherited Region Fork contract:\n"
            f"view_id={view_id}\n"
            f"parent_bbox={json.dumps(parent_bbox)}\n"
            f"Primary task summary: {primary_summary}\n"
            "Use absolute bbox_2d coordinates within parent_bbox."
        )
        inherited_parent = copy.deepcopy(parent_message)
        inherited_parent["role"] = "user"
        inherited_parent.pop("tool_call_id", None)
        agent_data._mas_parent = {
            "message": copy.deepcopy(parent_message),
            "images": list(parent_images),
            "arguments": copy.deepcopy(parent_arguments),
            "response_text": parent_response_text,
            "view_id": view_id,
            "bbox": parent_bbox,
            "crop_tool_call_id": parent_message.get("tool_call_id"),
            "region_fork_call_id": region_fork_call_id,
        }
        agent_data._mas_region_fork_call_id = region_fork_call_id
        agent_data._mas_phase = "REGION_FORK"
        agent_data.messages = [
            {"role": "system", "content": NATIVE_REGION_FORK_SYSTEM_PROMPT},
            copy.deepcopy(agent_data._mas_primary_messages[1]),
            {"role": "user", "content": inherited},
            inherited_parent,
        ]
        agent_data._context_image_data = list(parent_images)
        self._set_fork_tools(agent_data)
        await self._append_fork_mode(agent_data)
        return AgentState.GENERATING

    async def _complete_region_fork(
        self, agent_data: AgentData, report: EvidenceReport
    ) -> AgentState:
        parent = agent_data._mas_parent
        selected = next(
            (
                crop
                for crop in agent_data._mas_fork_crops
                if same_bbox(report.fine_bbox, crop["bbox"])
            ),
            None,
        )
        if selected is None:
            return self._terminate(agent_data, "mas_unobserved_evidence_report")
        compact = self._observation_payload(parent["response_text"])
        if compact is None:
            return self._terminate(agent_data, "mas_invalid_parent_observation")
        compact["fork_evidence"] = report.model_dump(mode="json")
        compact["fork_handoff"] = {
            "protocol": MAS_PROTOCOL_VERSION,
            "fork_id": f"verl_{agent_data.request_id}.fork_00",
            "best_fine_call_id": selected["observation"].get("call_id"),
        }
        merged_text = "Tool observation: " + json.dumps(
            compact, ensure_ascii=False, sort_keys=True
        )
        merged_images = list(parent["images"]) + list(selected["images"])
        merged_message = copy.deepcopy(parent["message"])
        merged_message.update(
            {
                "role": "tool",
                "name": "region_fork",
                "tool_call_id": parent["region_fork_call_id"],
                "content": [
                    {"type": "text", "text": merged_text},
                    *[{"type": "image"} for _ in merged_images],
                ],
            }
        )
        agent_data.messages = agent_data._mas_primary_messages
        agent_data.messages.append(merged_message)
        agent_data._mas_primary_images.extend(merged_images)
        agent_data._context_image_data = agent_data._mas_primary_images
        agent_data._all_image_data.extend(merged_images)
        response_ids = await self.apply_chat_template(
            [merged_message],
            images=merged_images,
            videos=None,
            remove_system_prompt=True,
        )
        if len(agent_data.response_mask) + len(response_ids) >= self.response_length:
            return self._terminate(agent_data, "response_length_before_mas_handoff")
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data.user_turns += 1
        agent_data._mas_phase = "PRIMARY"
        agent_data._mas_fork_completed = True
        self._restore_primary_tools(agent_data)
        agent_data._generation_prompt_ids = await self._render_generation_context(
            agent_data
        )
        agent_data.extra_fields["mas_handoff"] = {
            "evidence_report": report.model_dump(mode="json"),
            "parent_bbox": parent["bbox"],
            "inherited_view_id": parent["view_id"],
            "merged_image_count": len(merged_images),
        }
        return AgentState.GENERATING

    async def _handle_generating_state(
        self,
        agent_data: AgentData,
        sampling_params: dict[str, Any],
        ignore_termination: bool = False,
    ) -> AgentState:
        del ignore_termination
        phase = agent_data._mas_phase
        image_count = len(agent_data._context_image_data or [])
        state = await super()._handle_generating_state(
            agent_data, sampling_params, ignore_termination=True
        )
        agent_data.extra_fields["mas_generation_trace"].append(
            {"role": phase, "image_count": image_count}
        )
        if phase == "PRIMARY":
            agent_data._mas_primary_assistant_turns += 1
        else:
            agent_data._mas_fork_turns += 1
        if len(agent_data.response_mask) >= self.response_length:
            return self._terminate(agent_data, "response_length")
        if state == AgentState.PROCESSING_TOOLS:
            return state
        if phase == "PRIMARY":
            if agent_data._mas_fork_completed:
                return self._terminate(agent_data, "final_answer")
            if agent_data._mas_primary_assistant_turns >= self.max_assistant_turns:
                return self._terminate(agent_data, "mas_final_before_fork")
            agent_data.extra_fields.pop("termination_reason", None)
            await self._append_runtime_instruction(
                agent_data,
                "The previous terminal response was rejected by the runtime: MAS "
                "requires a completed Region Fork handoff. Return one corrected "
                "navigate_with_keep, crop_view, or region_fork tool call.",
            )
            return AgentState.GENERATING
        content = str(agent_data.messages[-1].get("content") or "")
        try:
            parsed = parse_region_fork_response(content)
            if not isinstance(parsed, EvidenceReport):
                raise ValueError("Region Fork must return an Evidence Report now")
            parent = agent_data._mas_parent
            if parsed.view_id != parent["view_id"]:
                raise ValueError(
                    "Evidence Report view_id does not match inherited view_id"
                )
            if not same_bbox(parsed.parent_bbox, parent["bbox"]):
                raise ValueError("Evidence Report parent_bbox does not match handoff")
            if not agent_data._mas_fork_crops:
                raise ValueError("Evidence Report requires a successful crop")
            if len(agent_data._mas_fork_crops) < self.fork_max_crop_calls:
                raise ValueError(
                    f"Evidence Report requires {self.fork_max_crop_calls} distinct successful crops"
                )
            if not any(
                same_bbox(parsed.fine_bbox, crop["bbox"])
                for crop in agent_data._mas_fork_crops
            ):
                raise ValueError("Evidence Report fine_bbox was not observed")
        except Exception as exc:
            if agent_data._mas_fork_turns >= self.fork_max_turns:
                return self._terminate(agent_data, "mas_fork_turn_limit")
            agent_data.extra_fields.pop("termination_reason", None)
            await self._append_runtime_instruction(
                agent_data,
                "The previous Region Fork response was rejected by the runtime: "
                f"{type(exc).__name__}: {exc}. Return one corrected crop_view "
                "action or Evidence Report JSON.",
            )
            return AgentState.GENERATING
        return await self._complete_region_fork(agent_data, parsed)

    async def _handle_region_fork_control(
        self, agent_data: AgentData
    ) -> AgentState:
        if agent_data._mas_phase != "PRIMARY":
            return self._terminate(agent_data, "mas_fork_forbidden_tool")
        if agent_data._mas_fork_completed or agent_data._mas_parent is not None:
            return self._terminate(agent_data, "mas_duplicate_region_fork")
        if len(agent_data.tool_calls) != 1 or len(agent_data._pending_tool_call_ids) != 1:
            return self._terminate(agent_data, "mas_invalid_region_fork_call")
        try:
            arguments = RegionForkInput.model_validate(
                self._tool_arguments(agent_data)
            )
        except Exception:
            return self._terminate(agent_data, "mas_invalid_region_fork_arguments")
        matches = [
            candidate
            for candidate in agent_data._mas_parent_candidates
            if candidate["arguments"].get("view_id") == arguments.view_id
            and same_bbox(candidate["arguments"].get("bbox_2d") or [], arguments.bbox_2d)
        ]
        if not matches:
            reason = (
                "mas_region_fork_without_parent"
                if not agent_data._mas_parent_candidates
                else "mas_region_fork_parent_mismatch"
            )
            return self._terminate(agent_data, reason)
        parent = matches[-1]
        return await self._start_region_fork(
            agent_data,
            parent_message=parent["message"],
            parent_images=parent["images"],
            parent_arguments=parent["arguments"],
            parent_response_text=parent["response_text"],
            region_fork_call_id=agent_data._pending_tool_call_ids[0],
        )

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        phase = agent_data._mas_phase
        tool_call = agent_data.tool_calls[0]
        if tool_call.name == "region_fork":
            return await self._handle_region_fork_control(agent_data)
        with simple_timer("tool_calls", agent_data.metrics):
            tool_response, tool_reward, tool_metrics = await self._call_tool(
                tool_call, agent_data.tools_kwargs, agent_data
            )
        message, response_images = build_tool_response_message(tool_response)
        if isinstance(message.get("content"), list):
            text_blocks = [
                block for block in message["content"] if block.get("type") == "text"
            ]
            image_blocks = [
                block for block in message["content"] if block.get("type") != "text"
            ]
            message["content"] = text_blocks + image_blocks
        if agent_data._pending_tool_call_ids:
            message["tool_call_id"] = agent_data._pending_tool_call_ids[0]
        if response_images and not getattr(self.processor, "image_processor", None):
            raise ValueError("A VLM processor is required for image tool responses")
        if tool_response.video:
            raise NotImplementedError("MAS WSI evaluation supports images only")
        if tool_reward is not None:
            agent_data.tool_rewards.append(tool_reward)
        ok = isinstance(tool_metrics, dict) and tool_metrics.get("ok") is True
        arguments = self._tool_arguments(agent_data)
        agent_data.messages.append(message)
        if response_images:
            agent_data._context_image_data.extend(response_images)
            agent_data._all_image_data.extend(response_images)
        response_ids = await self.apply_chat_template(
            [message],
            images=response_images or None,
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
            phase == "PRIMARY"
            and tool_call.name == "crop_view"
            and ok
            and not agent_data._mas_fork_completed
        ):
            agent_data._mas_parent_candidates.append(
                {
                    "message": copy.deepcopy(message),
                    "images": list(response_images),
                    "arguments": copy.deepcopy(arguments),
                    "response_text": tool_response.text or "",
                }
            )
        if phase == "REGION_FORK":
            if tool_call.name != "crop_view":
                return self._terminate(agent_data, "mas_fork_forbidden_tool")
            if ok:
                bbox = arguments.get("bbox_2d")
                view_id = arguments.get("view_id")
                parent = agent_data._mas_parent
                if (
                    not isinstance(bbox, list)
                    or len(bbox) != 4
                    or view_id != parent["view_id"]
                    or not bbox_within([float(value) for value in bbox], parent["bbox"])
                ):
                    return self._terminate(agent_data, "mas_fork_crop_outside_parent")
                observation = self._observation_payload(tool_response.text)
                if observation is None:
                    return self._terminate(agent_data, "mas_invalid_fork_observation")
                signature = json.dumps(
                    [tool_call.name, arguments],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                if signature not in agent_data._mas_fork_crop_signatures:
                    agent_data._mas_fork_crop_signatures.add(signature)
                    agent_data._mas_fork_crop_calls += 1
                    agent_data._mas_fork_crops.append(
                        {
                            "bbox": [float(value) for value in bbox],
                            "observation": observation,
                            "images": list(response_images),
                        }
                    )
            if agent_data._mas_fork_turns >= self.fork_max_turns:
                return self._terminate(agent_data, "mas_fork_turn_limit")
            await self._append_fork_mode(agent_data)
            return AgentState.GENERATING
        if (
            self.max_assistant_turns
            and agent_data._mas_primary_assistant_turns >= self.max_assistant_turns
        ):
            return self._terminate(agent_data, "tool_call_on_last_turn")
        agent_data._generation_prompt_ids = await self._render_generation_context(
            agent_data
        )
        agent_data.image_data = list(agent_data._context_image_data)
        return AgentState.GENERATING
