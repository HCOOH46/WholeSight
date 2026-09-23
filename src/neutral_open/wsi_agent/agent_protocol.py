from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


_TOOL_NAMES = Literal["navigate_with_keep", "crop_view", "final_answer"]
_CODE_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class AgentAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tool: _TOOL_NAMES
    param: dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    """Public, trainable agent response. It is not a hidden reasoning trace."""

    model_config = ConfigDict(extra="forbid", strict=True)

    thought: str = Field(min_length=1, max_length=2000)
    action: AgentAction
    plan: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("thought")
    @classmethod
    def normalize_thought(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("thought cannot be empty")
        return value

    @field_validator("plan")
    @classmethod
    def normalize_plan(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for value in values:
            normalized = " ".join(value.split())
            if not normalized:
                raise ValueError("plan items cannot be empty")
            cleaned.append(normalized)
        return cleaned


def parse_agent_step(raw: str) -> AgentStep:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("model response is empty")
    text = raw.strip()
    match = _CODE_FENCE.fullmatch(text)
    if match:
        text = match.group(1).strip()
    decoder = json.JSONDecoder()
    payload, offset = decoder.raw_decode(text)
    if text[offset:].strip():
        raise ValueError("model response contains text outside the JSON object")
    if not isinstance(payload, dict):
        raise ValueError("model response must be one JSON object")
    return AgentStep.model_validate(payload)
