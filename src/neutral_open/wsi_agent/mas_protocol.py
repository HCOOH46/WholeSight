from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .agent_protocol import AgentStep


MAS_PROTOCOL_VERSION = "wsi-agent-mas-single-fork-v1"
PRIMARY_ROLE = "PRIMARY"
REGION_FORK_ROLE = "REGION_FORK"
REGION_FORK_ROLE_SENTINEL = "ROLE: REGION_FORK"
REGION_FORK_CROP_OUTPUT_SENTINEL = "OUTPUT_MODE: REGION_FORK_CROP"
REGION_FORK_REPORT_OUTPUT_SENTINEL = "OUTPUT_MODE: REGION_FORK_REPORT"
_CODE_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class RegionForkInput(BaseModel):
    """Strict host-control arguments for a model-visible REGION handoff."""

    model_config = ConfigDict(extra="forbid", strict=True)

    view_id: str = Field(min_length=1)
    bbox_2d: list[float]

    @field_validator("view_id")
    @classmethod
    def normalize_view_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("view_id cannot be empty")
        return normalized

    @field_validator("bbox_2d")
    @classmethod
    def validate_bbox(cls, values: list[float]) -> list[float]:
        if len(values) != 4:
            raise ValueError("bbox_2d must contain exactly four coordinates")
        normalized = [float(value) for value in values]
        if any(not math.isfinite(value) for value in normalized):
            raise ValueError("bbox_2d coordinates must be finite")
        if not (normalized[0] < normalized[2] and normalized[1] < normalized[3]):
            raise ValueError("bbox_2d must have positive width and height")
        return normalized


def region_fork_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "region_fork",
            "description": (
                "Start the context-isolated REGION worker on a previously observed "
                "successful PRIMARY crop and return its Evidence Report."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "view_id": {"type": "string"},
                    "bbox_2d": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
                "required": ["view_id", "bbox_2d"],
                "additionalProperties": False,
            },
        },
    }


@dataclass(frozen=True)
class MasSamplingConfig:
    """Host-controlled two-role MAS sampling contract."""

    fork_max_crop_calls: int = 2
    fork_max_turns: int = 4

    def __post_init__(self) -> None:
        for name in ("fork_max_crop_calls", "fork_max_turns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.fork_max_crop_calls > 2:
            raise ValueError("fork_max_crop_calls cannot exceed 2 in MAS v1")
        if self.fork_max_turns < 2:
            raise ValueError("fork_max_turns must allow a crop and evidence report")

    def as_contract(self) -> dict[str, Any]:
        return {
            "protocol_version": MAS_PROTOCOL_VERSION,
            "roles": [PRIMARY_ROLE, REGION_FORK_ROLE],
            "fork_count": 1,
            "fork_min_crop_calls": 1,
            **asdict(self),
        }


class EvidenceReport(BaseModel):
    """Grounded terminal handoff from one Region Fork to the Primary."""

    model_config = ConfigDict(extra="forbid", strict=True)

    view_id: str = Field(min_length=1)
    parent_bbox: list[float]
    fine_bbox: list[float]
    findings: list[str] = Field(min_length=1, max_length=12)
    diagnostic_implication: list[str] = Field(max_length=6)
    evidence_quality: Literal["sufficient", "insufficient", "low_quality"]
    confidence: float = Field(ge=0.0, le=1.0)
    recommended_action: Literal["verify_or_answer", "continue_crop"]

    @field_validator("view_id")
    @classmethod
    def normalize_view_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("view_id cannot be empty")
        return normalized

    @field_validator("parent_bbox", "fine_bbox")
    @classmethod
    def validate_bbox(cls, values: list[float]) -> list[float]:
        if len(values) != 4:
            raise ValueError("bbox must contain exactly four coordinates")
        normalized = [float(value) for value in values]
        if any(not math.isfinite(value) for value in normalized):
            raise ValueError("bbox coordinates must be finite")
        if not (normalized[0] < normalized[2] and normalized[1] < normalized[3]):
            raise ValueError("bbox must have positive width and height")
        return normalized

    @field_validator("findings", "diagnostic_implication")
    @classmethod
    def normalize_statements(cls, values: list[str]) -> list[str]:
        normalized = [" ".join(value.split()) for value in values]
        if any(not value for value in normalized):
            raise ValueError("evidence statements cannot be empty")
        return normalized


REGION_FORK_SYSTEM_PROMPT = f"""{REGION_FORK_ROLE_SENTINEL}

You are a context-isolated local pathology evidence agent. The Primary Agent
has already executed navigate_with_keep and supplied one valid inherited
view_id and parent bbox. Do not call navigate_with_keep. Use crop_view only
with that inherited view_id and only within the supplied parent bbox. All
bbox_2d values are absolute coordinates in the inherited 1024x1024 view.

Your task is local evidence acquisition, not the final case answer. Make one
or two high-resolution crop_view calls. When local evidence is ready, return
only one Evidence Report JSON object with exactly these fields:
view_id, parent_bbox, fine_bbox, findings, diagnostic_implication,
evidence_quality, confidence, recommended_action. fine_bbox must identify one
successful crop you actually observed. findings must describe direct visual
morphology. evidence_quality must be sufficient, insufficient, or low_quality;
recommended_action must be verify_or_answer or continue_crop.

For a crop, use the normal strict action wrapper:
{{"thought":"brief public evidence summary","action":{{"tool":"crop_view","param":{{"view_id":"...","bbox_2d":[x1,y1,x2,y2]}}}},"plan":["next step"]}}
Do not return markdown or text outside the one JSON object.
"""


NATIVE_REGION_FORK_SYSTEM_PROMPT = f"""{REGION_FORK_ROLE_SENTINEL}

The Primary Agent already executed navigate_with_keep and supplied a valid
inherited view_id, parent bbox, and parent crop. Do not navigate. Use only the
crop_view tool, keep the inherited view_id, and keep every bbox_2d inside the
parent bbox. Coordinates are absolute in the inherited 1024x1024 view.

Acquire local high-resolution evidence rather than answering the case. After
one or two crops, return a JSON Evidence Report with view_id, parent_bbox,
fine_bbox, findings, diagnostic_implication, evidence_quality, confidence,
and recommended_action. Ground findings in the observed fine crop.
"""


def evidence_report_json_schema() -> dict[str, Any]:
    return EvidenceReport.model_json_schema()


def parse_region_fork_response(raw: str) -> AgentStep | EvidenceReport:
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
    if "action" in payload:
        step = AgentStep.model_validate(payload)
        if step.action.tool != "crop_view":
            raise ValueError("Region Fork may only call crop_view")
        return step
    return EvidenceReport.model_validate(payload)


def bbox_within(inner: list[float], outer: list[float]) -> bool:
    return (
        inner[0] >= outer[0]
        and inner[1] >= outer[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def same_bbox(left: list[float], right: list[float]) -> bool:
    return len(left) == len(right) == 4 and all(
        math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
        for a, b in zip(left, right, strict=True)
    )
