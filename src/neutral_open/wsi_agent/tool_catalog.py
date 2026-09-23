from __future__ import annotations

from copy import deepcopy
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

Keyword = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=160),
]


class NavigateWithKeepInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    keywords: list[Keyword] = Field(
        min_length=1,
        max_length=8,
        description=(
            "Short pathology concepts inferred from the question; each concept "
            "is encoded separately and fused."
        ),
    )
    max_views: int = Field(
        default=5,
        ge=1,
        le=8,
        description="Number of ranked navigation nodes to return.",
    )


class CropViewInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    view_id: str = Field(
        min_length=1,
        description="A view_id returned by navigate_with_keep in the same session.",
    )
    bbox_2d: list[FiniteFloat] = Field(
        min_length=4,
        max_length=4,
        description=(
            "Half-open [x0,y0,x1,y1] pixel-edge bbox in the 1024x1024 "
            "navigation thumbnail."
        ),
    )


_TOOL_INPUT_MODELS: dict[str, type[BaseModel]] = {
    "navigate_with_keep": NavigateWithKeepInput,
    "crop_view": CropViewInput,
}

_TOOL_DESCRIPTIONS = {
    "navigate_with_keep": (
        "Encode one or more pathology keywords with KEEP, score the precomputed "
        "20x/256px WSI patch index, and return five ranked 1024x1024 navigation "
        "thumbnails at 5x by default."
    ),
    "crop_view": (
        "Crop a diagnostic 20x ROI from a KEEP navigation thumbnail. The backend "
        "maps thumbnail pixel-edge coordinates through the session's view "
        "transform and reads the corresponding WSI region with OpenSlide."
    ),
}


def tool_input_model(tool_name: str) -> type[BaseModel]:
    try:
        return _TOOL_INPUT_MODELS[tool_name]
    except KeyError as exc:
        raise ValueError(f"unknown model tool: {tool_name}") from exc


def tool_input_schema(tool_name: str) -> dict[str, Any]:
    schema = tool_input_model(tool_name).model_json_schema()
    schema.pop("title", None)
    for property_schema in schema.get("properties", {}).values():
        property_schema.pop("title", None)
    return deepcopy(schema)


def validate_tool_arguments(
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be one JSON object")
    return tool_input_model(tool_name).model_validate(arguments).model_dump()


def model_tool_schemas() -> list[dict[str, Any]]:
    """Generate schemas from the same strict contracts used at runtime."""

    return [
        {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": _TOOL_DESCRIPTIONS[tool_name],
                "parameters": tool_input_schema(tool_name),
            },
        }
        for tool_name in ("navigate_with_keep", "crop_view")
    ]
