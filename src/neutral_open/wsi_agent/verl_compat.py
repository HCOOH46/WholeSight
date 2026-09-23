from __future__ import annotations

from typing import Any

from verl.tools.schemas import ToolResponse


def _as_items(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return [item for item in value if item is not None]
    return [value]


def build_tool_response_message(
    tool_response: ToolResponse,
) -> tuple[dict[str, Any], list[Any]]:
    """Build a text-first tool message for this older verl baseline.

    Newer verl releases export the same helper from tool_agent_loop. The H800
    baseline predates that export, so compatibility stays in this project
    layer instead of patching verl core.
    """

    images = _as_items(tool_response.image)
    videos = _as_items(tool_response.video)
    text = tool_response.text or ""
    if not images and not videos:
        return {"role": "tool", "content": text}, []

    blocks: list[dict[str, Any]] = []
    if text:
        blocks.append({"type": "text", "text": text})
    blocks.extend({"type": "image"} for _ in images)
    blocks.extend({"type": "video"} for _ in videos)
    return {"role": "tool", "content": blocks}, images
