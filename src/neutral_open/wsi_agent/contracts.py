from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


SCHEMA_VERSION = "wsi-agent-tools-v1"


class ToolServerError(RuntimeError):
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


@dataclass(frozen=True)
class ArtifactRef:
    path: Path
    sha256: str
    media_type: str
    width: int | None = None
    height: int | None = None
    view_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "artifact_uri": str(self.path),
            "sha256": self.sha256,
            "media_type": self.media_type,
        }
        if self.width is not None and self.height is not None:
            payload["image_size"] = [self.width, self.height]
        if self.view_id is not None:
            payload["view_id"] = self.view_id
        return payload


@dataclass(frozen=True)
class CropPolicy:
    target_magnification: float = 20.0
    min_side_px_at_target: int = 256
    max_side_px_at_target: int = 1024

    def __post_init__(self) -> None:
        if not math.isfinite(self.target_magnification) or self.target_magnification <= 0:
            raise ValueError("target_magnification must be finite and positive")
        if self.min_side_px_at_target <= 0:
            raise ValueError("min_side_px_at_target must be positive")
        if self.max_side_px_at_target < self.min_side_px_at_target:
            raise ValueError("max_side_px_at_target must be >= min_side_px_at_target")


def normalize_keywords(
    keywords: Sequence[str],
    *,
    max_keywords: int = 8,
    max_keyword_chars: int = 160,
) -> tuple[str, ...]:
    if isinstance(keywords, (str, bytes)):
        raise ToolServerError("invalid_keywords", "keywords must be a list of strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in keywords:
        if not isinstance(raw, str):
            raise ToolServerError("invalid_keywords", "every keyword must be a string")
        value = " ".join(raw.split())
        if not value:
            continue
        if len(value) > max_keyword_chars:
            raise ToolServerError(
                "invalid_keywords",
                f"one keyword exceeds {max_keyword_chars} characters",
            )
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(value)
    if not cleaned:
        raise ToolServerError("invalid_keywords", "at least one non-empty keyword is required")
    if len(cleaned) > max_keywords:
        raise ToolServerError(
            "invalid_keywords",
            f"at most {max_keywords} unique keywords are allowed",
        )
    return tuple(cleaned)


def validate_thumbnail_bbox(
    bbox_2d: Sequence[float],
    image_size: tuple[int, int],
) -> tuple[float, float, float, float]:
    try:
        item_count = len(bbox_2d)
    except TypeError as exc:
        raise ToolServerError("invalid_bbox", "bbox_2d must be an array") from exc
    if item_count != 4:
        raise ToolServerError(
            "invalid_bbox",
            "bbox_2d must contain [x0, y0, x1, y1] in thumbnail pixels",
        )
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox_2d)
    except (TypeError, ValueError) as exc:
        raise ToolServerError("invalid_bbox", "bbox_2d values must be numbers") from exc
    width, height = image_size
    if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
        raise ToolServerError("invalid_bbox", "bbox_2d values must be finite")
    if x1 <= x0 or y1 <= y0:
        raise ToolServerError("invalid_bbox", "bbox_2d must have positive width and height")
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ToolServerError(
            "bbox_outside_view",
            f"bbox_2d must stay within the {width}x{height} thumbnail",
        )
    return (x0, y0, x1, y1)


def success_observation(
    tool_name: str,
    call_id: str,
    data: dict[str, Any],
    *,
    images: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "tool_name": tool_name,
        "tool_version": "1.0.0",
        "call_id": call_id,
        "ok": True,
        "data": data,
        "images": images or [],
        "error": None,
        "warnings": warnings or [],
        "metadata": metadata or {},
    }


def error_observation(
    tool_name: str,
    call_id: str,
    error: ToolServerError,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "tool_name": tool_name,
        "tool_version": "1.0.0",
        "call_id": call_id,
        "ok": False,
        "data": None,
        "images": [],
        "error": {
            "code": error.code,
            "message": str(error),
            "retryable": error.retryable,
        },
        "warnings": [],
        "metadata": {},
    }
