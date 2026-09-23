from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence


def _positive_pair(value: Sequence[float | int], name: str) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values")
    pair = (float(value[0]), float(value[1]))
    if not all(math.isfinite(item) and item > 0 for item in pair):
        raise ValueError(f"{name} values must be finite and positive")
    return pair


@dataclass(frozen=True)
class BBoxL0:
    """Half-open level-0 pixel-edge bounding box: [x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        values = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("level-0 bbox values must be finite")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("level-0 bbox must have positive width and height")

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def intersection(self, other: BBoxL0) -> BBoxL0 | None:
        x0 = max(self.x0, other.x0)
        y0 = max(self.y0, other.y0)
        x1 = min(self.x1, other.x1)
        y1 = min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return None
        return BBoxL0(x0, y0, x1, y1)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass(frozen=True)
class TargetMPP:
    mpp_x: float
    mpp_y: float

    def __post_init__(self) -> None:
        pair = _positive_pair((self.mpp_x, self.mpp_y), "target MPP")
        object.__setattr__(self, "mpp_x", pair[0])
        object.__setattr__(self, "mpp_y", pair[1])


@dataclass(frozen=True)
class TargetMagnification:
    value: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.value) or self.value <= 0:
            raise ValueError("target magnification must be finite and positive")


Resolution = TargetMPP | TargetMagnification


@dataclass(frozen=True)
class SlideGeometry:
    slide_id: str
    width_l0: int
    height_l0: int
    level_dimensions: tuple[tuple[int, int], ...]
    level_downsamples: tuple[float, ...]
    mpp_x: float | None = None
    mpp_y: float | None = None
    objective_power_l0: float | None = None
    source_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not self.slide_id:
            raise ValueError("slide_id must not be empty")
        if self.width_l0 <= 0 or self.height_l0 <= 0:
            raise ValueError("level-0 dimensions must be positive")
        if not self.level_dimensions or len(self.level_dimensions) != len(
            self.level_downsamples
        ):
            raise ValueError("level dimensions and downsamples must be non-empty and aligned")
        if tuple(self.level_dimensions[0]) != (self.width_l0, self.height_l0):
            raise ValueError("first pyramid level must match level-0 dimensions")
        previous = 0.0
        for dimensions, downsample in zip(
            self.level_dimensions,
            self.level_downsamples,
            strict=True,
        ):
            if len(dimensions) != 2 or dimensions[0] <= 0 or dimensions[1] <= 0:
                raise ValueError("all pyramid dimensions must be positive width/height pairs")
            if not math.isfinite(downsample) or downsample < 1.0 or downsample < previous:
                raise ValueError("level downsamples must be finite, >= 1, and non-decreasing")
            previous = downsample
        if abs(float(self.level_downsamples[0]) - 1.0) > 1e-6:
            raise ValueError("first pyramid downsample must be 1")
        for name, value in (
            ("mpp_x", self.mpp_x),
            ("mpp_y", self.mpp_y),
            ("objective_power_l0", self.objective_power_l0),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if (self.mpp_x is None) != (self.mpp_y is None):
            raise ValueError("mpp_x and mpp_y must either both be present or both be absent")

    @property
    def bounds(self) -> BBoxL0:
        return BBoxL0(0.0, 0.0, float(self.width_l0), float(self.height_l0))

    def level0_size_for_output(
        self,
        output_size: tuple[int, int],
        resolution: Resolution,
    ) -> tuple[float, float]:
        width, height = _positive_pair(output_size, "output_size")
        if isinstance(resolution, TargetMPP):
            if self.mpp_x is None or self.mpp_y is None:
                raise ValueError("target MPP requires slide level-0 MPP metadata")
            return (
                width * resolution.mpp_x / self.mpp_x,
                height * resolution.mpp_y / self.mpp_y,
            )
        if self.objective_power_l0 is None:
            raise ValueError("target magnification requires level-0 objective power")
        downsample = self.objective_power_l0 / resolution.value
        return (width * downsample, height * downsample)


def _fit_bbox_to_aspect(bbox: BBoxL0, output_size: tuple[int, int]) -> BBoxL0:
    out_w, out_h = _positive_pair(output_size, "output_size")
    target_aspect = out_w / out_h
    bbox_aspect = bbox.width / bbox.height
    cx, cy = bbox.center
    if bbox_aspect < target_aspect:
        width = bbox.height * target_aspect
        return BBoxL0(cx - width / 2.0, bbox.y0, cx + width / 2.0, bbox.y1)
    if bbox_aspect > target_aspect:
        height = bbox.width / target_aspect
        return BBoxL0(bbox.x0, cy - height / 2.0, bbox.x1, cy + height / 2.0)
    return bbox


def fit_bbox_within(bbox: BBoxL0, bounds: BBoxL0) -> BBoxL0:
    """Translate a bbox into bounds without changing its field of view."""

    def fit_axis(
        start: float,
        end: float,
        bound_start: float,
        bound_end: float,
    ) -> tuple[float, float]:
        size = end - start
        bound_size = bound_end - bound_start
        if size > bound_size:
            center = (bound_start + bound_end) / 2.0
            return center - size / 2.0, center + size / 2.0
        if start < bound_start:
            return bound_start, bound_start + size
        if end > bound_end:
            return bound_end - size, bound_end
        return start, end

    x0, x1 = fit_axis(bbox.x0, bbox.x1, bounds.x0, bounds.x1)
    y0, y1 = fit_axis(bbox.y0, bbox.y1, bounds.y0, bounds.y1)
    return BBoxL0(x0, y0, x1, y1)


@dataclass(frozen=True)
class ViewRequest:
    slide_id: str
    bbox_l0: BBoxL0
    output_size: tuple[int, int]
    padding: Literal["white"] = "white"

    def __post_init__(self) -> None:
        if not self.slide_id:
            raise ValueError("slide_id must not be empty")
        width, height = _positive_pair(self.output_size, "output_size")
        if not width.is_integer() or not height.is_integer():
            raise ValueError("output_size must use integer pixels")
        object.__setattr__(self, "output_size", (int(width), int(height)))
        if self.padding != "white":
            raise ValueError("only deterministic white padding is supported")

    @classmethod
    def from_bbox(
        cls,
        slide_id: str,
        bbox_l0: BBoxL0,
        output_size: tuple[int, int],
        *,
        aspect_policy: Literal["expand", "stretch"] = "expand",
        bounds: BBoxL0 | None = None,
    ) -> ViewRequest:
        if aspect_policy not in {"expand", "stretch"}:
            raise ValueError("aspect_policy must be 'expand' or 'stretch'")
        fitted = (
            _fit_bbox_to_aspect(bbox_l0, output_size) if aspect_policy == "expand" else bbox_l0
        )
        if bounds is not None:
            fitted = fit_bbox_within(fitted, bounds)
        return cls(slide_id=slide_id, bbox_l0=fitted, output_size=output_size)

    @classmethod
    def from_resolution(
        cls,
        geometry: SlideGeometry,
        center_l0: tuple[float, float],
        output_size: tuple[int, int],
        resolution: Resolution,
        *,
        fit_to_slide: bool = False,
    ) -> ViewRequest:
        cx, cy = center_l0
        if not math.isfinite(cx) or not math.isfinite(cy):
            raise ValueError("view center must be finite")
        width_l0, height_l0 = geometry.level0_size_for_output(output_size, resolution)
        request = cls(
            slide_id=geometry.slide_id,
            bbox_l0=BBoxL0(
                cx - width_l0 / 2.0,
                cy - height_l0 / 2.0,
                cx + width_l0 / 2.0,
                cy + height_l0 / 2.0,
            ),
            output_size=output_size,
        )
        if fit_to_slide:
            return cls(
                request.slide_id,
                fit_bbox_within(request.bbox_l0, geometry.bounds),
                request.output_size,
            )
        return request



@dataclass(frozen=True)
class ViewTransform:
    slide_id: str
    requested_bbox_l0: BBoxL0
    output_size: tuple[int, int]
    content_rect_px: tuple[float, float, float, float]
    l0_to_view: tuple[tuple[float, float, float], ...]
    view_to_l0: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if not self.slide_id:
            raise ValueError("slide_id must not be empty")
        if len(self.output_size) != 2 or min(self.output_size) <= 0:
            raise ValueError("output_size must contain two positive integers")
        if len(self.content_rect_px) != 4:
            raise ValueError("content_rect_px must contain four values")
        if len(self.l0_to_view) != 3 or any(len(row) != 3 for row in self.l0_to_view):
            raise ValueError("l0_to_view must be a 3x3 matrix")
        if len(self.view_to_l0) != 3 or any(len(row) != 3 for row in self.view_to_l0):
            raise ValueError("view_to_l0 must be a 3x3 matrix")


def build_view_transform(request: ViewRequest, geometry: SlideGeometry) -> ViewTransform:
    if request.slide_id != geometry.slide_id:
        raise ValueError("view request and slide geometry refer to different slides")
    bbox = request.bbox_l0
    out_w, out_h = request.output_size
    sx = out_w / bbox.width
    sy = out_h / bbox.height
    l0_to_view = (
        (sx, 0.0, -bbox.x0 * sx),
        (0.0, sy, -bbox.y0 * sy),
        (0.0, 0.0, 1.0),
    )
    view_to_l0 = (
        (1.0 / sx, 0.0, bbox.x0),
        (0.0, 1.0 / sy, bbox.y0),
        (0.0, 0.0, 1.0),
    )
    content = bbox.intersection(geometry.bounds)
    if content is None:
        content_rect = (0.0, 0.0, 0.0, 0.0)
    else:
        content_rect = (
            (content.x0 - bbox.x0) * sx,
            (content.y0 - bbox.y0) * sy,
            (content.x1 - bbox.x0) * sx,
            (content.y1 - bbox.y0) * sy,
        )
    return ViewTransform(
        request.slide_id,
        bbox,
        request.output_size,
        content_rect,
        l0_to_view,
        view_to_l0,
    )


def map_normalized_bbox(
    transform: ViewTransform,
    bbox01: Sequence[float],
) -> BBoxL0:
    """Map strict [0, 1] view edge coordinates back to level-0."""

    if len(bbox01) != 4:
        raise ValueError("normalized bbox must contain [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (float(value) for value in bbox01)
    if not all(
        math.isfinite(value) and 0.0 <= value <= 1.0 for value in (x0, y0, x1, y1)
    ):
        raise ValueError("normalized bbox values must be finite and within [0, 1]")
    if x1 <= x0 or y1 <= y0:
        raise ValueError("normalized bbox must have positive width and height")
    bbox = transform.requested_bbox_l0
    return BBoxL0(
        bbox.x0 + x0 * bbox.width,
        bbox.y0 + y0 * bbox.height,
        bbox.x0 + x1 * bbox.width,
        bbox.y0 + y1 * bbox.height,
    )
