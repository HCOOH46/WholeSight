from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from PIL import Image

from .contracts import (
    BBoxL0,
    Resolution,
    SlideGeometry,
    ViewRequest,
    ViewTransform,
    build_view_transform,
    map_normalized_bbox,
)


def _positive_property(
    properties: Mapping[str, Any],
    keys: Sequence[str],
) -> float | None:
    for key in keys:
        raw = properties.get(key)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            return value
    return None


def slide_geometry_from_openslide(
    slide: Any,
    *,
    slide_id: str,
    source_fingerprint: str | None = None,
) -> SlideGeometry:
    """Read geometry without inventing missing MPP or objective power."""

    properties = dict(getattr(slide, "properties", {}) or {})
    shared_aperio_mpp = _positive_property(properties, ("aperio.MPP",))
    mpp_x = _positive_property(properties, ("openslide.mpp-x",)) or shared_aperio_mpp
    mpp_y = _positive_property(properties, ("openslide.mpp-y",)) or shared_aperio_mpp
    if (mpp_x is None) != (mpp_y is None):
        mpp_x = None
        mpp_y = None
    objective = _positive_property(
        properties,
        ("openslide.objective-power", "aperio.AppMag"),
    )

    dimensions = tuple(
        (int(width), int(height))
        for width, height in tuple(slide.level_dimensions)
    )
    downsamples = tuple(float(value) for value in tuple(slide.level_downsamples))
    return SlideGeometry(
        slide_id=slide_id,
        width_l0=int(slide.dimensions[0]),
        height_l0=int(slide.dimensions[1]),
        level_dimensions=dimensions,
        level_downsamples=downsamples,
        mpp_x=mpp_x,
        mpp_y=mpp_y,
        objective_power_l0=objective,
        source_fingerprint=source_fingerprint,
    )


@dataclass(frozen=True)
class ReadPlan:
    slide_id: str
    requested_bbox_l0: BBoxL0
    clipped_bbox_l0: BBoxL0 | None
    output_size: tuple[int, int]
    requested_downsample_xy: tuple[float, float]
    level: int
    level_downsample: float
    read_location_l0: tuple[int, int]
    read_size_level: tuple[int, int]

    @property
    def requires_read(self) -> bool:
        return self.clipped_bbox_l0 is not None


def plan_read(request: ViewRequest, geometry: SlideGeometry) -> ReadPlan:
    """Choose the coarsest pyramid level that does not undersample the request."""

    if request.slide_id != geometry.slide_id:
        raise ValueError("view request and slide geometry refer to different slides")
    bbox = request.bbox_l0
    output_width, output_height = request.output_size
    requested_ds = (bbox.width / output_width, bbox.height / output_height)
    target_ds = min(requested_ds)
    level = 0
    for index, downsample in enumerate(geometry.level_downsamples):
        if downsample <= target_ds * (1.0 + 1e-9):
            level = index
        else:
            break
    downsample = geometry.level_downsamples[level]
    clipped = bbox.intersection(geometry.bounds)
    if clipped is None:
        location = (0, 0)
        read_size = (0, 0)
    else:
        location = (math.floor(clipped.x0), math.floor(clipped.y0))
        read_size = (
            max(1, math.ceil((clipped.x1 - location[0]) / downsample) + 2),
            max(1, math.ceil((clipped.y1 - location[1]) / downsample) + 2),
        )
    return ReadPlan(
        slide_id=request.slide_id,
        requested_bbox_l0=bbox,
        clipped_bbox_l0=clipped,
        output_size=request.output_size,
        requested_downsample_xy=requested_ds,
        level=level,
        level_downsample=downsample,
        read_location_l0=location,
        read_size_level=read_size,
    )


@dataclass(frozen=True)
class RenderedView:
    image: Image.Image
    geometry: SlideGeometry
    request: ViewRequest
    transform: ViewTransform
    read_plan: ReadPlan

    def metadata(self) -> dict[str, Any]:
        clipped = self.read_plan.clipped_bbox_l0
        return {
            "slide_id": self.geometry.slide_id,
            "coordinate_system": "level0_pixel_edges_half_open",
            "requested_bbox_l0": list(self.request.bbox_l0.as_tuple()),
            "clipped_bbox_l0": None if clipped is None else list(clipped.as_tuple()),
            "output_size": list(self.request.output_size),
            "content_rect_px": list(self.transform.content_rect_px),
            "level": self.read_plan.level,
            "level_downsample": self.read_plan.level_downsample,
            "requested_downsample_xy": list(self.read_plan.requested_downsample_xy),
            "read_location_l0": list(self.read_plan.read_location_l0),
            "read_size_level": list(self.read_plan.read_size_level),
            "l0_to_view": [list(row) for row in self.transform.l0_to_view],
            "view_to_l0": [list(row) for row in self.transform.view_to_l0],
            "mpp_l0": None
            if self.geometry.mpp_x is None
            else [self.geometry.mpp_x, self.geometry.mpp_y],
            "objective_power_l0": self.geometry.objective_power_l0,
            "source_fingerprint": self.geometry.source_fingerprint,
        }


def _white_composite(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    background.alpha_composite(rgba)
    return background.convert("RGB")


def render_view(
    slide: Any,
    request: ViewRequest,
    *,
    geometry: SlideGeometry | None = None,
) -> RenderedView:
    geometry = geometry or slide_geometry_from_openslide(slide, slide_id=request.slide_id)
    if tuple(map(int, slide.dimensions)) != (geometry.width_l0, geometry.height_l0):
        raise ValueError("OpenSlide dimensions conflict with slide geometry")
    transform = build_view_transform(request, geometry)
    read_plan = plan_read(request, geometry)
    if not read_plan.requires_read:
        image = Image.new("RGB", request.output_size, "white")
        return RenderedView(image, geometry, request, transform, read_plan)

    raw = slide.read_region(
        read_plan.read_location_l0,
        read_plan.level,
        read_plan.read_size_level,
    )
    if tuple(raw.size) != read_plan.read_size_level:
        raise ValueError("OpenSlide returned a region with an unexpected size")
    source = _white_composite(raw)
    bbox = request.bbox_l0
    output_width, output_height = request.output_size
    downsample = read_plan.level_downsample
    origin_x, origin_y = read_plan.read_location_l0
    affine = (
        bbox.width / (output_width * downsample),
        0.0,
        (bbox.x0 - origin_x) / downsample,
        0.0,
        bbox.height / (output_height * downsample),
        (bbox.y0 - origin_y) / downsample,
    )
    image = source.transform(
        request.output_size,
        Image.Transform.AFFINE,
        affine,
        resample=Image.Resampling.BICUBIC,
        fillcolor=(255, 255, 255),
    ).convert("RGB")
    return RenderedView(image, geometry, request, transform, read_plan)


def inspect_bbox(
    parent_transform: ViewTransform,
    bbox01: Sequence[float],
    geometry: SlideGeometry,
    *,
    output_size: tuple[int, int] = (1024, 1024),
    resolution: Resolution | None = None,
    fit_to_slide: bool = True,
) -> ViewRequest:
    """Map a VLM selection to L0, optionally recentering a fixed-resolution FOV."""

    if parent_transform.slide_id != geometry.slide_id:
        raise ValueError("parent view and slide geometry refer to different slides")
    selected = map_normalized_bbox(parent_transform, bbox01)
    if resolution is None:
        return ViewRequest.from_bbox(
            geometry.slide_id,
            selected,
            output_size,
            bounds=geometry.bounds if fit_to_slide else None,
        )
    return ViewRequest.from_resolution(
        geometry,
        selected.center,
        output_size,
        resolution,
        fit_to_slide=fit_to_slide,
    )
