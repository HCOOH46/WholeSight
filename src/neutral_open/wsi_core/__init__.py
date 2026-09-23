"""Framework-independent WSI navigation primitives.

This package intentionally contains no agent loop, model loading, run-state, or
artifact-directory policy. LangChain and verl adapters should call this layer.
"""

from .contracts import (
    BBoxL0,
    TargetMagnification,
    SlideGeometry,
    TargetMPP,
    ViewRequest,
    ViewTransform,
    map_normalized_bbox,
    build_view_transform,
    fit_bbox_within,
)
from .global_navigation import NavigationSpec, NavigationWindow, aggregate_navigation_windows
from .keep_index import (
    H5KeepIndex,
    KeepIndexMetadata,
    NormalizedKeepFeatures,
    PatchScoreMap,
)
from .openslide_view import (
    ReadPlan,
    RenderedView,
    inspect_bbox,
    plan_read,
    render_view,
    slide_geometry_from_openslide,
)

__all__ = [
    "BBoxL0",
    "H5KeepIndex",
    "KeepIndexMetadata",
    "NavigationSpec",
    "NavigationWindow",
    "NormalizedKeepFeatures",
    "PatchScoreMap",
    "ReadPlan",
    "TargetMagnification",
    "RenderedView",
    "SlideGeometry",
    "TargetMPP",
    "build_view_transform",
    "fit_bbox_within",
    "ViewRequest",
    "ViewTransform",
    "aggregate_navigation_windows",
    "inspect_bbox",
    "map_normalized_bbox",
    "plan_read",
    "render_view",
    "slide_geometry_from_openslide",
]
