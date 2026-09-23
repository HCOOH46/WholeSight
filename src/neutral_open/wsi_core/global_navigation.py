from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .contracts import BBoxL0, SlideGeometry
from .keep_index import PatchScoreMap


@dataclass(frozen=True)
class NavigationSpec:
    """Exhaustive KEEP heatmap aggregation on the native patch lattice."""

    window_patches: tuple[int, int] = (16, 16)
    output_size: tuple[int, int] = (1024, 1024)
    high_score_fraction: float = 0.05
    min_patch_coverage: float = 0.10
    max_views: int = 5
    nms_iou: float = 0.25

    def __post_init__(self) -> None:
        if len(self.window_patches) != 2 or any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value <= 0
            for value in self.window_patches
        ):
            raise ValueError("window_patches must contain two positive integers")
        if len(self.output_size) != 2 or any(
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value <= 0
            for value in self.output_size
        ):
            raise ValueError("output_size must contain two positive integers")
        if not 0.0 < self.high_score_fraction <= 1.0:
            raise ValueError("high_score_fraction must be within (0, 1]")
        if not 0.0 < self.min_patch_coverage <= 1.0:
            raise ValueError("min_patch_coverage must be within (0, 1]")
        if (
            isinstance(self.max_views, bool)
            or not isinstance(self.max_views, (int, np.integer))
            or self.max_views <= 0
        ):
            raise ValueError("max_views must be a positive integer")
        if not 0.0 <= self.nms_iou < 1.0:
            raise ValueError("nms_iou must be within [0, 1)")


@dataclass(frozen=True)
class NavigationWindow:
    rank: int
    bbox_l0: BBoxL0
    score: float
    mean_similarity: float
    patch_coverage: float
    patch_count: int
    high_score_patch_count: int
    contributing_row_ids: tuple[int, ...]
    candidate_count: int
    eligible_candidate_count: int


def _bbox_iou(left: BBoxL0, right: BBoxL0) -> float:
    intersection = left.intersection(right)
    if intersection is None:
        return 0.0
    intersection_area = intersection.width * intersection.height
    union = left.width * left.height + right.width * right.height - intersection_area
    return intersection_area / union if union > 0 else 0.0


def _validate_score_map(score_map: PatchScoreMap, geometry: SlideGeometry) -> None:
    if score_map.wsi_id != geometry.slide_id:
        raise ValueError("score map and slide geometry refer to different slides")
    if score_map.level0_size != (geometry.width_l0, geometry.height_l0):
        raise ValueError("score map level-0 dimensions conflict with slide geometry")
    if not np.isfinite(score_map.scores).all():
        raise ValueError("score map contains NaN or Inf")
    if (score_map.coords_l0 < 0).any():
        raise ValueError("score map contains negative coordinates")


def _window_sum(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    prefix = np.pad(grid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (
        prefix[height:, width:]
        - prefix[:-height, width:]
        - prefix[height:, :-width]
        + prefix[:-height, :-width]
    )


def aggregate_navigation_windows(
    score_map: PatchScoreMap,
    geometry: SlideGeometry,
    spec: NavigationSpec,
) -> list[NavigationWindow]:
    """Globally rank every legal 16x16 patch window, then apply greedy NMS.

    The deterministic ranking is mean similarity, tissue-patch count,
    high-score-patch count, y, then x. Empty windows are never eligible.
    """

    _validate_score_map(score_map, geometry)
    if len(score_map.scores) == 0:
        return []

    patch_w, patch_h = score_map.patch_size_l0
    if patch_w <= 0 or patch_h <= 0:
        raise ValueError("patch_size_l0 must be positive")
    coords = np.asarray(score_map.coords_l0, dtype=np.int64)
    if (coords[:, 0] % patch_w).any() or (coords[:, 1] % patch_h).any():
        raise ValueError(
            "KEEP coordinates must lie on the zero-overlap patch_size_l0 lattice"
        )
    gx = coords[:, 0] // patch_w
    gy = coords[:, 1] // patch_h
    # Start from fully contained lattice cells. Expand an axis by one only when
    # SUPERVISED actually emitted a legal padded edge coordinate there; an empty
    # slide remainder must not manufacture extra candidates. The ceil limits
    # still reject coordinates beyond the only possible partial edge cell.
    full_grid_w = geometry.width_l0 // patch_w
    full_grid_h = geometry.height_l0 // patch_h
    ceil_grid_w = (geometry.width_l0 + patch_w - 1) // patch_w
    ceil_grid_h = (geometry.height_l0 + patch_h - 1) // patch_h
    if (gx >= ceil_grid_w).any() or (gy >= ceil_grid_h).any():
        raise ValueError("KEEP coordinates exceed the valid patch lattice")
    grid_w = max(full_grid_w, int(gx.max()) + 1)
    grid_h = max(full_grid_h, int(gy.max()) + 1)
    cell_ids = gy * grid_w + gx
    if len(np.unique(cell_ids)) != len(cell_ids):
        raise ValueError("KEEP coordinates contain duplicate patch-lattice cells")

    window_w, window_h = spec.window_patches
    candidate_w = grid_w - window_w + 1
    candidate_h = grid_h - window_h + 1
    if candidate_w <= 0 or candidate_h <= 0:
        return []

    score_grid = np.zeros((grid_h, grid_w), dtype=np.float64)
    presence_grid = np.zeros((grid_h, grid_w), dtype=np.int32)
    score_grid[gy, gx] = np.asarray(score_map.scores, dtype=np.float64)
    presence_grid[gy, gx] = 1

    cutoff = float(
        np.quantile(
            np.asarray(score_map.scores, dtype=np.float64),
            1.0 - spec.high_score_fraction,
        )
    )
    high_grid = np.zeros((grid_h, grid_w), dtype=np.int32)
    high_mask = np.asarray(score_map.scores) >= cutoff
    high_grid[gy[high_mask], gx[high_mask]] = 1

    sums = _window_sum(score_grid, window_h, window_w)
    counts = _window_sum(presence_grid, window_h, window_w).astype(np.int32)
    high_counts = _window_sum(high_grid, window_h, window_w).astype(np.int32)
    capacity = window_w * window_h
    minimum_count = int(math.ceil(capacity * spec.min_patch_coverage))
    eligible = counts >= minimum_count
    candidate_count = int(candidate_w * candidate_h)
    eligible_count = int(eligible.sum())
    if eligible_count == 0:
        return []

    means = np.full(sums.shape, -np.inf, dtype=np.float64)
    np.divide(sums, counts, out=means, where=counts > 0)
    ys, xs = np.nonzero(eligible)
    order = np.lexsort(
        (
            xs,
            ys,
            -high_counts[ys, xs],
            -counts[ys, xs],
            -means[ys, xs],
        )
    )

    selected: list[NavigationWindow] = []
    row_grid = np.full((grid_h, grid_w), -1, dtype=np.int64)
    row_grid[gy, gx] = np.asarray(score_map.row_ids, dtype=np.int64)
    for position in order:
        y = int(ys[position])
        x = int(xs[position])
        bbox = BBoxL0(
            float(x * patch_w),
            float(y * patch_h),
            float((x + window_w) * patch_w),
            float((y + window_h) * patch_h),
        )
        if any(_bbox_iou(bbox, kept.bbox_l0) > spec.nms_iou for kept in selected):
            continue
        local_rows = row_grid[y : y + window_h, x : x + window_w]
        local_high = high_grid[y : y + window_h, x : x + window_w].astype(bool)
        contributing = tuple(
            sorted(int(value) for value in local_rows[local_high & (local_rows >= 0)])
        )
        selected.append(
            NavigationWindow(
                rank=0,
                bbox_l0=bbox,
                score=float(means[y, x]),
                mean_similarity=float(means[y, x]),
                patch_coverage=float(counts[y, x] / capacity),
                patch_count=int(counts[y, x]),
                high_score_patch_count=int(high_counts[y, x]),
                contributing_row_ids=contributing,
                candidate_count=candidate_count,
                eligible_candidate_count=eligible_count,
            )
        )
        if len(selected) >= spec.max_views:
            break
    return [replace(item, rank=index + 1) for index, item in enumerate(selected)]
