from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .contracts import BBoxL0, Resolution, SlideGeometry, ViewRequest
from .keep_index import PatchScoreMap


@dataclass(frozen=True)
class NavigationSpec:
    """Deterministic high-magnification score-to-overview aggregation policy."""

    resolution: Resolution
    output_size: tuple[int, int] = (1024, 1024)
    top_fraction: float = 0.05
    max_candidate_patches: int = 512
    topk_mean_k: int = 8
    mean_similarity_weight: float = 1.0
    topk_mean_weight: float = 0.0
    density_weight: float = 0.0
    min_window_patches: int = 1
    min_high_score_patches: int = 2
    max_views: int = 5
    nms_iou: float = 0.25

    def __post_init__(self) -> None:
        if len(self.output_size) != 2 or min(self.output_size) <= 0:
            raise ValueError("output_size must contain two positive integers")
        if not 0.0 < self.top_fraction <= 1.0:
            raise ValueError("top_fraction must be within (0, 1]")
        if self.max_candidate_patches <= 0:
            raise ValueError("max_candidate_patches must be positive")
        if self.topk_mean_k <= 0:
            raise ValueError("topk_mean_k must be positive")
        if min(
            self.mean_similarity_weight,
            self.topk_mean_weight,
            self.density_weight,
        ) < 0:
            raise ValueError("aggregation weights must be non-negative")
        if self.mean_similarity_weight + self.topk_mean_weight + self.density_weight <= 0:
            raise ValueError("at least one aggregation weight must be positive")
        if self.min_window_patches <= 0:
            raise ValueError("min_window_patches must be positive")
        if self.min_high_score_patches <= 0:
            raise ValueError("min_high_score_patches must be positive")
        if self.max_views <= 0:
            raise ValueError("max_views must be positive")
        if not 0.0 <= self.nms_iou < 1.0:
            raise ValueError("nms_iou must be within [0, 1)")


@dataclass(frozen=True)
class NavigationWindow:
    rank: int
    bbox_l0: BBoxL0
    score: float
    mean_similarity: float
    topk_mean: float
    normalized_density: float
    patch_coverage: float
    patch_count: int
    high_score_patch_count: int
    contributing_row_ids: tuple[int, ...]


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


@dataclass(frozen=True)
class _PatchGrid:
    """Compact index for sparse patches sampled from a regular WSI grid."""

    centers_x: np.ndarray
    centers_y: np.ndarray
    patch_indices: np.ndarray

    @classmethod
    def build(cls, centers: np.ndarray) -> _PatchGrid | None:
        centers_x = np.unique(centers[:, 0])
        centers_y = np.unique(centers[:, 1])
        grid_cells = int(len(centers_x)) * int(len(centers_y))
        if grid_cells > 2_000_000:
            return None
        x_indices = np.searchsorted(centers_x, centers[:, 0])
        y_indices = np.searchsorted(centers_y, centers[:, 1])
        cell_ids = y_indices * len(centers_x) + x_indices
        if len(np.unique(cell_ids)) != len(centers):
            return None
        grid = np.full((len(centers_y), len(centers_x)), -1, dtype=np.int64)
        grid[y_indices, x_indices] = np.arange(len(centers), dtype=np.int64)
        return cls(centers_x, centers_y, grid)

    def indices_in(self, bbox: BBoxL0) -> np.ndarray:
        x0 = int(np.searchsorted(self.centers_x, bbox.x0, side="left"))
        x1 = int(np.searchsorted(self.centers_x, bbox.x1, side="left"))
        y0 = int(np.searchsorted(self.centers_y, bbox.y0, side="left"))
        y1 = int(np.searchsorted(self.centers_y, bbox.y1, side="left"))
        values = self.patch_indices[y0:y1, x0:x1].reshape(-1)
        return values[values >= 0]


def _indices_in_bbox(centers: np.ndarray, bbox: BBoxL0) -> np.ndarray:
    inside = (
        (centers[:, 0] >= bbox.x0)
        & (centers[:, 0] < bbox.x1)
        & (centers[:, 1] >= bbox.y0)
        & (centers[:, 1] < bbox.y1)
    )
    return np.flatnonzero(inside)


def aggregate_navigation_windows(
    score_map: PatchScoreMap,
    geometry: SlideGeometry,
    spec: NavigationSpec,
) -> list[NavigationWindow]:
    """Aggregate sparse 20x KEEP patch scores into diverse overview windows.

    Candidate centers come from the globally high-scoring patch set. Every
    candidate uses one fixed physical FOV derived from the requested resolution.
    The density term is normalized by theoretical non-overlapping patch capacity,
    so slide size and sparse H5 row order do not affect the result.
    """

    _validate_score_map(score_map, geometry)
    count = len(score_map.scores)
    if count == 0:
        return []

    eligible_count = min(
        spec.max_candidate_patches,
        max(spec.min_high_score_patches, int(math.ceil(count * spec.top_fraction))),
        count,
    )
    eligible_indices = score_map.top_k(eligible_count)
    eligible_mask = np.zeros(count, dtype=bool)
    eligible_mask[eligible_indices] = True
    centers = score_map.patch_centers_l0
    patch_grid = _PatchGrid.build(centers)
    patch_width, patch_height = score_map.patch_size_l0

    candidates: list[NavigationWindow] = []
    seen_boxes: set[tuple[float, float, float, float]] = set()
    for patch_index in eligible_indices:
        request = ViewRequest.from_resolution(
            geometry=geometry,
            center_l0=(float(centers[patch_index, 0]), float(centers[patch_index, 1])),
            output_size=spec.output_size,
            resolution=spec.resolution,
            fit_to_slide=True,
        )
        bbox = request.bbox_l0
        key = tuple(round(value, 6) for value in bbox.as_tuple())
        if key in seen_boxes:
            continue
        seen_boxes.add(key)

        patch_indices = (
            patch_grid.indices_in(bbox)
            if patch_grid is not None
            else _indices_in_bbox(centers, bbox)
        )
        high_indices = patch_indices[eligible_mask[patch_indices]]
        if len(patch_indices) < spec.min_window_patches:
            continue
        if len(high_indices) < spec.min_high_score_patches:
            continue

        local_scores = score_map.scores[patch_indices]
        topk_count = min(spec.topk_mean_k, len(local_scores))
        local_coords = score_map.coords_l0[patch_indices]
        topk_positions = np.lexsort(
            (local_coords[:, 0], local_coords[:, 1], -local_scores)
        )[:topk_count]
        mean_similarity = float(local_scores.mean())
        topk_mean = float(local_scores[topk_positions].mean())
        covered_bbox = bbox.intersection(geometry.bounds)
        assert covered_bbox is not None
        theoretical_capacity = max(
            1.0,
            (covered_bbox.width / patch_width) * (covered_bbox.height / patch_height),
        )
        patch_coverage = min(1.0, len(patch_indices) / theoretical_capacity)
        normalized_density = min(1.0, len(high_indices) / theoretical_capacity)
        score = (
            spec.mean_similarity_weight * mean_similarity
            + spec.topk_mean_weight * topk_mean
            + spec.density_weight * normalized_density
        )
        contributing = tuple(
            int(value)
            for value in sorted(score_map.row_ids[high_indices].tolist())
        )
        candidates.append(
            NavigationWindow(
                rank=0,
                bbox_l0=bbox,
                score=score,
                mean_similarity=mean_similarity,
                topk_mean=topk_mean,
                normalized_density=normalized_density,
                patch_coverage=patch_coverage,
                patch_count=int(len(patch_indices)),
                high_score_patch_count=int(len(high_indices)),
                contributing_row_ids=contributing,
            )
        )

    candidates.sort(
        key=lambda item: (
            -item.score,
            -item.mean_similarity,
            -item.patch_coverage,
            -item.normalized_density,
            -item.high_score_patch_count,
            item.bbox_l0.y0,
            item.bbox_l0.x0,
        )
    )
    selected: list[NavigationWindow] = []
    for candidate in candidates:
        if any(_bbox_iou(candidate.bbox_l0, kept.bbox_l0) > spec.nms_iou for kept in selected):
            continue
        selected.append(replace(candidate, rank=len(selected) + 1))
        if len(selected) >= spec.max_views:
            break
    return selected
