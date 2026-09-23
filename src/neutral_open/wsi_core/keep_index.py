from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

import h5py
import numpy as np


def _python_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _merged_attrs(handle: h5py.File) -> dict[str, Any]:
    """Merge attrs while preserving the dataset attrs used by SUPERVISED H5 files."""

    attrs = {str(key): _python_value(value) for key, value in handle.attrs.items()}
    for dataset_name in ("features", "coords"):
        dataset = handle[dataset_name]
        for key, value in dataset.attrs.items():
            attrs[str(key)] = _python_value(value)
    return attrs


def _required_number(attrs: Mapping[str, Any], key: str) -> float:
    if key not in attrs:
        raise ValueError(f"KEEP index is missing required metadata: {key}")
    value = float(attrs[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"KEEP index metadata {key} must be finite and positive")
    return value


def _integer_pixel_value(value: float, name: str) -> int:
    rounded = round(value)
    if abs(value - rounded) > 1e-6:
        raise ValueError(f"{name} must represent an integer number of level-0 pixels")
    return int(rounded)


@dataclass(frozen=True)
class KeepIndexMetadata:
    wsi_id: str
    count: int
    usable_count: int
    excluded_center_outside_count: int
    feature_dim: int
    patch_size_l0: tuple[int, int]
    patch_size_model: int
    target_magnification: float
    level0_magnification: float
    level0_size: tuple[int, int]
    encoder: str
    coord_space: str = "level0_top_left"


@dataclass(frozen=True)
class PatchScoreMap:
    wsi_id: str
    row_ids: np.ndarray
    coords_l0: np.ndarray
    scores: np.ndarray
    patch_size_l0: tuple[int, int]
    level0_size: tuple[int, int]
    source_path: Path

    def __post_init__(self) -> None:
        count = len(self.row_ids)
        if self.coords_l0.shape != (count, 2) or self.scores.shape != (count,):
            raise ValueError("score map arrays must be aligned")

    @property
    def patch_centers_l0(self) -> np.ndarray:
        offset = np.asarray(self.patch_size_l0, dtype=np.float64) / 2.0
        return self.coords_l0.astype(np.float64, copy=False) + offset

    def top_k(self, count: int) -> np.ndarray:
        if count <= 0:
            raise ValueError("top-k count must be positive")
        count = min(count, len(self.scores))
        return np.lexsort((self.coords_l0[:, 0], self.coords_l0[:, 1], -self.scores))[
            :count
        ]


@dataclass(frozen=True)
class NormalizedKeepFeatures:
    """Immutable usable KEEP rows normalized once for repeated scoring."""

    row_ids: np.ndarray
    coords_l0: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        count = len(self.row_ids)
        if self.coords_l0.shape != (count, 2):
            raise ValueError("normalized KEEP coordinates must align with row ids")
        if self.values.ndim != 2 or self.values.shape[0] != count:
            raise ValueError("normalized KEEP features must align with row ids")
        for array in (self.row_ids, self.coords_l0, self.values):
            array.setflags(write=False)

    @property
    def nbytes(self) -> int:
        return int(self.row_ids.nbytes + self.coords_l0.nbytes + self.values.nbytes)


@dataclass(frozen=True)
class H5KeepIndex:
    path: Path
    metadata: KeepIndexMetadata
    usable_row_ids: np.ndarray

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        expected_dim: int = 768,
        metadata_override: Mapping[str, Any] | None = None,
        strict: bool = True,
        validation_chunk_size: int = 8192,
    ) -> H5KeepIndex:
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"KEEP index does not exist: {path}")
        if expected_dim <= 0:
            raise ValueError("expected_dim must be positive")
        if validation_chunk_size <= 0:
            raise ValueError("validation_chunk_size must be positive")

        with h5py.File(path, "r") as handle:
            missing = {"features", "coords"} - set(handle.keys())
            if missing:
                raise ValueError(f"KEEP index is missing datasets: {sorted(missing)}")
            features = handle["features"]
            coords = handle["coords"]
            if features.ndim != 2:
                raise ValueError("features must have shape (N, D)")
            if coords.ndim != 2 or coords.shape[1] != 2:
                raise ValueError("coords must have shape (N, 2)")
            count = int(features.shape[0])
            feature_dim = int(features.shape[1])
            if features.shape[0] != coords.shape[0]:
                raise ValueError(
                    f"feature/coordinate length mismatch: {features.shape[0]} != {coords.shape[0]}"
                )
            if features.shape[0] == 0:
                raise ValueError("KEEP index must contain at least one patch")
            if features.shape[1] != expected_dim:
                raise ValueError(
                    f"unexpected KEEP feature dimension: {features.shape[1]} != {expected_dim}"
                )
            if features.dtype.kind not in {"f"}:
                raise ValueError("features must use a floating-point dtype")
            if coords.dtype.kind not in {"i", "u"}:
                raise ValueError("coords must use an integer dtype")

            attrs = _merged_attrs(handle)
            if metadata_override:
                attrs.update(
                    {
                        str(key): _python_value(value)
                        for key, value in metadata_override.items()
                    }
                )
            patch_size_l0 = _integer_pixel_value(
                _required_number(attrs, "patch_size_level0"),
                "patch_size_level0",
            )
            patch_size_model = _integer_pixel_value(
                _required_number(attrs, "patch_size"),
                "patch_size",
            )
            target_magnification = _required_number(attrs, "target_magnification")
            level0_magnification = _required_number(attrs, "level0_magnification")
            level0_width = _integer_pixel_value(
                _required_number(attrs, "level0_width"),
                "level0_width",
            )
            level0_height = _integer_pixel_value(
                _required_number(attrs, "level0_height"),
                "level0_height",
            )
            wsi_id = str(attrs.get("name") or path.stem)
            encoder = str(attrs.get("encoder") or "keep")

            coords_array = np.asarray(coords[:], dtype=np.int64)
            if not np.isfinite(coords_array).all():
                raise ValueError("coords contain non-finite values")
            if (coords_array < 0).any():
                raise ValueError("coords contain negative level-0 positions")
            # SUPERVISED may retain right/bottom edge patches whose full footprint
            # extends beyond the slide and is padded during image extraction. Such
            # patches are valid only while their center remains within level-0.
            # For integer top-left coordinates, the doubled-center contract
            # ``2 * coord + patch_size < 2 * slide_size`` avoids floating point
            # and enforces the half-open center domain [0, width) x [0, height).
            # Equality is outside: a center on the right/bottom boundary is not a
            # point inside the slide.
            center_inside = (
                2 * coords_array[:, 0] + patch_size_l0 < 2 * level0_width
            ) & (2 * coords_array[:, 1] + patch_size_l0 < 2 * level0_height)
            usable_row_ids = np.flatnonzero(center_inside).astype(np.int64, copy=False)
            if len(usable_row_ids) == 0:
                raise ValueError(
                    "all KEEP patch centers fall outside level-0 slide bounds"
                )
            usable_coords = coords_array[usable_row_ids]
            if strict and len(np.unique(usable_coords, axis=0)) != len(usable_coords):
                raise ValueError("coords contain duplicate level-0 positions")

            if strict:
                for start in range(0, features.shape[0], validation_chunk_size):
                    block = np.asarray(
                        features[start : start + validation_chunk_size],
                        dtype=np.float32,
                    )
                    left = int(np.searchsorted(usable_row_ids, start))
                    right = int(np.searchsorted(usable_row_ids, start + len(block)))
                    block = block[usable_row_ids[left:right] - start]
                    if len(block) == 0:
                        continue
                    if not np.isfinite(block).all():
                        raise ValueError("features contain NaN or Inf")
                    if (np.linalg.norm(block, axis=1) <= 0).any():
                        raise ValueError("features contain zero-norm rows")

        metadata = KeepIndexMetadata(
            wsi_id=wsi_id,
            count=count,
            usable_count=len(usable_row_ids),
            excluded_center_outside_count=count - len(usable_row_ids),
            feature_dim=feature_dim,
            patch_size_l0=(patch_size_l0, patch_size_l0),
            patch_size_model=patch_size_model,
            target_magnification=target_magnification,
            level0_magnification=level0_magnification,
            level0_size=(level0_width, level0_height),
            encoder=encoder,
        )
        return cls(
            path=path.resolve(),
            metadata=metadata,
            usable_row_ids=usable_row_ids,
        )

    def load_coords(self) -> np.ndarray:
        with h5py.File(self.path, "r") as handle:
            return np.asarray(handle["coords"][:], dtype=np.int64)

    def iter_feature_chunks(
        self,
        *,
        chunk_size: int = 8192,
    ) -> Iterator[tuple[int, np.ndarray]]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        with h5py.File(self.path, "r") as handle:
            dataset = handle["features"]
            for start in range(0, len(dataset), chunk_size):
                yield (
                    start,
                    np.asarray(dataset[start : start + chunk_size], dtype=np.float32),
                )

    def score_cosine(
        self,
        query_embedding: np.ndarray,
        *,
        chunk_size: int = 8192,
    ) -> PatchScoreMap:
        return self.score_cosine_batch(
            np.asarray(query_embedding, dtype=np.float32),
            chunk_size=chunk_size,
        )[0]

    def prepare_normalized_features(
        self,
        *,
        chunk_size: int = 8192,
    ) -> NormalizedKeepFeatures:
        """Read and normalize usable feature rows once for bounded external caching."""

        values = np.empty(
            (self.metadata.usable_count, self.metadata.feature_dim),
            dtype=np.float32,
        )
        for start, block in self.iter_feature_chunks(chunk_size=chunk_size):
            left = int(np.searchsorted(self.usable_row_ids, start))
            right = int(np.searchsorted(self.usable_row_ids, start + len(block)))
            if left == right:
                continue
            selected = block[self.usable_row_ids[left:right] - start]
            norms = np.linalg.norm(selected, axis=1)
            if (norms <= 0).any() or not np.isfinite(norms).all():
                raise ValueError(f"invalid feature norm in rows starting at {start}")
            values[left:right] = selected / norms[:, None]
        return NormalizedKeepFeatures(
            row_ids=self.usable_row_ids.copy(),
            coords_l0=self.load_coords()[self.usable_row_ids],
            values=values,
        )

    def score_cosine_batch(
        self,
        query_embeddings: np.ndarray,
        *,
        normalized_features: NormalizedKeepFeatures | None = None,
        chunk_size: int = 8192,
    ) -> list[PatchScoreMap]:
        """Score queries with one feature scan or one cached matrix multiply."""

        queries = np.asarray(query_embeddings, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        if queries.ndim != 2 or queries.shape[1] != self.metadata.feature_dim:
            raise ValueError(
                "query embeddings must have shape "
                f"(Q, {self.metadata.feature_dim})"
            )
        if len(queries) == 0:
            raise ValueError("at least one query embedding is required")
        if not np.isfinite(queries).all():
            raise ValueError("query embeddings contain NaN or Inf")
        query_norms = np.linalg.norm(queries, axis=1)
        if (query_norms <= 0).any() or not np.isfinite(query_norms).all():
            raise ValueError("query embeddings contain a zero norm")
        queries = queries / query_norms[:, None]

        if normalized_features is not None:
            if normalized_features.values.shape != (
                self.metadata.usable_count,
                self.metadata.feature_dim,
            ):
                raise ValueError("cached normalized KEEP feature shape is incompatible")
            if not np.array_equal(normalized_features.row_ids, self.usable_row_ids):
                raise ValueError("cached normalized KEEP row ids are incompatible")
            scores = (normalized_features.values @ queries.T).T
            coords_l0 = normalized_features.coords_l0
        else:
            scores = np.empty(
                (len(queries), self.metadata.usable_count), dtype=np.float32
            )
            for start, block in self.iter_feature_chunks(chunk_size=chunk_size):
                left = int(np.searchsorted(self.usable_row_ids, start))
                right = int(np.searchsorted(self.usable_row_ids, start + len(block)))
                if left == right:
                    continue
                selected = block[self.usable_row_ids[left:right] - start]
                norms = np.linalg.norm(selected, axis=1)
                if (norms <= 0).any() or not np.isfinite(norms).all():
                    raise ValueError(f"invalid feature norm in rows starting at {start}")
                normalized = selected / norms[:, None]
                scores[:, left:right] = (normalized @ queries.T).T
            coords_l0 = self.load_coords()[self.usable_row_ids]

        return [
            PatchScoreMap(
                wsi_id=self.metadata.wsi_id,
                row_ids=self.usable_row_ids.copy(),
                coords_l0=coords_l0.copy(),
                scores=query_scores.copy(),
                patch_size_l0=self.metadata.patch_size_l0,
                level0_size=self.metadata.level0_size,
                source_path=self.path,
            )
            for query_scores in scores
        ]
