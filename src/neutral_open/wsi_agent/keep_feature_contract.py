from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np

_KEEP_MAGNIFICATION = 20.0
_KEEP_PATCH_READ_SIZE = 256
_KEEP_CONTRACT_VERSION = "keep-runtime-contract-v2"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GEOMETRY_KEYS = (
    "name",
    "overlap",
    "patch_size",
    "patch_size_level0",
    "target_magnification",
    "level0_magnification",
    "level0_width",
    "level0_height",
)


def _python_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _require_number(attrs: Mapping[str, Any], key: str) -> float:
    if key not in attrs:
        raise ValueError(f"KEEP cache is missing required metadata: {key}")
    value = float(_python_value(attrs[key]))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"KEEP cache metadata {key} must be finite and positive")
    return value


def _require_integer(attrs: Mapping[str, Any], key: str) -> int:
    value = _require_number(attrs, key)
    rounded = round(value)
    if not math.isclose(value, rounded, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"KEEP cache metadata {key} must be an integer")
    return int(rounded)


def _require_nonnegative_integer(attrs: Mapping[str, Any], key: str) -> int:
    if key not in attrs:
        raise ValueError(f"KEEP cache is missing required metadata: {key}")
    value = float(_python_value(attrs[key]))
    rounded = round(value)
    if not math.isfinite(value) or value < 0 or not math.isclose(value, rounded, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"KEEP cache metadata {key} must be a non-negative integer")
    return int(rounded)


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid KEEP artifacts manifest: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"KEEP artifacts manifest must be a JSON object: {path}")
    if payload.get("schema_version") != _KEEP_CONTRACT_VERSION:
        raise ValueError(
            f"KEEP artifacts manifest must use {_KEEP_CONTRACT_VERSION}: {path}"
        )
    return payload


def _manifest_path(payload: Mapping[str, Any], key: str) -> Path:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"KEEP artifacts manifest is missing path: {key}")
    return Path(value).expanduser().resolve()


def _require_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def dataset_feature_contract(binding: Mapping[str, str]) -> dict[str, Any]:
    """Bind a Parquet row to the same KEEP manifest the tool will read at rollout."""
    manifest = _load_manifest(Path(binding["artifacts_path"]))
    if manifest.get("case_id") != binding["slide_id"]:
        raise ValueError("artifacts.json case_id does not match slide_id")
    for field, key in (("slide_path", "slide_path"), ("patch_features_h5", "feature_path")):
        if _manifest_path(manifest, field) != Path(binding[key]):
            raise ValueError(f"artifacts.json {field} does not match {key}")
    contract = _require_mapping(manifest.get("contract"), "artifacts.json.contract")
    features = _require_mapping(contract.get("features"), "contract.features")
    coords = _require_mapping(contract.get("coords"), "contract.coords")
    if (
        contract.get("encoder") != "keep"
        or contract.get("target_magnification") != 20
        or contract.get("patch_size") != 256
        or contract.get("patch_read_size") != 256
        or contract.get("overlap") != 0
        or features.get("dataset") != "features"
        or features.get("shape") != "[N,768]"
        or features.get("dtype") not in ("float16", "float32")
        or coords.get("dataset") != "coords"
        or coords.get("shape") != "[N,2]"
        or coords.get("dtype") != "int64"
    ):
        raise ValueError("expected aligned KEEP 20x/256 patch features and coordinates")
    h5 = _require_mapping(manifest.get("h5_sha256"), "h5_sha256")
    coordinates = _require_mapping(manifest.get("coordinate_sha256"), "coordinate_sha256")
    for key in ("patch_features_h5", "patch_h5"):
        _require_sha(h5.get(key), key)
    canonical = _require_sha(coordinates.get("canonical"), "canonical")
    if coordinates.get("feature_coords") != canonical or coordinates.get("patch_coords") != canonical:
        raise ValueError("feature and patch coordinate digests disagree")
    return {
        "version": "keep-patch-features-mag20-v2",
        "contract_version": manifest["schema_version"],
        "pooled": False,
        "encoder": contract["encoder"],
        "mag": contract["target_magnification"],
        "target_magnification": contract["target_magnification"],
        "patch_read_size": contract["patch_read_size"],
        "features": features,
        "coords": coords,
        "h5_sha256": h5,
        "coordinate_sha256": coordinates,
    }


def _canonical_coord_sha256(coords: np.ndarray) -> str:
    canonical = np.ascontiguousarray(np.asarray(coords, dtype=np.int64))
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _geometry_metadata(attrs: Mapping[str, Any], slide_id: str, label: str) -> dict[str, Any]:
    if str(_python_value(attrs.get("name"))) != slide_id:
        raise ValueError(f"{label}.name does not match slide_id")
    overlap = _require_nonnegative_integer(attrs, "overlap")
    patch_size = _require_integer(attrs, "patch_size")
    patch_size_l0 = _require_integer(attrs, "patch_size_level0")
    target_mag = _require_number(attrs, "target_magnification")
    level0_mag = _require_number(attrs, "level0_magnification")
    width = _require_integer(attrs, "level0_width")
    height = _require_integer(attrs, "level0_height")
    if overlap != 0:
        raise ValueError(f"{label} must use overlap=0")
    if patch_size != _KEEP_PATCH_READ_SIZE:
        raise ValueError(f"{label} must use patch_size=256")
    if not math.isclose(target_mag, _KEEP_MAGNIFICATION, abs_tol=1e-6):
        raise ValueError(f"{label} must use target_magnification=20")
    if not math.isclose(
        patch_size_l0 / patch_size,
        level0_mag / target_mag,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ):
        raise ValueError(f"{label} has an inconsistent 20x spatial scale")
    return {
        "name": slide_id,
        "overlap": overlap,
        "patch_size": patch_size,
        "patch_size_level0": patch_size_l0,
        "target_magnification": target_mag,
        "level0_magnification": level0_mag,
        "level0_width": width,
        "level0_height": height,
    }


def _assert_same_geometry(left: Mapping[str, Any], right: Mapping[str, Any]) -> None:
    for key in _GEOMETRY_KEYS:
        left_value, right_value = left[key], right[key]
        if isinstance(left_value, float) or isinstance(right_value, float):
            if not math.isclose(float(left_value), float(right_value), abs_tol=1e-6):
                raise ValueError(f"feature/patch geometry differs for {key}")
        elif left_value != right_value:
            raise ValueError(f"feature/patch geometry differs for {key}")


@dataclass(frozen=True)
class KeepFeatureContract:
    feature_path: Path
    manifest_path: Path
    patch_h5_path: Path
    slide_path: Path
    metadata_override: dict[str, Any]
    provenance: dict[str, Any]


def resolve_keep_feature_contract(
    *,
    feature_path: str | Path,
    slide_path: str | Path,
    artifacts_path: str | Path,
    slide_id: str,
    expected_dim: int = 768,
) -> KeepFeatureContract:
    """Validate a SUPERVISED 20x/256 per-patch KEEP cache and its coordinate contract."""

    feature = Path(feature_path).expanduser().resolve()
    slide = Path(slide_path).expanduser().resolve()
    manifest_path = Path(artifacts_path).expanduser().resolve()
    if not feature.is_file():
        raise FileNotFoundError(f"KEEP H5 does not exist: {feature}")
    if not slide.is_file():
        raise FileNotFoundError(f"WSI does not exist: {slide}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"KEEP artifacts manifest does not exist: {manifest_path}")
    if expected_dim <= 0:
        raise ValueError("expected_dim must be positive")
    if feature.stem != slide_id or slide.stem != slide_id:
        raise ValueError("slide_id must match both the WSI and KEEP H5 stems")

    manifest = _load_manifest(manifest_path)
    if manifest.get("case_id") != slide_id:
        raise ValueError("artifacts.json case_id does not match slide_id")
    declared_slide = _manifest_path(manifest, "slide_path")
    if declared_slide != slide:
        raise ValueError("artifacts.json slide_path does not match the rollout WSI")
    declared_feature = _manifest_path(manifest, "patch_features_h5")
    if not declared_feature.is_file() or not feature.samefile(declared_feature):
        raise ValueError(
            "feature_path must be the exact artifacts.json patch_features_h5; "
            "pooled slide_features_h5 and guessed paths are forbidden"
        )
    patch_h5 = _manifest_path(manifest, "patch_h5")
    if not patch_h5.is_file():
        raise FileNotFoundError(f"paired SUPERVISED patch H5 does not exist: {patch_h5}")

    source = _require_mapping(manifest.get("source"), "artifacts.json.source")
    h5_sha = _require_mapping(manifest.get("h5_sha256"), "artifacts.json.h5_sha256")
    feature_sha = _require_sha(h5_sha.get("patch_features_h5"), "h5_sha256.patch_features_h5")
    patch_sha = _require_sha(h5_sha.get("patch_h5"), "h5_sha256.patch_h5")
    if feature_sha != _require_sha(source.get("feature_sha256"), "source.feature_sha256"):
        raise ValueError("feature H5 SHA256 disagrees with source provenance")
    if patch_sha != _require_sha(source.get("patch_sha256"), "source.patch_sha256"):
        raise ValueError("patch H5 SHA256 disagrees with source provenance")
    feature_bytes = source.get("feature_bytes")
    patch_bytes = source.get("patch_bytes")
    if isinstance(feature_bytes, bool) or not isinstance(feature_bytes, int) or feature_bytes <= 0:
        raise ValueError("source.feature_bytes must be a positive integer")
    if isinstance(patch_bytes, bool) or not isinstance(patch_bytes, int) or patch_bytes <= 0:
        raise ValueError("source.patch_bytes must be a positive integer")
    if feature.stat().st_size != feature_bytes or patch_h5.stat().st_size != patch_bytes:
        raise ValueError("KEEP H5 size differs from artifacts.json provenance")

    coordinate_sha = _require_mapping(
        manifest.get("coordinate_sha256"), "artifacts.json.coordinate_sha256"
    )
    for key in ("feature_coords", "patch_coords", "canonical"):
        _require_sha(coordinate_sha.get(key), f"coordinate_sha256.{key}")

    contract = _require_mapping(manifest.get("contract"), "artifacts.json.contract")
    if (
        contract.get("encoder") != "keep"
        or contract.get("target_magnification") != 20
        or contract.get("patch_size") != 256
        or contract.get("patch_read_size") != 256
        or contract.get("overlap") != 0
    ):
        raise ValueError("artifacts.json does not declare the KEEP 20x/256 contract")

    with h5py.File(feature, "r") as feature_handle:
        if {"features", "coords"} - set(feature_handle.keys()):
            raise ValueError("KEEP feature H5 requires features and coords datasets")
        features = feature_handle["features"]
        feature_coords = feature_handle["coords"]
        if features.ndim != 2 or features.shape[1] != expected_dim:
            raise ValueError(f"per-patch KEEP features must have shape (N, {expected_dim})")
        if features.shape[0] <= 0 or feature_coords.shape != (features.shape[0], 2):
            raise ValueError("KEEP features and coords must be aligned non-empty rows")
        if features.dtype not in (np.dtype("float16"), np.dtype("float32")) or feature_coords.dtype != np.dtype("int64"):
            raise ValueError("KEEP H5 must use float16/float32 features and int64 coords")
        declared_dtype = contract.get("features", {}).get("dtype")
        if declared_dtype is not None and declared_dtype != features.dtype.name:
            raise ValueError("KEEP feature dtype differs from artifacts.json")
        feature_count = int(features.shape[0])
        feature_attrs = {
            str(key): _python_value(value) for key, value in features.attrs.items()
        }
        if str(feature_attrs.get("encoder")) != "keep":
            raise ValueError("only per-patch encoder=keep features are legal")
        if str(feature_attrs.get("name")) != slide_id:
            raise ValueError("features.attrs.name does not match slide_id")
        feature_geometry = _geometry_metadata(
            {str(key): _python_value(value) for key, value in feature_coords.attrs.items()},
            slide_id,
            "feature.coords.attrs",
        )
        feature_coords_array = np.asarray(feature_coords[:], dtype=np.int64)
        for start in range(0, feature_count, 65536):
            stop = min(start + 65536, feature_count)
            block = np.asarray(features[start:stop], dtype=np.float32)
            if not np.isfinite(block).all():
                raise ValueError("KEEP features contain NaN or Inf")
            if (np.linalg.norm(block, axis=1) <= 0).any():
                raise ValueError("KEEP features contain zero-norm rows")
        feature_coord_sha = _canonical_coord_sha256(feature_coords_array)

        with h5py.File(patch_h5, "r") as patch_handle:
            if "coords" not in patch_handle:
                raise ValueError("paired SUPERVISED patch H5 is missing coords")
            patch_coords = patch_handle["coords"]
            if patch_coords.shape != feature_coords.shape:
                raise ValueError("feature coords do not align with paired patch coords")
            if patch_coords.dtype != np.dtype("int64"):
                raise ValueError("paired patch coords must use int64")
            patch_coords_array = np.asarray(patch_coords[:], dtype=np.int64)
            if not np.array_equal(feature_coords_array, patch_coords_array):
                raise ValueError("feature coords differ from paired patch coords")
            patch_geometry = _geometry_metadata(
                {str(key): _python_value(value) for key, value in patch_coords.attrs.items()},
                slide_id,
                "patch.coords.attrs",
            )
            _assert_same_geometry(feature_geometry, patch_geometry)
            patch_coord_sha = _canonical_coord_sha256(patch_coords_array)

    if feature_coord_sha != _require_sha(
        coordinate_sha.get("feature_coords"), "coordinate_sha256.feature_coords"
    ):
        raise ValueError("feature coordinate SHA256 disagrees with artifacts.json")
    if patch_coord_sha != _require_sha(
        coordinate_sha.get("patch_coords"), "coordinate_sha256.patch_coords"
    ):
        raise ValueError("patch coordinate SHA256 disagrees with artifacts.json")
    if feature_coord_sha != patch_coord_sha or feature_coord_sha != _require_sha(
        coordinate_sha.get("canonical"), "coordinate_sha256.canonical"
    ):
        raise ValueError("canonical feature/patch coordinate SHA256 is inconsistent")

    metadata_override = {
        **feature_geometry,
        "encoder": "keep",
    }
    return KeepFeatureContract(
        feature_path=feature,
        manifest_path=manifest_path,
        patch_h5_path=patch_h5,
        slide_path=slide,
        metadata_override=metadata_override,
        provenance={
            "contract_version": _KEEP_CONTRACT_VERSION,
            "kind": "patch_features_h5",
            "features_shape": [feature_count, expected_dim],
            "coords_shape": [feature_count, 2],
            "pooled": False,
            "encoder": "keep",
            "feature_magnification": _KEEP_MAGNIFICATION,
            "feature_patch_read_size": _KEEP_PATCH_READ_SIZE,
            "coordinate_equality": "exact_rowwise",
            "h5_sha256": {
                "patch_features_h5": feature_sha,
                "patch_h5": patch_sha,
            },
            "coordinate_sha256": {
                "feature_coords": feature_coord_sha,
                "patch_coords": patch_coord_sha,
                "canonical": feature_coord_sha,
            },
            "manifest_path": str(manifest_path),
            "patch_h5_path": str(patch_h5),
        },
    )
