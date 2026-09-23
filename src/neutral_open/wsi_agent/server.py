from __future__ import annotations

import contextlib
import io
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from neutral_open.wsi_core import (
    BBoxL0,
    H5KeepIndex,
    NavigationSpec,
    PatchScoreMap,
    SlideGeometry,
    ViewRequest,
    ViewTransform,
    aggregate_navigation_windows,
    fit_bbox_within,
    map_normalized_bbox,
    render_view,
    slide_geometry_from_openslide,
)

from .contracts import (
    ArtifactRef,
    CropPolicy,
    ToolServerError,
    error_observation,
    normalize_keywords,
    success_observation,
    validate_thumbnail_bbox,
)
from .keep_feature_contract import KeepFeatureContract, resolve_keep_feature_contract
from .keep_scoring import (
    KeepFeatureContractCache,
    KeepIndexCache,
    KeepScoringBatcher,
)
from .keep_text import KeepTextEncoder, fuse_keyword_embeddings
from .registry import LostLeaseError, SQLiteRegistry
from .resources import (
    LocalH5Cache,
    SlideHandlePool,
    TextEmbeddingBatcher,
    ensure_local_runtime,
)
from .tool_catalog import model_tool_schemas, validate_tool_arguments

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _require_safe_id(value: str, name: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise ValueError(
            f"{name} must match {_SAFE_ID.pattern}; path separators are not allowed"
        )
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_fingerprint(path: Path) -> str:
    stat = path.stat()
    raw = f"{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}".encode()
    return hashlib.sha256(raw).hexdigest()


def _default_slide_opener(path: Path) -> Any:
    import openslide

    return openslide.OpenSlide(str(path))


@dataclass(frozen=True)
class _ViewRecord:
    view_id: str
    navigation_id: str
    rank: int
    transform: ViewTransform
    artifact: ArtifactRef
    ranking: dict[str, float | int]


@dataclass
class _SessionState:
    session_id: str
    slide_id: str
    slide_path: Path
    source_feature_path: Path
    feature_path: Path
    artifact_dir: Path
    artifacts_manifest_path: Path
    slide_pool: SlideHandlePool
    geometry: SlideGeometry
    index: H5KeepIndex
    feature_source_fingerprint: str
    feature_cache_key: str
    scale_contract: dict[str, Any]
    views: dict[str, _ViewRecord] = field(default_factory=dict)
    closed: bool = False
    closing: bool = False
    active_operations: int = 0
    condition: threading.Condition = field(
        default_factory=lambda: threading.Condition(threading.RLock())
    )
    views_lock: threading.RLock = field(default_factory=threading.RLock)


@dataclass(frozen=True)
class _EncodedRender:
    """Immutable pixels shared across sessions for one exact render contract."""

    png_bytes: bytes
    sha256: str
    width: int
    height: int
    transform: ViewTransform
    metadata: dict[str, Any]
    leader_timing_seconds: dict[str, float]


class _ConcurrentRenderCache:
    """Bounded immutable render LRU with in-flight request coalescing.

    Artifact paths are session scoped, so only decoded/encoded immutable pixels
    are shared; every caller still gets its own durable artifact directory.
    """

    def __init__(self, *, max_entries: int, max_bytes: int) -> None:
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError("render cache bounds must be positive")
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[str, _EncodedRender] = OrderedDict()
        self._inflight: dict[str, Future[_EncodedRender]] = {}
        self._bytes = 0
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._loads = 0

    def request(
        self,
        key: str,
        start_loader: Callable[[Future[_EncodedRender]], None],
    ) -> tuple[Future[_EncodedRender], str]:
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                future: Future[_EncodedRender] = Future()
                future.set_result(cached)
                return future, "hit"
            existing = self._inflight.get(key)
            if existing is not None:
                self._coalesced += 1
                return existing, "coalesced"
            future = Future()
            self._inflight[key] = future
            self._misses += 1
        try:
            start_loader(future)
        except BaseException as exc:
            self.fail(key, future, exc)
        return future, "miss"

    def complete(
        self, key: str, future: Future[_EncodedRender], value: _EncodedRender
    ) -> None:
        with self._lock:
            if self._inflight.get(key) is not future:
                return
            self._inflight.pop(key, None)
            size = len(value.png_bytes)
            if size <= self.max_bytes:
                self._entries[key] = value
                self._bytes += size
                while len(self._entries) > self.max_entries or self._bytes > self.max_bytes:
                    _, evicted = self._entries.popitem(last=False)
                    self._bytes -= len(evicted.png_bytes)
            self._loads += 1
        future.set_result(value)

    def fail(
        self, key: str, future: Future[_EncodedRender], exc: BaseException
    ) -> None:
        with self._lock:
            if self._inflight.get(key) is future:
                self._inflight.pop(key, None)
        if not future.done():
            future.set_exception(exc)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._bytes,
                "inflight": len(self._inflight),
                "hits": self._hits,
                "misses": self._misses,
                "coalesced": self._coalesced,
                "loads": self._loads,
            }



class WsiToolServer:
    """Canonical backend shared by future LangChain and verl adapters.

    The model-visible operations are ``navigate_with_keep`` and ``crop_view``.
    Slide paths, H5 paths, OpenSlide handles, and view transforms stay in the
    session and are never model-provided arguments.
    """
    def __init__(
        self,
        *,
        feature_root: str | Path,
        artifact_root: str | Path,
        text_encoder: KeepTextEncoder,
        slide_opener: Callable[[Path], Any] | None = None,
        crop_policy: CropPolicy | None = None,
        expected_feature_dim: int = 768,
        registry_path: str | Path | None = None,
        call_lease_seconds: float = 600.0,
        call_wait_timeout: float = 600.0,
        slide_pool_size: int = 4,
        keep_index_cache_entries: int = 16,
        keep_feature_cache_entries: int = 8,
        keep_feature_cache_max_bytes: int = 4 * 1024**3,
        keep_scoring_max_batch_queries: int = 32,
        keep_scoring_max_wait_ms: float = 8.0,
        keep_scoring_workers: int = 4,
        openslide_workers: int = 32,
        image_encode_workers: int = 8,
        artifact_write_workers: int = 8,
        navigation_render_parallelism: int = 4,
        render_cache_entries: int = 64,
        render_cache_max_bytes: int = 512 * 1024**2,
        require_local_runtime: bool = True,
    ) -> None:
        self.feature_root = Path(feature_root).expanduser().resolve()
        self.artifact_root = Path(artifact_root).expanduser().resolve()
        self.text_encoder = text_encoder
        self.slide_opener = slide_opener or _default_slide_opener
        self.crop_policy = crop_policy or CropPolicy()
        self.expected_feature_dim = int(expected_feature_dim)
        if self.expected_feature_dim <= 0:
            raise ValueError("expected_feature_dim must be positive")
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        if require_local_runtime:
            ensure_local_runtime(self.artifact_root)
        self.call_lease_seconds = float(call_lease_seconds)
        self.call_wait_timeout = float(call_wait_timeout)
        self.slide_pool_size = int(slide_pool_size)
        if not all(
            math.isfinite(value)
            for value in (self.call_lease_seconds, self.call_wait_timeout)
        ):
            raise ValueError("call lease and wait timeout must be finite")
        if min(self.call_lease_seconds, self.call_wait_timeout) <= 0:
            raise ValueError("call lease and wait timeout must be positive")
        if self.slide_pool_size <= 0:
            raise ValueError("slide_pool_size must be positive")
        self.openslide_workers = int(openslide_workers)
        self.image_encode_workers = int(image_encode_workers)
        self.artifact_write_workers = int(artifact_write_workers)
        self.navigation_render_parallelism = int(navigation_render_parallelism)
        if min(
            self.openslide_workers,
            self.image_encode_workers,
            self.artifact_write_workers,
            self.navigation_render_parallelism,
        ) <= 0:
            raise ValueError("WSI render executor bounds must be positive")
        if self.navigation_render_parallelism > self.slide_pool_size:
            raise ValueError(
                "navigation_render_parallelism cannot exceed slide_pool_size"
            )
        db_path = (
            Path(registry_path).expanduser().resolve()
            if registry_path is not None
            else self.artifact_root / "registry.sqlite3"
        )
        if require_local_runtime:
            ensure_local_runtime(db_path.parent)
        self.registry = SQLiteRegistry(db_path)
        self.h5_cache = LocalH5Cache(self.artifact_root / "cache" / "keep_h5")
        self.text_batcher = TextEmbeddingBatcher(text_encoder)
        self._sessions: dict[str, _SessionState] = {}
        self.keep_feature_contract_cache = KeepFeatureContractCache(
            max_entries=keep_index_cache_entries
        )
        self.keep_index_cache = KeepIndexCache(
            max_entries=keep_index_cache_entries
        )
        self.keep_scoring_batcher = KeepScoringBatcher(
            feature_cache_entries=keep_feature_cache_entries,
            feature_cache_max_bytes=keep_feature_cache_max_bytes,
            max_batch_queries=keep_scoring_max_batch_queries,
            max_wait_ms=keep_scoring_max_wait_ms,
            workers=keep_scoring_workers,
        )
        self._lock = threading.RLock()
        self._call_context = threading.local()
        self._openslide_executor = ThreadPoolExecutor(
            max_workers=self.openslide_workers,
            thread_name_prefix="wsi-openslide",
        )
        self._image_encode_executor = ThreadPoolExecutor(
            max_workers=self.image_encode_workers,
            thread_name_prefix="wsi-image-encode",
        )
        self._artifact_write_executor = ThreadPoolExecutor(
            max_workers=self.artifact_write_workers,
            thread_name_prefix="wsi-artifact-write",
        )
        self._render_cache = _ConcurrentRenderCache(
            max_entries=render_cache_entries,
            max_bytes=render_cache_max_bytes,
        )

    def _new_call_id(self, prefix: str, requested: str | None) -> str:
        if requested is not None:
            return _require_safe_id(requested, "call_id")
        return f"{prefix}_{uuid.uuid4().hex}"
    def _record_tool_timing(self, name: str, seconds: float) -> None:
        timings = getattr(self._call_context, "timing_seconds", None)
        if isinstance(timings, dict) and math.isfinite(seconds) and seconds >= 0:
            timings[name] = float(timings.get(name, 0.0)) + float(seconds)

    def _record_tool_counter(self, name: str) -> None:
        counters = getattr(self._call_context, "render_cache", None)
        if isinstance(counters, dict):
            counters[name] = int(counters.get(name, 0)) + 1

    def _tool_telemetry_metadata(self) -> dict[str, Any]:
        timings = getattr(self._call_context, "timing_seconds", {})
        counters = getattr(self._call_context, "render_cache", {})
        return {
            "tool_timing_seconds": {
                str(name): float(value) for name, value in dict(timings).items()
            },
            "render_cache": {
                str(name): int(value) for name, value in dict(counters).items()
            },
        }

    @staticmethod
    def _render_cache_key(state: _SessionState, request: ViewRequest) -> str:
        payload = {
            "contract": "openslide_rgb_bicubic_png6_v1",
            "slide_fingerprint": state.geometry.source_fingerprint,
            "bbox_l0": [format(value, ".17g") for value in request.bbox_l0.as_tuple()],
            "output_size": list(request.output_size),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _encode_png(image: Any) -> bytes:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=False, compress_level=6)
        return buffer.getvalue()

    def _start_cached_render(
        self,
        *,
        state: _SessionState,
        request: ViewRequest,
    ) -> tuple[Future[_EncodedRender], str, float]:
        key = self._render_cache_key(state, request)
        requested_at = time.monotonic()

        def start_loader(result_future: Future[_EncodedRender]) -> None:
            openslide_submitted_at = time.monotonic()

            def read() -> tuple[Any, dict[str, float]]:
                started_at = time.monotonic()
                try:
                    with state.slide_pool.borrow() as slide:
                        rendered = render_view(slide, request, geometry=state.geometry)
                except Exception as exc:
                    raise ToolServerError(
                        "openslide_read_failed",
                        f"failed to render WSI view: {type(exc).__name__}: {exc}",
                        retryable=True,
                    ) from exc
                return rendered, {
                    "openslide_queue_wait": started_at - openslide_submitted_at,
                    "openslide_read": time.monotonic() - started_at,
                }

            def on_read_done(read_future: Future[tuple[Any, dict[str, float]]]) -> None:
                try:
                    rendered, timings = read_future.result()
                    encode_submitted_at = time.monotonic()

                    def encode() -> tuple[bytes, dict[str, float]]:
                        started_at = time.monotonic()
                        try:
                            payload = self._encode_png(rendered.image)
                        except Exception as exc:
                            raise ToolServerError(
                                "image_encode_failed",
                                f"failed to encode WSI PNG: {type(exc).__name__}: {exc}",
                            ) from exc
                        return payload, {
                            "image_encode_queue_wait": started_at - encode_submitted_at,
                            "image_encode": time.monotonic() - started_at,
                        }

                    def on_encode_done(
                        encode_future: Future[tuple[bytes, dict[str, float]]]
                    ) -> None:
                        try:
                            png_bytes, encode_timing = encode_future.result()
                            all_timing = {**timings}
                            all_timing.update(encode_timing)
                            value = _EncodedRender(
                                png_bytes=png_bytes,
                                sha256=hashlib.sha256(png_bytes).hexdigest(),
                                width=int(rendered.image.size[0]),
                                height=int(rendered.image.size[1]),
                                transform=rendered.transform,
                                metadata=rendered.metadata(),
                                leader_timing_seconds=all_timing,
                            )
                            self._render_cache.complete(key, result_future, value)
                        except BaseException as exc:
                            self._render_cache.fail(key, result_future, exc)

                    self._image_encode_executor.submit(encode).add_done_callback(on_encode_done)
                except BaseException as exc:
                    self._render_cache.fail(key, result_future, exc)

            self._openslide_executor.submit(read).add_done_callback(on_read_done)

        future, cache_state = self._render_cache.request(key, start_loader)
        return future, cache_state, requested_at

    def _resolve_cached_render(
        self,
        future: Future[_EncodedRender],
        cache_state: str,
        requested_at: float,
    ) -> _EncodedRender:
        value = future.result()
        elapsed = time.monotonic() - requested_at
        if cache_state == "miss":
            for name, seconds in value.leader_timing_seconds.items():
                self._record_tool_timing(name, seconds)
            self._record_tool_counter("misses")
        elif cache_state == "coalesced":
            self._record_tool_timing("render_coalesce_wait", elapsed)
            self._record_tool_counter("coalesced")
        else:
            self._record_tool_counter("hits")
        return value

    @staticmethod
    def _write_png_bytes(
        path: Path,
        rendered: _EncodedRender,
        *,
        view_id: str,
    ) -> ArtifactRef:
        path = path.resolve()
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            with temporary.open("wb") as handle:
                handle.write(rendered.png_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            WsiToolServer._fsync_file(path)
        finally:
            temporary.unlink(missing_ok=True)
        return ArtifactRef(
            path=path,
            sha256=rendered.sha256,
            media_type="image/png",
            width=rendered.width,
            height=rendered.height,
            view_id=view_id,
        )

    def _submit_cached_image(
        self, path: Path, rendered: _EncodedRender, *, view_id: str
    ) -> Future[tuple[ArtifactRef, dict[str, float]]]:
        submitted_at = time.monotonic()

        def write() -> tuple[ArtifactRef, dict[str, float]]:
            started_at = time.monotonic()
            artifact = self._write_png_bytes(path, rendered, view_id=view_id)
            return artifact, {
                "artifact_queue_wait": started_at - submitted_at,
                "artifact_write": time.monotonic() - started_at,
            }

        return self._artifact_write_executor.submit(write)

    def _resolve_cached_image(
        self, future: Future[tuple[ArtifactRef, dict[str, float]]]
    ) -> ArtifactRef:
        artifact, timings = future.result()
        for name, seconds in timings.items():
            self._record_tool_timing(name, seconds)
        return artifact

    def _write_cached_image(
        self, path: Path, rendered: _EncodedRender, *, view_id: str
    ) -> ArtifactRef:
        return self._resolve_cached_image(
            self._submit_cached_image(path, rendered, view_id=view_id)
        )


    @staticmethod
    def model_tool_schemas() -> list[dict[str, Any]]:
        return model_tool_schemas()

    def resolve_session_artifact(
        self,
        session_id: str,
        artifact_uri: str | Path,
        *,
        expected_sha256: str,
    ) -> Path:
        """Resolve and verify one artifact without crossing its session boundary."""
        state = self._session(session_id)
        session_root = state.artifact_dir.resolve()
        path = Path(artifact_uri).expanduser().resolve()
        try:
            path.relative_to(session_root)
        except ValueError as exc:
            raise ToolServerError(
                "artifact_outside_session",
                f"artifact does not belong to session {session_id}: {path}",
            ) from exc
        if not path.is_file() or _sha256(path) != expected_sha256:
            raise ToolServerError(
                "artifact_corrupt", f"artifact is missing or corrupt: {path}"
            )
        return path

    def invoke_model_tool(
        self,
        *,
        session_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        call_id: str | None = None,
    ) -> dict[str, Any]:
        """Dispatch one canonical model action without exposing session paths."""

        try:
            resolved_call_id = self._new_call_id("tool", call_id)
        except ValueError as exc:
            return error_observation(
                tool_name if isinstance(tool_name, str) else "unknown_tool",
                "invalid_call_id",
                ToolServerError("invalid_call_id", str(exc)),
            )
        visible_name = tool_name if isinstance(tool_name, str) else "unknown_tool"
        if not isinstance(arguments, dict):
            return error_observation(
                visible_name,
                resolved_call_id,
                ToolServerError(
                    "invalid_arguments", "tool arguments must be an object"
                ),
            )
        if tool_name in {"navigate_with_keep", "crop_view"}:
            try:
                validated = validate_tool_arguments(tool_name, arguments)
            except ValueError as exc:
                return error_observation(
                    visible_name,
                    resolved_call_id,
                    ToolServerError("invalid_arguments", str(exc)),
                )
            if tool_name == "navigate_with_keep":
                return self.navigate_with_keep(
                    session_id=session_id,
                    keywords=validated["keywords"],
                    max_views=validated["max_views"],
                    call_id=resolved_call_id,
                )
            return self.crop_view(
                session_id=session_id,
                view_id=validated["view_id"],
                bbox_2d=validated["bbox_2d"],
                call_id=resolved_call_id,
            )
        return error_observation(
            visible_name,
            resolved_call_id,
            ToolServerError("unknown_tool", f"unknown model tool: {visible_name}"),
        )

    def _call_paths(
        self,
        state: _SessionState,
        call_id: str,
    ) -> tuple[Path, Path]:
        call_dir = state.artifact_dir / call_id
        lease_token = getattr(self._call_context, "lease_token", uuid.uuid4().hex)
        staging_dir = state.artifact_dir / f".{call_id}.{lease_token}.staging"
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        return call_dir, staging_dir

    @staticmethod
    def _fsync_file(path: Path) -> None:
        with path.open("rb") as handle:
            os.fsync(handle.fileno())

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        directory_fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    @staticmethod
    def _publish_directory(staging_dir: Path, call_dir: Path) -> None:
        WsiToolServer._fsync_directory(staging_dir)
        os.rename(staging_dir, call_dir)
        WsiToolServer._fsync_directory(call_dir.parent)

    @staticmethod
    def _artifact_payloads(observation: dict[str, Any]) -> list[dict[str, Any]]:
        payloads: dict[str, dict[str, Any]] = {}
        for artifact in observation.get("images", []):
            if isinstance(artifact, dict) and "artifact_uri" in artifact:
                payloads[str(artifact["artifact_uri"])] = artifact
        data = observation.get("data")
        if isinstance(data, dict):
            for key in ("heatmap", "image"):
                artifact = data.get(key)
                if isinstance(artifact, dict) and "artifact_uri" in artifact:
                    payloads[str(artifact["artifact_uri"])] = artifact
            for view in data.get("views", []):
                if isinstance(view, dict):
                    artifact = view.get("image")
                    if isinstance(artifact, dict) and "artifact_uri" in artifact:
                        payloads[str(artifact["artifact_uri"])] = artifact
        return list(payloads.values())

    def _load_published_observation(
        self,
        *,
        state: _SessionState,
        call_id: str,
        tool_name: str,
        request_hash: str,
    ) -> dict[str, Any] | None:
        call_dir = (state.artifact_dir / call_id).resolve()
        if not call_dir.is_dir():
            return None
        try:
            commit = json.loads((call_dir / "commit.json").read_text(encoding="utf-8"))
            if (
                commit.get("schema_version") != "wsi-agent-commit-v1"
                or commit.get("session_id") != state.session_id
                or commit.get("call_id") != call_id
                or commit.get("tool_name") != tool_name
                or commit.get("request_hash") != request_hash
            ):
                raise ValueError("commit manifest does not match the claimed call")
            observation_path = call_dir / "observation.json"
            observation_meta = commit.get("observation", {})
            if (
                not observation_path.is_file()
                or observation_path.stat().st_size != observation_meta.get("size_bytes")
                or _sha256(observation_path) != observation_meta.get("sha256")
            ):
                raise ValueError("observation.json is missing or corrupt")
            observation = json.loads(observation_path.read_text(encoding="utf-8"))
            if (
                observation.get("call_id") != call_id
                or observation.get("tool_name") != tool_name
            ):
                raise ValueError("observation identity does not match the claimed call")
            declared = {
                item["relative_path"]: item
                for item in commit.get("artifacts", [])
                if isinstance(item, dict) and isinstance(item.get("relative_path"), str)
            }
            observed = {
                Path(str(item["artifact_uri"])).name: item
                for item in self._artifact_payloads(observation)
            }
            if set(declared) != set(observed):
                raise ValueError("artifact set differs from commit manifest")
            for relative_path, artifact in declared.items():
                if Path(relative_path).name != relative_path:
                    raise ValueError("artifact manifest contains an unsafe path")
                path = (call_dir / relative_path).resolve()
                payload = observed[relative_path]
                if path.parent != call_dir:
                    raise ValueError(f"artifact escapes call directory: {path}")
                if (
                    not path.is_file()
                    or path.stat().st_size != artifact.get("size_bytes")
                    or _sha256(path) != artifact.get("sha256")
                    or artifact.get("sha256") != payload.get("sha256")
                    or artifact.get("media_type") != payload.get("media_type")
                ):
                    raise ValueError(f"artifact is missing or corrupt: {path}")
            return observation
        except Exception as exc:
            orphan = state.artifact_dir / f".{call_id}.orphan.{uuid.uuid4().hex}"
            try:
                os.rename(call_dir, orphan)
                self._fsync_directory(state.artifact_dir)
            except FileNotFoundError:
                return None
            except OSError as rename_exc:
                raise ToolServerError(
                    "artifact_recovery_failed",
                    f"invalid published call ({exc}); quarantine failed: {rename_exc}",
                    retryable=True,
                ) from rename_exc
            return None

    def _write_commit_manifest(
        self,
        staging_dir: Path,
        *,
        state: _SessionState,
        call_id: str,
        tool_name: str,
    ) -> None:
        observation_path = staging_dir / "observation.json"
        observation = json.loads(observation_path.read_text(encoding="utf-8"))
        artifacts: list[dict[str, Any]] = []
        for payload in self._artifact_payloads(observation):
            final_path = Path(str(payload["artifact_uri"])).resolve()
            if final_path.parent != (state.artifact_dir / call_id).resolve():
                raise ToolServerError(
                    "artifact_write_failed", "artifact URI escapes the call directory"
                )
            staged_path = staging_dir / final_path.name
            sha256 = _sha256(staged_path)
            if sha256 != payload.get("sha256"):
                raise ToolServerError(
                    "artifact_write_failed",
                    f"artifact SHA mismatch: {staged_path.name}",
                )
            artifacts.append(
                {
                    "relative_path": staged_path.name,
                    "sha256": sha256,
                    "size_bytes": staged_path.stat().st_size,
                    "media_type": payload.get("media_type"),
                }
            )
        self._write_json(
            staging_dir / "commit.json",
            {
                "schema_version": "wsi-agent-commit-v1",
                "session_id": state.session_id,
                "call_id": call_id,
                "tool_name": tool_name,
                "request_hash": self._call_context.request_hash,
                "observation": {
                    "sha256": _sha256(observation_path),
                    "size_bytes": observation_path.stat().st_size,
                },
                "artifacts": sorted(artifacts, key=lambda item: item["relative_path"]),
            },
        )

    def register_session(
        self,
        *,
        session_id: str,
        slide_id: str,
        slide_path: str | Path,
        feature_path: str | Path | None = None,
        artifacts_path: str | Path | None = None,
    ) -> dict[str, Any]:
        session_id = _require_safe_id(session_id, "session_id")
        slide_id = _require_safe_id(slide_id, "slide_id")
        path = Path(slide_path).expanduser().resolve()
        if feature_path is None:
            raise ValueError("feature_path is required; KEEP features are never recomputed")
        features = Path(feature_path).expanduser().resolve()
        if artifacts_path is None:
            raise ValueError("artifacts_path is required; manifest paths are never guessed")
        if not path.is_file():
            raise FileNotFoundError(f"WSI does not exist: {path}")
        if not features.is_file():
            raise FileNotFoundError(f"KEEP H5 does not exist: {features}")
        manifest_path = Path(artifacts_path).expanduser().resolve()
        feature_fingerprint = _source_fingerprint(features)
        contract_cache_key = hashlib.sha256(
            json.dumps(
                {
                    "feature": feature_fingerprint,
                    "manifest": _source_fingerprint(manifest_path),
                    "slide": _source_fingerprint(path),
                    "slide_id": slide_id,
                    "expected_dim": self.expected_feature_dim,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        feature_contract = self.keep_feature_contract_cache.get(
            contract_cache_key,
            lambda: resolve_keep_feature_contract(
                feature_path=features,
                artifacts_path=manifest_path,
                slide_path=path,
                slide_id=slide_id,
                expected_dim=self.expected_feature_dim,
            ),
        )
        with self._lock:
            existing_state = self._sessions.get(session_id)
        if existing_state is not None:
            if (
                existing_state.slide_id != slide_id
                or existing_state.slide_path != path
                or existing_state.source_feature_path != features
                or existing_state.artifacts_manifest_path != feature_contract.manifest_path
            ):
                raise ValueError(
                    f"session already exists with different sources: {session_id}"
                )
            return self._session_info(existing_state)

        source_features = features
        features = self.h5_cache.stage(source_features, feature_fingerprint)
        index_contract_hash = hashlib.sha256(
            json.dumps(
                feature_contract.metadata_override,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        index_cache_key = f"{feature_fingerprint}:{index_contract_hash}"
        index = self.keep_index_cache.get(
            index_cache_key,
            lambda: H5KeepIndex.open(
                features,
                expected_dim=self.expected_feature_dim,
                metadata_override=feature_contract.metadata_override,
            ),
        )
        session_dir = self.artifact_root / session_id
        try:
            session_dir.mkdir(parents=False, exist_ok=False)
        except FileExistsError:
            if not session_dir.is_dir():
                raise
        slide = self.slide_opener(path)
        slide_pool: SlideHandlePool | None = None
        try:
            geometry = slide_geometry_from_openslide(
                slide,
                slide_id=slide_id,
                source_fingerprint=_source_fingerprint(path),
            )
            scale_contract = self._validate_scale_contract(
                slide_id,
                index,
                geometry,
                feature_contract=feature_contract,
            )
            slide_pool = SlideHandlePool(
                self.slide_opener,
                path,
                max_handles=self.slide_pool_size,
                initial_handle=slide,
            )
            state = _SessionState(
                session_id=session_id,
                slide_id=slide_id,
                slide_path=path,
                source_feature_path=source_features,
                feature_path=features,
                artifact_dir=session_dir,
                artifacts_manifest_path=feature_contract.manifest_path,
                slide_pool=slide_pool,
                feature_cache_key=index_cache_key,
                geometry=geometry,
                index=index,
                scale_contract=scale_contract,
                feature_source_fingerprint=feature_fingerprint,
            )
            geometry_payload = {
                "level0_size": [geometry.width_l0, geometry.height_l0],
                "objective_power_l0": geometry.objective_power_l0,
                "mpp_l0": [geometry.mpp_x, geometry.mpp_y],
                "level_dimensions": [list(item) for item in geometry.level_dimensions],
                "keep_scale_contract": scale_contract,
                "level_downsamples": list(geometry.level_downsamples),
            }
            registration_payload = {
                "slide_id": slide_id,
                "slide_path": str(path),
                "feature_path": str(source_features),
                "artifacts_path": str(feature_contract.manifest_path),
                "slide_fingerprint": geometry.source_fingerprint,
                "feature_fingerprint": feature_fingerprint,
            }
            registration_hash = hashlib.sha256(
                json.dumps(registration_payload, sort_keys=True).encode("utf-8")
            ).hexdigest()
            self.registry.register_session(
                {
                    "session_id": session_id,
                    "registration_hash": registration_hash,
                    "artifact_dir": str(session_dir),
                    "geometry": geometry_payload,
                    **registration_payload,
                }
            )
            self._write_json(
                session_dir / "session.json",
                {
                    "schema_version": "wsi-agent-session-v1",
                    "registry_mode": "sqlite_wal_persistent",
                    "registry_path": str(self.registry.path),
                    "crash_consistency": "lease_fencing_plus_atomic_artifact_publish",
                    "session_id": session_id,
                    "slide_id": slide_id,
                    "slide_path": str(path),
                    "slide_source_fingerprint": geometry.source_fingerprint,
                    "feature_path": str(source_features),
                    "artifacts_path": str(feature_contract.manifest_path),
                    "cached_feature_path": str(features),
                    "feature_source_fingerprint": state.feature_source_fingerprint,
                    "level0_size": [geometry.width_l0, geometry.height_l0],
                    "objective_power_l0": geometry.objective_power_l0,
                    "mpp_l0": [geometry.mpp_x, geometry.mpp_y],
                    "keep_index": {
                        "count": index.metadata.count,
                        "usable_count": index.metadata.usable_count,
                        "excluded_center_outside_count": index.metadata.excluded_center_outside_count,
                        "scale_contract": scale_contract,
                        "feature_dim": index.metadata.feature_dim,
                        "patch_size_at_target_magnification": index.metadata.patch_size_model,
                        "patch_size_l0": list(index.metadata.patch_size_l0),
                        "target_magnification": index.metadata.target_magnification,
                        "encoder": index.metadata.encoder,
                    },
                },
            )
            with self._lock:
                existing_state = self._sessions.setdefault(session_id, state)
            if existing_state is not state:
                slide_pool.close()
                state = existing_state
        except Exception:
            if slide_pool is not None:
                slide_pool.close()
            else:
                close = getattr(slide, "close", None)
                if callable(close):
                    close()
            # Registration is shared across processes. Never delete registry rows or
            # session directories here: another worker may have completed the same
            # idempotent registration while this worker was initializing.
            raise
        return self._session_info(state)

    @staticmethod
    def _supervised_mpp_bucket(mpp: float) -> float:
        for upper_bound, magnification in (
            (0.16, 80.0),
            (0.2, 60.0),
            (0.3, 40.0),
            (0.6, 20.0),
            (1.2, 10.0),
            (2.4, 5.0),
        ):
            if mpp < upper_bound:
                return magnification
        raise ValueError(f"WSI MPP is outside the SUPERVISED scale buckets: {mpp}")

    @staticmethod
    def _validate_scale_contract(
        slide_id: str,
        index: H5KeepIndex,
        geometry: SlideGeometry,
        *,
        feature_contract: KeepFeatureContract,
    ) -> dict[str, Any]:
        meta = index.metadata
        if meta.wsi_id != slide_id:
            raise ValueError(
                f"KEEP H5 slide id {meta.wsi_id!r} does not match {slide_id!r}"
            )
        if meta.level0_size != (geometry.width_l0, geometry.height_l0):
            raise ValueError("KEEP H5 level-0 dimensions do not match the WSI")
        if not math.isclose(meta.target_magnification, 20.0, abs_tol=1e-6):
            raise ValueError("KEEP H5 must contain 20x patch features")
        if meta.patch_size_model != 256:
            raise ValueError("KEEP H5 must represent 256x256 patches at 20x")

        patch_ratio = meta.patch_size_l0[0] / meta.patch_size_model
        metadata_ratio = meta.level0_magnification / meta.target_magnification
        if not all(
            math.isclose(
                value / meta.patch_size_model,
                metadata_ratio,
                rel_tol=1e-6,
                abs_tol=1e-6,
            )
            for value in meta.patch_size_l0
        ):
            raise ValueError(
                "KEEP patch_size_level0 conflicts with its magnification metadata"
            )

        if geometry.mpp_x is None or geometry.mpp_y is None:
            provenance = feature_contract.provenance
            h5_sha256 = provenance.get("h5_sha256")
            coordinate_sha256 = provenance.get("coordinate_sha256")
            trusted_pixel_contract = (
                provenance.get("contract_version") == "keep-runtime-contract-v2"
                and provenance.get("kind") == "patch_features_h5"
                and provenance.get("pooled") is False
                and provenance.get("encoder") == "keep"
                and provenance.get("coordinate_equality") == "exact_rowwise"
                and isinstance(h5_sha256, dict)
                and set(h5_sha256) == {"patch_features_h5", "patch_h5"}
                and isinstance(coordinate_sha256, dict)
                and coordinate_sha256.get("feature_coords")
                == coordinate_sha256.get("patch_coords")
                == coordinate_sha256.get("canonical")
            )
            if not trusted_pixel_contract:
                raise ValueError(
                    "WSI MPP is missing and the KEEP pixel-scale contract is not trusted"
                )
            return {
                "version": "keep-h5-supervised-pixel-scale-fallback-v1",
                "geometry_source": (
                    "artifacts_manifest_plus_paired_patch_h5_plus_openslide_dimensions"
                ),
                "feature_contract": provenance,
                "mpp_validation": "unavailable_trusted_pixel_scale_only",
                "physical_scale_validated": False,
                "reported_objective_power_l0": geometry.objective_power_l0,
                "h5_level0_magnification_bucket": meta.level0_magnification,
                "target_magnification": meta.target_magnification,
                "level0_per_target_pixel": patch_ratio,
                "effective_target_mpp": None,
                "source_patch_count": meta.count,
                "usable_patch_count": meta.usable_count,
                "excluded_center_outside_count": meta.excluded_center_outside_count,
            }
        bucket_x = WsiToolServer._supervised_mpp_bucket(geometry.mpp_x)
        bucket_y = WsiToolServer._supervised_mpp_bucket(geometry.mpp_y)
        if not all(
            math.isclose(
                bucket,
                meta.level0_magnification,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
            for bucket in (bucket_x, bucket_y)
        ):
            raise ValueError(
                "KEEP level-0 magnification bucket disagrees with the WSI MPP"
            )

        return {
            "version": "keep-h5-supervised-mpp-v3",
            "geometry_source": "artifacts_manifest_plus_paired_patch_h5_plus_openslide",
            "feature_contract": feature_contract.provenance,
            "mpp_validation": "supervised_mpp_bucket_v1",
            "reported_objective_power_l0": geometry.objective_power_l0,
            "h5_level0_magnification_bucket": meta.level0_magnification,
            "target_magnification": meta.target_magnification,
            "level0_per_target_pixel": patch_ratio,
            "effective_target_mpp": [
                geometry.mpp_x * patch_ratio,
                geometry.mpp_y * patch_ratio,
            ],
            "source_patch_count": meta.count,
            "usable_patch_count": meta.usable_count,
            "excluded_center_outside_count": meta.excluded_center_outside_count,
        }

    @staticmethod
    def _fit_navigation_spec_to_lattice(
        score_map: PatchScoreMap,
        geometry: SlideGeometry,
        spec: NavigationSpec,
    ) -> NavigationSpec:
        """Shrink only an otherwise impossible window on a narrow WSI.

        This preserves the 16x16 policy whenever it fits and never fabricates
        padded patch cells. ``aggregate_navigation_windows`` still performs
        the canonical coordinate and coverage validation.
        """

        coords = np.asarray(score_map.coords_l0, dtype=np.int64)
        if coords.ndim != 2 or coords.shape != (len(coords), 2) or len(coords) == 0:
            return spec
        patch_w, patch_h = score_map.patch_size_l0
        if patch_w <= 0 or patch_h <= 0:
            return spec
        grid_w = max(
            geometry.width_l0 // patch_w,
            int(coords[:, 0].max()) // patch_w + 1,
        )
        grid_h = max(
            geometry.height_l0 // patch_h,
            int(coords[:, 1].max()) // patch_h + 1,
        )
        fitted = (
            min(spec.window_patches[0], grid_w),
            min(spec.window_patches[1], grid_h),
        )
        if fitted[0] <= 0 or fitted[1] <= 0:
            return spec
        return replace(spec, window_patches=fitted)

    @staticmethod
    def _session_info(state: _SessionState) -> dict[str, Any]:
        return {
            "session_id": state.session_id,
            "slide_id": state.slide_id,
            "slide_path": str(state.slide_path),
            "feature_path": str(state.source_feature_path),
            "cached_feature_path": str(state.feature_path),
            "artifacts_path": str(state.artifacts_manifest_path),
            "level0_size": [state.geometry.width_l0, state.geometry.height_l0],
            "objective_power_l0": state.geometry.objective_power_l0,
            "mpp_l0": [state.geometry.mpp_x, state.geometry.mpp_y],
            "keep_patch_size_at_target_magnification": state.index.metadata.patch_size_model,
            "keep_target_magnification": state.index.metadata.target_magnification,
            "keep_patch_size_l0": list(state.index.metadata.patch_size_l0),
            "keep_source_patch_count": state.index.metadata.count,
            "keep_usable_patch_count": state.index.metadata.usable_count,
            "keep_scale_contract": state.scale_contract,
        }

    @contextlib.contextmanager
    def _session_operation(self, state: _SessionState) -> Iterator[None]:
        with state.condition:
            if state.closed or state.closing:
                raise ToolServerError(
                    "session_closed", f"session is closed: {state.session_id}"
                )
            state.active_operations += 1
        try:
            yield
        finally:
            with state.condition:
                state.active_operations -= 1
                state.condition.notify_all()

    @staticmethod
    def _view_from_registry(payload: dict[str, Any]) -> _ViewRecord:
        transform_data = payload["transform"]
        artifact_data = payload["artifact"]
        transform = ViewTransform(
            slide_id=transform_data["slide_id"],
            requested_bbox_l0=BBoxL0(*transform_data["requested_bbox_l0"]),
            output_size=tuple(transform_data["output_size"]),
            content_rect_px=tuple(transform_data["content_rect_px"]),
            l0_to_view=tuple(tuple(row) for row in transform_data["l0_to_view"]),
            view_to_l0=tuple(tuple(row) for row in transform_data["view_to_l0"]),
        )
        image_size = artifact_data.get("image_size", [None, None])
        artifact = ArtifactRef(
            path=Path(artifact_data["artifact_uri"]).resolve(),
            sha256=artifact_data["sha256"],
            media_type=artifact_data["media_type"],
            width=image_size[0],
            height=image_size[1],
            view_id=artifact_data.get("view_id"),
        )
        return _ViewRecord(
            view_id=payload["view_id"],
            navigation_id=payload["navigation_id"],
            rank=int(payload["rank"]),
            transform=transform,
            artifact=artifact,
            ranking=payload["ranking"],
        )

    def _load_view(self, state: _SessionState, view_id: str) -> _ViewRecord | None:
        with state.views_lock:
            record = state.views.get(view_id)
        if record is not None:
            return record
        payload = self.registry.load_view(state.session_id, view_id)
        if payload is None:
            return None
        record = self._view_from_registry(payload)
        self.resolve_session_artifact(
            state.session_id,
            record.artifact.path,
            expected_sha256=record.artifact.sha256,
        )
        with state.views_lock:
            return state.views.setdefault(view_id, record)

    def _session(self, session_id: str) -> _SessionState:
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            record = self.registry.get_session(session_id)
            if record is None:
                raise ToolServerError(
                    "session_not_found", f"unknown session: {session_id}"
                )
            if record["status"] != "ACTIVE":
                raise ToolServerError(
                    "session_closed", f"session is closed: {session_id}"
                )
            self.register_session(
                session_id=session_id,
                slide_id=record["slide_id"],
                slide_path=record["slide_path"],
                feature_path=record["feature_path"],
                artifacts_path=record["geometry"]["keep_scale_contract"][
                    "feature_contract"
                ]["manifest_path"],
            )
            with self._lock:
                state = self._sessions[session_id]
        if state.closed or state.closing:
            raise ToolServerError("session_closed", f"session is closed: {session_id}")
        return state

    @staticmethod
    def _request_hash(tool_name: str, arguments: dict[str, Any]) -> str:
        canonical = json.dumps(
            {
                "schema_version": "wsi-agent-call-v1",
                "tool_name": tool_name,
                "arguments": arguments,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _registry_views(observation: dict[str, Any]) -> list[dict[str, Any]]:
        if (
            not observation.get("ok")
            or observation.get("tool_name") != "navigate_with_keep"
        ):
            return []
        navigation_id = observation["data"]["navigation_id"]
        return [
            {
                "view_id": item["view_id"],
                "navigation_id": navigation_id,
                "rank": item["rank"],
                "transform": item["transform"],
                "artifact": item["image"],
                "ranking": item["ranking"],
            }
            for item in observation["data"]["views"]
        ]

    def _wait_for_call(
        self, session_id: str, call_id: str, tool_name: str
    ) -> dict[str, Any]:
        deadline = time.monotonic() + self.call_wait_timeout
        delay = 0.01
        while time.monotonic() < deadline:
            claim = self.registry.inspect_call(session_id, call_id)
            if claim.disposition == "replay":
                assert claim.observation is not None
                return claim.observation
            time.sleep(delay)
            delay = min(delay * 1.5, 0.25)
        return error_observation(
            tool_name,
            call_id,
            ToolServerError(
                "call_in_progress",
                "another worker still owns this call; retry with the same call_id",
                retryable=True,
            ),
        )

    def _execute_idempotent(
        self,
        *,
        session_id: str,
        call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        executor: Callable[[], dict[str, Any]],
        unexpected_error_code: str,
    ) -> dict[str, Any]:
        try:
            state = self._session(session_id)
        except ToolServerError as exc:
            return error_observation(tool_name, call_id, exc)
        request_hash = self._request_hash(tool_name, arguments)
        try:
            claim = self.registry.claim_call(
                session_id=session_id,
                call_id=call_id,
                tool_name=tool_name,
                request_hash=request_hash,
                lease_seconds=self.call_lease_seconds,
            )
        except (KeyError, RuntimeError) as exc:
            return error_observation(
                tool_name,
                call_id,
                ToolServerError("session_closed", str(exc)),
            )
        except sqlite3.Error as exc:
            return error_observation(
                tool_name,
                call_id,
                ToolServerError(
                    "registry_unavailable",
                    f"SQLite registry is unavailable: {type(exc).__name__}: {exc}",
                    retryable=True,
                ),
            )
        if claim.disposition == "conflict":
            return error_observation(
                tool_name,
                call_id,
                ToolServerError(
                    "idempotency_conflict",
                    "call_id was already used with different tool arguments",
                ),
            )
        if claim.disposition == "replay":
            assert claim.observation is not None
            return claim.observation
        if claim.disposition == "wait":
            deadline = time.monotonic() + self.call_wait_timeout
            delay = 0.01
            while claim.disposition == "wait" and time.monotonic() < deadline:
                time.sleep(delay)
                delay = min(delay * 1.5, 0.25)
                claim = self.registry.claim_call(
                    session_id=session_id,
                    call_id=call_id,
                    tool_name=tool_name,
                    request_hash=request_hash,
                    lease_seconds=self.call_lease_seconds,
                )
            if claim.disposition == "replay":
                assert claim.observation is not None
                return claim.observation
            if claim.disposition == "wait":
                return error_observation(
                    tool_name,
                    call_id,
                    ToolServerError(
                        "call_in_progress",
                        "another worker still owns this call; retry with the same call_id",
                        retryable=True,
                    ),
                )
        assert claim.disposition == "execute" and claim.lease_token is not None
        self._call_context.request_hash = request_hash
        self._call_context.lease_token = claim.lease_token
        self._call_context.tool_name = tool_name
        self._call_context.timing_seconds = {}
        self._call_context.render_cache = {}
        heartbeat_stop = threading.Event()
        lease_lost = threading.Event()

        def heartbeat() -> None:
            interval = max(0.05, min(self.call_lease_seconds / 3.0, 30.0))
            while not heartbeat_stop.wait(interval):
                try:
                    renewed = self.registry.renew_call(
                        session_id=session_id,
                        call_id=call_id,
                        lease_token=claim.lease_token,
                        lease_seconds=self.call_lease_seconds,
                    )
                except Exception:
                    continue
                if not renewed:
                    lease_lost.set()
                    return

        heartbeat_thread = threading.Thread(
            target=heartbeat,
            name=f"wsi-call-heartbeat-{call_id}",
            daemon=True,
        )
        heartbeat_thread.start()
        try:
            adopted = self._load_published_observation(
                state=state,
                call_id=call_id,
                tool_name=tool_name,
                request_hash=request_hash,
            )
            if adopted is not None:
                observation = adopted
            else:
                try:
                    observation = executor()
                except ToolServerError as exc:
                    observation = error_observation(tool_name, call_id, exc)
                except Exception as exc:
                    observation = error_observation(
                        tool_name,
                        call_id,
                        ToolServerError(
                            unexpected_error_code,
                            f"{type(exc).__name__}: {exc}",
                        ),
                    )
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=5)
            if lease_lost.is_set():
                return self._wait_for_call(session_id, call_id, tool_name)
            observation_path = state.artifact_dir / call_id / "observation.json"
            try:
                self.registry.complete_call(
                    session_id=session_id,
                    call_id=call_id,
                    lease_token=claim.lease_token,
                    observation=observation,
                    observation_path=(
                        str(observation_path) if observation_path.is_file() else None
                    ),
                    views=self._registry_views(observation),
                )
            except sqlite3.Error as exc:
                return error_observation(
                    tool_name,
                    call_id,
                    ToolServerError(
                        "registry_unavailable",
                        f"SQLite registry commit failed: {type(exc).__name__}: {exc}",
                        retryable=True,
                    ),
                )
            if observation.get("ok") and tool_name == "navigate_with_keep":
                restored = {
                    payload["view_id"]: self._view_from_registry(payload)
                    for payload in self._registry_views(observation)
                }
                with state.views_lock:
                    state.views.update(restored)
            return observation
        except LostLeaseError:
            return self._wait_for_call(session_id, call_id, tool_name)
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=5)
            self._call_context.__dict__.clear()

    def navigate_with_keep(
        self,
        *,
        session_id: str,
        keywords: Sequence[str],
        max_views: int = 5,
        call_id: str | None = None,
    ) -> dict[str, Any]:
        try:
            resolved_call_id = self._new_call_id("navigate", call_id)
        except ValueError as exc:
            return error_observation(
                "navigate_with_keep",
                "invalid_call_id",
                ToolServerError("invalid_call_id", str(exc)),
            )
        try:
            normalized = normalize_keywords(keywords)
            if isinstance(max_views, bool) or not isinstance(max_views, int):
                raise ToolServerError(
                    "invalid_max_views", "max_views must be an integer"
                )
            if not 1 <= max_views <= 8:
                raise ToolServerError(
                    "invalid_max_views", "max_views must be between 1 and 8"
                )
        except ToolServerError as exc:
            return error_observation("navigate_with_keep", resolved_call_id, exc)
        arguments = {"keywords": list(normalized), "max_views": max_views}
        return self._execute_idempotent(
            session_id=session_id,
            call_id=resolved_call_id,
            tool_name="navigate_with_keep",
            arguments=arguments,
            executor=lambda: self._navigate_with_keep(
                session_id=session_id,
                keywords=normalized,
                max_views=max_views,
                call_id=resolved_call_id,
            ),
            unexpected_error_code="navigation_failed",
        )

    def _navigate_with_keep(
        self,
        *,
        session_id: str,
        keywords: Sequence[str],
        max_views: int,
        call_id: str,
    ) -> dict[str, Any]:
        state = self._session(session_id)
        normalized = normalize_keywords(keywords)
        if isinstance(max_views, bool) or not isinstance(max_views, int):
            raise ToolServerError("invalid_max_views", "max_views must be an integer")
        if not 1 <= max_views <= 8:
            raise ToolServerError(
                "invalid_max_views", "max_views must be between 1 and 8"
            )
        with self._session_operation(state):
            call_dir, staging_dir = self._call_paths(state, call_id)
            text_encode_started = time.monotonic()
            try:
                query_embedding = fuse_keyword_embeddings(
                    self.text_batcher,
                    normalized,
                    expected_dim=state.index.metadata.feature_dim,
                )
            except ValueError as exc:
                raise ToolServerError(
                    "encoder_output_invalid",
                    f"KEEP text encoder output is incompatible: {exc}",
                ) from exc
            except Exception as exc:
                raise ToolServerError(
                    "encoder_failed",
                    f"KEEP text encoding failed: {type(exc).__name__}: {exc}",
                    retryable=True,
                ) from exc
            else:
                self._record_tool_timing("text_encode", time.monotonic() - text_encode_started)
            scoring_started = time.monotonic()
            try:
                score_map = self.keep_scoring_batcher.score(
                    state.feature_cache_key,
                    state.index,
                    query_embedding,
                )
            except Exception as exc:
                raise ToolServerError(
                    "keep_scoring_failed",
                    f"KEEP scoring failed: {type(exc).__name__}: {exc}",
                ) from exc
            else:
                self._record_tool_timing("scoring", time.monotonic() - scoring_started)

            spec = NavigationSpec(
                window_patches=(16, 16),
                output_size=(1024, 1024),
                high_score_fraction=0.05,
                min_patch_coverage=0.10,
                max_views=max_views,
                nms_iou=0.25,
            )
            requested_window_patches = spec.window_patches
            lattice_fitted_spec = self._fit_navigation_spec_to_lattice(
                score_map, state.geometry, spec
            )
            spec = lattice_fitted_spec
            windows = aggregate_navigation_windows(score_map, state.geometry, spec)
            coverage_fallback_applied = False
            if not windows:
                # Preserve the largest square field of view that meets the
                # existing 10% coverage contract for an unusually sparse H5.
                for edge in range(min(spec.window_patches) - 1, 0, -1):
                    candidate_spec = replace(spec, window_patches=(edge, edge))
                    candidate_windows = aggregate_navigation_windows(
                        score_map, state.geometry, candidate_spec
                    )
                    if candidate_windows:
                        spec = candidate_spec
                        windows = candidate_windows
                        coverage_fallback_applied = True
                        break
            if not windows:
                raise ToolServerError(
                    "no_navigation_windows",
                    "no navigation window satisfied the patch-count constraints",
                )
            window_size_at_target = (
                spec.window_patches[0] * state.index.metadata.patch_size_model,
                spec.window_patches[1] * state.index.metadata.patch_size_model,
            )
            thumbnail_magnification = state.index.metadata.target_magnification * (
                spec.output_size[0] / window_size_at_target[0]
            )

            try:
                staging_dir.mkdir(parents=False, exist_ok=False)
                staged_heatmap = self._write_heatmap(
                    staging_dir / "keep_heatmap_20x.npz",
                    score_map.coords_l0,
                    score_map.scores,
                    score_map.patch_size_l0,
                    normalized,
                )
            except Exception as exc:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise ToolServerError(
                    "artifact_write_failed",
                    f"failed to write KEEP heatmap: {type(exc).__name__}: {exc}",
                ) from exc

            heatmap = replace(
                staged_heatmap,
                path=(call_dir / staged_heatmap.path.name).resolve(),
            )
            pending_views: dict[str, _ViewRecord] = {}
            try:
                view_payloads: list[dict[str, Any]] = []
                image_payloads: list[dict[str, Any]] = []
                for start in range(0, len(windows), self.navigation_render_parallelism):
                    window_batch = windows[start : start + self.navigation_render_parallelism]
                    render_submissions = [
                        (
                            window,
                            f"{call_id}_view_{window.rank:02d}",
                            *self._start_cached_render(
                                state=state,
                                request=ViewRequest(
                                    state.slide_id,
                                    window.bbox_l0,
                                    spec.output_size,
                                ),
                            ),
                        )
                        for window in window_batch
                    ]
                    rendered_batch = [
                        (
                            window,
                            view_id,
                            self._resolve_cached_render(
                                future, cache_state, requested_at
                            ),
                        )
                        for window, view_id, future, cache_state, requested_at in render_submissions
                    ]
                    artifact_submissions = [
                        (
                            window,
                            view_id,
                            rendered,
                            self._submit_cached_image(
                                staging_dir / f"{view_id}.png",
                                rendered,
                                view_id=view_id,
                            ),
                        )
                        for window, view_id, rendered in rendered_batch
                    ]
                    for window, view_id, rendered, artifact_future in artifact_submissions:
                        staged_artifact = self._resolve_cached_image(artifact_future)
                        artifact = replace(
                            staged_artifact,
                            path=(call_dir / staged_artifact.path.name).resolve(),
                        )
                        ranking = {
                            "score": window.score,
                            "mean_similarity": window.mean_similarity,
                            "patch_coverage": window.patch_coverage,
                            "patch_count": window.patch_count,
                            "high_score_patch_count": window.high_score_patch_count,
                        }
                        pending_views[view_id] = _ViewRecord(
                            view_id=view_id,
                            navigation_id=call_id,
                            rank=window.rank,
                            transform=rendered.transform,
                            artifact=artifact,
                            ranking=ranking,
                        )
                        view_payloads.append(
                            {
                                "view_id": view_id,
                                "rank": window.rank,
                                "bbox_l0": list(window.bbox_l0.as_tuple()),
                                "window_size_at_20x_px": list(window_size_at_target),
                                "thumbnail_magnification": thumbnail_magnification,
                                "thumbnail_size": [1024, 1024],
                                "ranking": ranking,
                                "transform": rendered.metadata,
                                "image": artifact.as_dict(),
                            }
                        )
                        image_payloads.append(artifact.as_dict())

                warnings = [
                    "encoder_compatibility_unverified: the H5 does not record a KEEP checkpoint revision/hash"
                ]
                if lattice_fitted_spec.window_patches != requested_window_patches:
                    warnings.append(
                        "navigation_window_reduced_to_fit_slide_lattice: "
                        f"requested {list(requested_window_patches)}, "
                        f"used {list(lattice_fitted_spec.window_patches)}"
                    )
                if coverage_fallback_applied:
                    warnings.append(
                        "navigation_window_reduced_to_satisfy_patch_coverage: "
                        f"requested {list(lattice_fitted_spec.window_patches)}, "
                        f"used {list(spec.window_patches)}"
                    )
                if state.index.metadata.excluded_center_outside_count:
                    warnings.append(
                        "excluded KEEP patches whose centers fall outside the WSI: "
                        f"{state.index.metadata.excluded_center_outside_count}"
                    )
                if len(windows) < max_views:
                    warnings.append(
                        f"only {len(windows)} non-overlapping windows satisfied the constraints; requested {max_views}"
                    )
                policy = {
                    "candidate_policy": "exhaustive_patch_lattice_integral_v1",
                    "candidate_stride_patches": 1,
                    "candidate_count": windows[0].candidate_count,
                    "eligible_candidate_count": windows[0].eligible_candidate_count,
                    "requested_window_patches": list(requested_window_patches),
                    "lattice_fitted_window_patches": list(
                        lattice_fitted_spec.window_patches
                    ),
                    "coverage_fallback_applied": coverage_fallback_applied,
                    "window_patches": list(spec.window_patches),
                    "high_score_fraction": spec.high_score_fraction,
                    "min_patch_coverage": spec.min_patch_coverage,
                    "nms_iou": spec.nms_iou,
                    "ranking": "mean_similarity_desc",
                    "tie_break": "patch_count_desc_then_high_score_count_desc_then_y_x",
                    "selection": "global_window_ranking_then_greedy_nms",
                }
                data = {
                    "navigation_id": call_id,
                    "keywords": list(normalized),
                    "keyword_fusion": "l2_normalize(mean(l2_normalize(each_keyword_embedding)))",
                    "heatmap_source_patch_count": state.index.metadata.count,
                    "heatmap_excluded_center_outside_count": state.index.metadata.excluded_center_outside_count,
                    "scale_contract": state.scale_contract,
                    "query_embedding_sha256": hashlib.sha256(
                        query_embedding.tobytes()
                    ).hexdigest(),
                    "heatmap": heatmap.as_dict(),
                    "heatmap_patch_count": len(score_map.scores),
                    "heatmap_patch_magnification": state.index.metadata.target_magnification,
                    "heatmap_patch_size": [state.index.metadata.patch_size_model] * 2,
                    "ranking_policy": "exhaustive_patch_lattice_mean_similarity",
                    "navigation_policy": policy,
                    "requested_view_count": max_views,
                    "actual_view_count": len(view_payloads),
                    "views": view_payloads,
                }
                observation = success_observation(
                    "navigate_with_keep",
                    call_id,
                    data,
                    images=image_payloads,
                    warnings=warnings,
                    metadata={
                        **self._tool_telemetry_metadata(),
                        "slide_id": state.slide_id,
                        "session_id": state.session_id,
                        "feature_source_fingerprint": state.feature_source_fingerprint,
                        "keep_model_name": getattr(
                            self.text_encoder,
                            "model_name",
                            type(self.text_encoder).__name__,
                        ),
                    },
                )
                self._write_json(staging_dir / "observation.json", observation)
                self._write_commit_manifest(
                    staging_dir,
                    state=state,
                    call_id=call_id,
                    tool_name="navigate_with_keep",
                )
                try:
                    self._publish_directory(staging_dir, call_dir)
                except OSError as exc:
                    adopted = self._load_published_observation(
                        state=state,
                        call_id=call_id,
                        tool_name="navigate_with_keep",
                        request_hash=self._call_context.request_hash,
                    )
                    if adopted is None:
                        raise ToolServerError(
                            "artifact_publish_failed",
                            "failed to atomically publish navigation artifacts: "
                            f"{type(exc).__name__}: {exc}",
                        ) from exc
                    observation = adopted
            except ToolServerError:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise
            except Exception as exc:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise ToolServerError(
                    "artifact_write_failed",
                    f"failed to commit navigation artifacts: {type(exc).__name__}: {exc}",
                ) from exc
            with state.views_lock:
                state.views.update(pending_views)
            return observation

    def crop_view(
        self,
        *,
        session_id: str,
        view_id: str,
        bbox_2d: Sequence[float],
        call_id: str | None = None,
    ) -> dict[str, Any]:
        try:
            resolved_call_id = self._new_call_id("crop", call_id)
        except ValueError as exc:
            return error_observation(
                "crop_view",
                "invalid_call_id",
                ToolServerError("invalid_call_id", str(exc)),
            )
        if not isinstance(view_id, str):
            return error_observation(
                "crop_view",
                resolved_call_id,
                ToolServerError("invalid_view_id", "view_id must be a string"),
            )
        try:
            if isinstance(bbox_2d, (str, bytes)) or len(bbox_2d) != 4:
                raise ValueError
            canonical_bbox = [float(value) for value in bbox_2d]
            if not all(math.isfinite(value) for value in canonical_bbox):
                raise ValueError
        except (TypeError, ValueError):
            return error_observation(
                "crop_view",
                resolved_call_id,
                ToolServerError(
                    "invalid_bbox",
                    "bbox_2d must contain four finite numbers",
                ),
            )
        arguments = {"view_id": view_id, "bbox_2d": canonical_bbox}
        return self._execute_idempotent(
            session_id=session_id,
            call_id=resolved_call_id,
            tool_name="crop_view",
            arguments=arguments,
            executor=lambda: self._crop_view(
                session_id=session_id,
                view_id=view_id,
                bbox_2d=canonical_bbox,
                call_id=resolved_call_id,
            ),
            unexpected_error_code="crop_failed",
        )

    def _crop_view(
        self,
        *,
        session_id: str,
        view_id: str,
        bbox_2d: Sequence[float],
        call_id: str,
    ) -> dict[str, Any]:
        state = self._session(session_id)
        with self._session_operation(state):
            if not isinstance(view_id, str):
                raise ToolServerError("invalid_view_id", "view_id must be a string")
            record = self._load_view(state, view_id)
            if record is None:
                raise ToolServerError(
                    "view_not_found",
                    f"view_id is not registered in this session: {view_id}",
                )
            bbox_px = validate_thumbnail_bbox(bbox_2d, record.transform.output_size)
            content = record.transform.content_rect_px
            if (
                bbox_px[0] < content[0]
                or bbox_px[1] < content[1]
                or bbox_px[2] > content[2]
                or bbox_px[3] > content[3]
            ):
                raise ToolServerError(
                    "bbox_outside_content",
                    "bbox_2d includes padded pixels outside the WSI",
                )
            width, height = record.transform.output_size
            bbox01 = (
                bbox_px[0] / width,
                bbox_px[1] / height,
                bbox_px[2] / width,
                bbox_px[3] / height,
            )
            requested_l0 = map_normalized_bbox(record.transform, bbox01)
            effective_l0, output_size, adjustments = self._crop_geometry(
                requested_l0,
                state.geometry,
                float(state.scale_contract["level0_per_target_pixel"]),
            )
            call_dir, staging_dir = self._call_paths(state, call_id)
            request = ViewRequest(state.slide_id, effective_l0, output_size)
            render_future, cache_state, requested_at = self._start_cached_render(
                state=state, request=request
            )
            rendered = self._resolve_cached_render(
                render_future, cache_state, requested_at
            )

            crop_id = f"{call_id}_image"
            try:
                staging_dir.mkdir(parents=False, exist_ok=False)
                staged_artifact = self._write_cached_image(
                    staging_dir / f"{crop_id}.png",
                    rendered,
                    view_id=crop_id,
                )
                artifact = replace(
                    staged_artifact,
                    path=(call_dir / staged_artifact.path.name).resolve(),
                )
                data = {
                    "crop_id": crop_id,
                    "parent_view_id": view_id,
                    "bbox_coordinate_system": "thumbnail_pixel_edges_half_open",
                    "requested_bbox_2d": list(bbox_px),
                    "requested_bbox_l0": list(requested_l0.as_tuple()),
                    "effective_bbox_l0": list(effective_l0.as_tuple()),
                    "target_magnification": self.crop_policy.target_magnification,
                    "level0_per_target_pixel": state.scale_contract[
                        "level0_per_target_pixel"
                    ],
                    "scale_contract_version": state.scale_contract["version"],
                    "output_size_at_target": list(output_size),
                    "crop_policy": {
                        "min_side_px_at_target": self.crop_policy.min_side_px_at_target,
                        "max_side_px_at_target": self.crop_policy.max_side_px_at_target,
                    },
                    "adjustments": adjustments,
                    "transform": rendered.metadata,
                    "image": artifact.as_dict(),
                }
                observation = success_observation(
                    "crop_view",
                    call_id,
                    data,
                    images=[artifact.as_dict()],
                    metadata={
                        **self._tool_telemetry_metadata(),
                        "slide_id": state.slide_id,
                        "session_id": state.session_id,
                        "feature_source_fingerprint": state.feature_source_fingerprint,
                    },
                )
                self._write_json(staging_dir / "observation.json", observation)
                self._write_commit_manifest(
                    staging_dir,
                    state=state,
                    call_id=call_id,
                    tool_name="crop_view",
                )
                try:
                    self._publish_directory(staging_dir, call_dir)
                except OSError as exc:
                    adopted = self._load_published_observation(
                        state=state,
                        call_id=call_id,
                        tool_name="crop_view",
                        request_hash=self._call_context.request_hash,
                    )
                    if adopted is None:
                        raise ToolServerError(
                            "artifact_publish_failed",
                            "failed to atomically publish crop artifacts: "
                            f"{type(exc).__name__}: {exc}",
                        ) from exc
                    observation = adopted
            except Exception as exc:
                shutil.rmtree(staging_dir, ignore_errors=True)
                if isinstance(exc, ToolServerError):
                    raise
                raise ToolServerError(
                    "artifact_write_failed",
                    f"failed to commit crop artifacts: {type(exc).__name__}: {exc}",
                ) from exc
            return observation

    def _crop_geometry(
        self,
        selected: BBoxL0,
        geometry: SlideGeometry,
        level0_per_target_pixel: float,
    ) -> tuple[BBoxL0, tuple[int, int], list[str]]:
        downsample = level0_per_target_pixel
        natural = (selected.width / downsample, selected.height / downsample)
        output = (
            min(
                self.crop_policy.max_side_px_at_target,
                max(self.crop_policy.min_side_px_at_target, int(round(natural[0]))),
            ),
            min(
                self.crop_policy.max_side_px_at_target,
                max(self.crop_policy.min_side_px_at_target, int(round(natural[1]))),
            ),
        )
        adjustments: list[str] = []
        for axis, before, after in zip(
            ("width", "height"), natural, output, strict=True
        ):
            if after > before + 0.5:
                adjustments.append(f"expanded_{axis}_to_minimum")
            elif after < before - 0.5:
                adjustments.append(f"shrunk_{axis}_to_maximum")
        center_x, center_y = selected.center
        width_l0 = output[0] * downsample
        height_l0 = output[1] * downsample
        effective = BBoxL0(
            center_x - width_l0 / 2.0,
            center_y - height_l0 / 2.0,
            center_x + width_l0 / 2.0,
            center_y + height_l0 / 2.0,
        )
        shifted = fit_bbox_within(effective, geometry.bounds)
        if shifted != effective:
            adjustments.append("shifted_inside_slide_bounds")
        return shifted, output, adjustments

    @staticmethod
    def _write_image(path: Path, image: Any, *, view_id: str) -> ArtifactRef:
        path = path.resolve()
        temporary = path.with_suffix(path.suffix + ".tmp")
        image.save(temporary, format="PNG", optimize=False, compress_level=6)
        os.replace(temporary, path)
        WsiToolServer._fsync_file(path)
        return ArtifactRef(
            path=path,
            sha256=_sha256(path),
            media_type="image/png",
            width=int(image.size[0]),
            height=int(image.size[1]),
            view_id=view_id,
        )

    @staticmethod
    def _write_heatmap(
        path: Path,
        coords_l0: np.ndarray,
        scores: np.ndarray,
        patch_size_l0: tuple[int, int],
        keywords: Sequence[str],
    ) -> ArtifactRef:
        path = path.resolve()
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                coords_l0=np.asarray(coords_l0, dtype=np.int64),
                scores=np.asarray(scores, dtype=np.float32),
                patch_size_l0=np.asarray(patch_size_l0, dtype=np.int64),
                keywords=np.asarray(list(keywords), dtype=np.str_),
            )
        os.replace(temporary, path)
        WsiToolServer._fsync_file(path)
        return ArtifactRef(
            path=path,
            sha256=_sha256(path),
            media_type="application/x-npz",
        )

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(
                    payload,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            WsiToolServer._fsync_file(path)
        finally:
            temporary.unlink(missing_ok=True)

    def close_session(self, session_id: str) -> None:
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            record = self.registry.get_session(session_id)
            if record is None:
                raise ToolServerError(
                    "session_not_found", f"unknown session: {session_id}"
                )
            if record["status"] == "CLOSED":
                return
            self.registry.set_session_status(session_id, "CLOSING")
            self.registry.set_session_status(session_id, "CLOSED")
            return
        self.registry.set_session_status(session_id, "CLOSING")
        with state.condition:
            if state.closed:
                return
            state.closing = True
            while state.active_operations:
                state.condition.wait()
            state.closed = True
        state.slide_pool.close()
        self.registry.set_session_status(session_id, "CLOSED")
        with self._lock:
            self._sessions.pop(session_id, None)

    def close(self) -> None:
        """Release this worker's resources without closing logical sessions."""

        with self._lock:
            states = list(self._sessions.values())
            self._sessions.clear()
        for state in states:
            with state.condition:
                state.closing = True
                while state.active_operations:
                    state.condition.wait()
                state.closed = True
            state.slide_pool.close()
        self.keep_scoring_batcher.close()
        self.text_batcher.close()
        self._openslide_executor.shutdown(wait=True, cancel_futures=False)
        self._image_encode_executor.shutdown(wait=True, cancel_futures=False)
        self._artifact_write_executor.shutdown(wait=True, cancel_futures=False)
