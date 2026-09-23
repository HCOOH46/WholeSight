from __future__ import annotations

import queue
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Generic, Hashable, TypeVar

import numpy as np

from neutral_open.wsi_agent.keep_feature_contract import KeepFeatureContract
from neutral_open.wsi_core.keep_index import (
    H5KeepIndex,
    NormalizedKeepFeatures,
    PatchScoreMap,
)


_Key = TypeVar("_Key", bound=Hashable)
_Value = TypeVar("_Value")


class _ConcurrentBoundedLRU(Generic[_Key, _Value]):
    """Thread-safe LRU that coalesces concurrent loads for one immutable key."""

    def __init__(
        self,
        *,
        max_entries: int,
        max_bytes: int | None,
        size_of: Callable[[_Value], int],
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if max_bytes is not None and max_bytes <= 0:
            raise ValueError("max_bytes must be positive when provided")
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes) if max_bytes is not None else None
        self.size_of = size_of
        self._entries: OrderedDict[_Key, tuple[_Value, int]] = OrderedDict()
        self._inflight: dict[_Key, Future[_Value]] = {}
        self._total_bytes = 0
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._loads = 0

    def get(self, key: _Key, loader: Callable[[], _Value]) -> _Value:
        leader = False
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return cached[0]
            future = self._inflight.get(key)
            if future is None:
                future = Future()
                self._inflight[key] = future
                self._misses += 1
                leader = True
            else:
                self._hits += 1
        if not leader:
            return future.result()

        try:
            value = loader()
            size = int(self.size_of(value))
            if size < 0:
                raise ValueError("cache entry size must be non-negative")
        except BaseException as exc:
            with self._lock:
                self._inflight.pop(key, None)
            future.set_exception(exc)
            raise

        with self._lock:
            self._inflight.pop(key, None)
            self._loads += 1
            cacheable = self.max_bytes is None or size <= self.max_bytes
            if cacheable:
                prior = self._entries.pop(key, None)
                if prior is not None:
                    self._total_bytes -= prior[1]
                self._entries[key] = (value, size)
                self._total_bytes += size
                while len(self._entries) > self.max_entries or (
                    self.max_bytes is not None
                    and self._total_bytes > self.max_bytes
                ):
                    _, (_, evicted_size) = self._entries.popitem(last=False)
                    self._total_bytes -= evicted_size
        future.set_result(value)
        return value

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._total_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "loads": self._loads,
                "inflight": len(self._inflight),
            }


class KeepIndexCache:
    """Bounded fingerprint cache for validated H5KeepIndex objects."""

    def __init__(self, *, max_entries: int = 16) -> None:
        self._cache = _ConcurrentBoundedLRU[str, H5KeepIndex](
            max_entries=max_entries,
            max_bytes=None,
            size_of=lambda index: int(index.usable_row_ids.nbytes),
        )

    def get(self, key: str, loader: Callable[[], H5KeepIndex]) -> H5KeepIndex:
        return self._cache.get(key, loader)

    def stats(self) -> dict[str, int]:
        return self._cache.stats()


class KeepFeatureContractCache:
    """Bounded fingerprint cache for expensive feature-contract validation."""

    def __init__(self, *, max_entries: int = 16) -> None:
        self._cache = _ConcurrentBoundedLRU[str, KeepFeatureContract](
            max_entries=max_entries,
            max_bytes=None,
            size_of=lambda _contract: 0,
        )

    def get(
        self,
        key: str,
        loader: Callable[[], KeepFeatureContract],
    ) -> KeepFeatureContract:
        return self._cache.get(key, loader)

    def stats(self) -> dict[str, int]:
        return self._cache.stats()


@dataclass(frozen=True)
class _ScoreRequest:
    cache_key: str
    index: H5KeepIndex
    query: np.ndarray
    future: Future[PatchScoreMap]

class KeepScoringBatcher:
    """Micro-batch same-H5 queries over a bounded normalized-feature LRU."""

    _SENTINEL = object()

    def __init__(
        self,
        *,
        feature_cache_entries: int = 8,
        feature_cache_max_bytes: int = 4 * 1024**3,
        max_batch_queries: int = 32,
        max_wait_ms: float = 8.0,
        workers: int = 4,
    ) -> None:
        if max_batch_queries <= 0:
            raise ValueError("max_batch_queries must be positive")
        if not np.isfinite(max_wait_ms) or max_wait_ms < 0:
            raise ValueError("max_wait_ms must be finite and non-negative")
        if workers <= 0:
            raise ValueError("workers must be positive")
        self.max_batch_queries = int(max_batch_queries)
        self.max_wait_seconds = float(max_wait_ms) / 1000.0
        self._feature_cache = _ConcurrentBoundedLRU[
            str, NormalizedKeepFeatures
        ](
            max_entries=feature_cache_entries,
            max_bytes=feature_cache_max_bytes,
            size_of=lambda prepared: prepared.nbytes,
        )
        self._queue: queue.Queue[_ScoreRequest | object] = queue.Queue()
        self._executor = ThreadPoolExecutor(
            max_workers=int(workers),
            thread_name_prefix="keep-score",
        )
        self._state_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._closed = False
        self._score_batches = 0
        self._queries_scored = 0
        self._max_batch_observed = 0
        self._thread = threading.Thread(
            target=self._run,
            name=f"keep-score-batcher-{id(self):x}",
            daemon=True,
        )
        self._thread.start()

    def score(
        self,
        cache_key: str,
        index: H5KeepIndex,
        query_embedding: np.ndarray,
    ) -> PatchScoreMap:
        query = np.asarray(query_embedding, dtype=np.float32).copy()
        future: Future[PatchScoreMap] = Future()
        request = _ScoreRequest(cache_key, index, query, future)
        with self._state_lock:
            if self._closed:
                raise RuntimeError("KEEP scoring batcher is closed")
            self._queue.put(request)
        return future.result()

    def _run(self) -> None:
        while True:
            first = self._queue.get()
            if first is self._SENTINEL:
                return
            assert isinstance(first, _ScoreRequest)
            batch = [first]
            stop_after_batch = False
            deadline = time.monotonic() + self.max_wait_seconds
            while len(batch) < self.max_batch_queries:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    candidate = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if candidate is self._SENTINEL:
                    stop_after_batch = True
                    break
                assert isinstance(candidate, _ScoreRequest)
                batch.append(candidate)

            groups: OrderedDict[str, list[_ScoreRequest]] = OrderedDict()
            for request in batch:
                groups.setdefault(request.cache_key, []).append(request)
            for requests in groups.values():
                self._executor.submit(self._score_group, requests)
            if stop_after_batch:
                return

    def _score_group(self, requests: list[_ScoreRequest]) -> None:
        leader = requests[0]
        try:
            prepared = self._feature_cache.get(
                leader.cache_key,
                leader.index.prepare_normalized_features,
            )
            queries = np.stack([request.query for request in requests])
            score_maps = leader.index.score_cosine_batch(
                queries,
                normalized_features=prepared,
            )
            if len(score_maps) != len(requests):
                raise RuntimeError("KEEP batch scoring returned the wrong result count")
            for request, score_map in zip(requests, score_maps, strict=True):
                request.future.set_result(score_map)
            with self._stats_lock:
                self._score_batches += 1
                self._queries_scored += len(requests)
                self._max_batch_observed = max(
                    self._max_batch_observed, len(requests)
                )
        except BaseException as exc:
            for request in requests:
                if not request.future.done():
                    request.future.set_exception(exc)

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            result = {
                "score_batches": self._score_batches,
                "queries_scored": self._queries_scored,
                "max_batch_observed": self._max_batch_observed,
            }
        result.update(
            {
                f"feature_cache_{key}": value
                for key, value in self._feature_cache.stats().items()
            }
        )
        return result

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(self._SENTINEL)
        self._thread.join(timeout=30)
        if self._thread.is_alive():
            raise RuntimeError("KEEP scoring batcher did not stop within 30 seconds")
        self._executor.shutdown(wait=True, cancel_futures=False)
