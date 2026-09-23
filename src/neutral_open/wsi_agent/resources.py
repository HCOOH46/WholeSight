from __future__ import annotations

import contextlib
import fcntl
import os
import queue
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Iterator


_REMOTE_FILESYSTEMS = {
    "fuse.sshfs",
    "sshfs",
    "nfs",
    "nfs4",
    "cifs",
    "smbfs",
}


def ensure_local_runtime(path: Path) -> None:
    """Reject SQLite/artifact roots on known network filesystems."""

    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.is_file():
        return
    resolved = str(path.resolve())
    best: tuple[int, str] | None = None
    for line in mountinfo.read_text(encoding="utf-8", errors="replace").splitlines():
        left, separator, right = line.partition(" - ")
        if not separator:
            continue
        fields = left.split()
        post = right.split()
        if len(fields) < 5 or not post:
            continue
        mountpoint = fields[4].replace("\\040", " ")
        if resolved == mountpoint or resolved.startswith(mountpoint.rstrip("/") + "/"):
            candidate = (len(mountpoint), post[0])
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is not None and best[1].lower() in _REMOTE_FILESYSTEMS:
        raise ValueError(
            f"runtime_root must be on local disk, not {best[1]}: {path}"
        )


class LocalH5Cache:
    """Cross-process, immutable source-H5 staging cache on local disk."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def stage(self, source: Path, fingerprint: str) -> Path:
        target = self.root / f"{fingerprint}.h5"
        lock_path = self.root / f"{fingerprint}.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if target.is_file() and target.stat().st_size == source.stat().st_size:
                return target
            temporary = self.root / f".{fingerprint}.{uuid.uuid4().hex}.tmp"
            try:
                with source.open("rb") as reader, temporary.open("wb") as writer:
                    shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
                    writer.flush()
                    os.fsync(writer.fileno())
                os.replace(temporary, target)
                directory_fd = os.open(self.root, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            finally:
                temporary.unlink(missing_ok=True)
            return target


class TextEmbeddingBatcher:
    """One encoder actor that batches keyword requests from many trajectories."""

    def __init__(
        self,
        encoder: Any,
        *,
        max_batch_texts: int = 64,
        max_wait_ms: float = 8.0,
        cache_entries: int = 4096,
    ) -> None:
        self.encoder = encoder
        self.model_name = getattr(encoder, "model_name", type(encoder).__name__)
        self.max_batch_texts = int(max_batch_texts)
        self.max_wait_seconds = float(max_wait_ms) / 1000.0
        self.cache_entries = int(cache_entries)
        self._queue: queue.Queue[tuple[tuple[str, ...], Future]] = queue.Queue()
        self._cache: OrderedDict[tuple[str, ...], list[list[float]]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name=f"keep-text-batcher-{id(self):x}",
            daemon=True,
        )
        self._thread.start()

    def encode_texts(self, texts: list[str]) -> list[list[float]]:
        key = tuple(texts)
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return [row[:] for row in cached]
            if self._closed:
                raise RuntimeError("KEEP text batcher is closed")
            future: Future = Future()
            self._queue.put((key, future))
        return future.result()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item[0] == () and item[1].cancelled():
                return
            batch = [item]
            text_count = len(item[0])
            deadline = time.monotonic() + self.max_wait_seconds
            while text_count < self.max_batch_texts:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    candidate = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if candidate[0] == () and candidate[1].cancelled():
                    self._queue.put(candidate)
                    break
                batch.append(candidate)
                text_count += len(candidate[0])
            flat = [text for texts, _ in batch for text in texts]
            try:
                rows = self.encoder.encode_texts(flat)
                if len(rows) != len(flat):
                    raise ValueError(
                        f"encoder returned {len(rows)} rows for {len(flat)} texts"
                    )
                offset = 0
                for texts, future in batch:
                    value = [list(row) for row in rows[offset : offset + len(texts)]]
                    offset += len(texts)
                    with self._cache_lock:
                        self._cache[texts] = value
                        self._cache.move_to_end(texts)
                        while len(self._cache) > self.cache_entries:
                            self._cache.popitem(last=False)
                    future.set_result([row[:] for row in value])
            except BaseException as exc:
                for _, future in batch:
                    future.set_exception(exc)

    def close(self) -> None:
        with self._cache_lock:
            if self._closed:
                return
            self._closed = True
        sentinel: Future = Future()
        sentinel.cancel()
        self._queue.put(((), sentinel))
        self._thread.join(timeout=30)
        if self._thread.is_alive():
            raise RuntimeError("KEEP text batcher did not stop within 30 seconds")


class SlideHandlePool:
    """Bounded OpenSlide handle pool; a handle serves one read at a time."""

    def __init__(
        self,
        opener: Callable[[Path], Any],
        path: Path,
        *,
        max_handles: int = 4,
        initial_handle: Any | None = None,
    ) -> None:
        if max_handles <= 0:
            raise ValueError("max_handles must be positive")
        self.opener = opener
        self.path = path
        self.max_handles = int(max_handles)
        self._available: list[Any] = []
        self._created = 0
        self._leased = 0
        self._closed = False
        self._condition = threading.Condition()
        if initial_handle is not None:
            self._available.append(initial_handle)
            self._created = 1

    @contextlib.contextmanager
    def borrow(self) -> Iterator[Any]:
        handle = self._acquire()
        healthy = False
        try:
            yield handle
            healthy = True
        finally:
            self._release(handle, healthy=healthy)

    def _acquire(self) -> Any:
        with self._condition:
            while True:
                if self._closed:
                    raise RuntimeError("OpenSlide handle pool is closed")
                if self._available:
                    handle = self._available.pop()
                    self._leased += 1
                    return handle
                if self._created < self.max_handles:
                    self._created += 1
                    self._leased += 1
                    break
                self._condition.wait()
        try:
            return self.opener(self.path)
        except Exception:
            with self._condition:
                self._created -= 1
                self._leased -= 1
                self._condition.notify_all()
            raise

    def _release(self, handle: Any, *, healthy: bool) -> None:
        close_handle = False
        with self._condition:
            self._leased -= 1
            if healthy and not self._closed:
                self._available.append(handle)
            else:
                self._created -= 1
                close_handle = True
            self._condition.notify_all()
        if close_handle:
            close = getattr(handle, "close", None)
            if callable(close):
                close()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            while self._leased:
                self._condition.wait()
            handles = self._available
            self._available = []
            self._created = 0
        for handle in handles:
            close = getattr(handle, "close", None)
            if callable(close):
                close()
