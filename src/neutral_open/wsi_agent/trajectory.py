from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any


_SAFE_TRAJECTORY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


class TrajectoryRecorder:
    """Crash-safe, single-writer trajectory recorder for one local node.

    The persistent ``.lock`` file is only the inode carrying ``flock``. The
    kernel releases its lock on normal close and process death, so a crashed
    process cannot permanently reserve an ID. Terminal trajectories are
    immutable. After a crash, a new writer may restart an existing ``RUNNING``
    trajectory and records ``recovered_from_interrupted=true``.
    """

    def __init__(self, root: str | Path, payload: dict[str, Any]) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        trajectory_id = payload.get("trajectory_id")
        if not isinstance(trajectory_id, str) or not _SAFE_TRAJECTORY_ID.fullmatch(
            trajectory_id
        ):
            raise ValueError(
                "trajectory_id must be 1-96 safe filename characters "
                "([A-Za-z0-9_.-]) and start with an alphanumeric character"
            )
        self.payload = payload
        self.path = (self.root / f"{trajectory_id}.json").resolve()
        if self.path.parent != self.root:
            raise ValueError("trajectory path escapes trajectory_root")
        self.lock_path = self.root / f".{trajectory_id}.lock"
        self._lock_handle = self.lock_path.open("a+b")
        self._lock_released = False
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock_handle.close()
            raise FileExistsError(
                f"trajectory_id is already being recorded: {trajectory_id}"
            ) from exc
        try:
            recovered = False
            if self.path.is_file():
                try:
                    existing = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise FileExistsError(
                        f"existing trajectory is unreadable: {self.path}"
                    ) from exc
                if existing.get("status") != "RUNNING":
                    raise FileExistsError(
                        f"terminal trajectory already exists: {trajectory_id}"
                    )
                recovered = True
            self.payload["recovered_from_interrupted"] = recovered
            self.checkpoint()
        except Exception:
            self._release_lock()
            raise

    def append_event(self, event: dict[str, Any]) -> None:
        if self._lock_released:
            raise RuntimeError("trajectory recorder is closed")
        event = json_safe(event)
        event.setdefault("event_index", len(self.payload["events"]))
        event.setdefault("recorded_at_unix", time.time())
        self.payload["events"].append(event)
        self.checkpoint()

    def finalize(
        self,
        *,
        status: str,
        final_answer: str | None,
        error: str | None = None,
    ) -> None:
        if self._lock_released:
            raise RuntimeError("trajectory recorder is closed")
        self.payload["status"] = status
        self.payload["final_answer"] = final_answer
        self.payload["error"] = error
        self.payload["finished_at_unix"] = time.time()
        self.payload["trajectory_digest"] = digest_json(
            {key: value for key, value in self.payload.items() if key != "trajectory_digest"}
        )
        try:
            self.checkpoint()
        finally:
            self._release_lock()

    def _release_lock(self) -> None:
        if self._lock_released:
            return
        self._lock_released = True
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._lock_handle.close()

    def close(self) -> None:
        """Release the live-writer claim while leaving the lock inode in place."""

        self._release_lock()

    def checkpoint(self) -> None:
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(
                    self.payload,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            directory_fd = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)
