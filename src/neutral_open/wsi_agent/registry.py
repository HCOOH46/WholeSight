from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence


@dataclass(frozen=True)
class CallClaim:
    disposition: Literal["execute", "replay", "wait", "conflict"]
    lease_token: str | None = None
    observation: dict[str, Any] | None = None


class LostLeaseError(RuntimeError):
    pass


class SQLiteRegistry:
    """Durable single-node registry for multi-process tool workers.

    SQLite transactions contain only registry mutations. KEEP, OpenSlide and
    artifact I/O always happen outside the transaction.
    """

    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 30_000) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.busy_timeout_ms = int(busy_timeout_ms)
        if self.busy_timeout_ms <= 0:
            raise ValueError("busy_timeout_ms must be positive")
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path,
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _migrate(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    registration_hash TEXT NOT NULL,
                    slide_id TEXT NOT NULL,
                    slide_path TEXT NOT NULL,
                    feature_path TEXT NOT NULL,
                    artifact_dir TEXT NOT NULL,
                    slide_fingerprint TEXT NOT NULL,
                    feature_fingerprint TEXT NOT NULL,
                    geometry_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('ACTIVE','CLOSING','CLOSED')),
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS calls (
                    session_id TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('RUNNING','SUCCEEDED','FAILED')),
                    attempt INTEGER NOT NULL,
                    lease_token TEXT,
                    lease_expires_at REAL,
                    observation_json TEXT,
                    observation_path TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY(session_id, call_id),
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id)
                );
                CREATE TABLE IF NOT EXISTS views (
                    session_id TEXT NOT NULL,
                    view_id TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    navigation_id TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    transform_json TEXT NOT NULL,
                    artifact_json TEXT NOT NULL,
                    ranking_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('READY','CORRUPT')),
                    created_at REAL NOT NULL,
                    PRIMARY KEY(session_id, view_id),
                    FOREIGN KEY(session_id, call_id) REFERENCES calls(session_id, call_id)
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    session_id TEXT NOT NULL,
                    call_id TEXT NOT NULL,
                    artifact_uri TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    view_id TEXT,
                    status TEXT NOT NULL CHECK(status IN ('READY','CORRUPT')),
                    created_at REAL NOT NULL,
                    PRIMARY KEY(session_id, artifact_uri),
                    FOREIGN KEY(session_id, call_id) REFERENCES calls(session_id, call_id)
                );
                CREATE INDEX IF NOT EXISTS calls_status_lease
                    ON calls(status, lease_expires_at);
                CREATE INDEX IF NOT EXISTS views_call
                    ON views(session_id, call_id);
                """
            )

    def register_session(self, record: dict[str, Any]) -> bool:
        now = time.time()
        fields = (
            record["session_id"],
            record["registration_hash"],
            record["slide_id"],
            record["slide_path"],
            record["feature_path"],
            record["artifact_dir"],
            record["slide_fingerprint"],
            record["feature_fingerprint"],
            json.dumps(record["geometry"], sort_keys=True, separators=(",", ":")),
            "ACTIVE",
            now,
            now,
        )
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT registration_hash, status FROM sessions WHERE session_id=?",
                (record["session_id"],),
            ).fetchone()
            if existing is not None:
                if existing["registration_hash"] != record["registration_hash"]:
                    connection.rollback()
                    raise ValueError(
                        f"session_id is already bound to different sources: {record['session_id']}"
                    )
                if existing["status"] != "ACTIVE":
                    connection.rollback()
                    raise ValueError(
                        f"session is not active: {record['session_id']} ({existing['status']})"
                    )
                connection.commit()
                return False
            connection.execute(
                """INSERT INTO sessions(
                    session_id, registration_hash, slide_id, slide_path, feature_path,
                    artifact_dir, slide_fingerprint, feature_fingerprint, geometry_json,
                    status, created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                fields,
            )
            connection.commit()
            return True

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        payload["geometry"] = json.loads(payload.pop("geometry_json"))
        return payload

    def delete_session(self, session_id: str) -> None:
        """Rollback a just-created registration that has no calls."""

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            has_calls = connection.execute(
                "SELECT 1 FROM calls WHERE session_id=? LIMIT 1", (session_id,)
            ).fetchone()
            if has_calls is None:
                connection.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
            connection.commit()

    def set_session_status(self, session_id: str, status: str) -> None:
        if status not in {"ACTIVE", "CLOSING", "CLOSED"}:
            raise ValueError("invalid session status")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE sessions SET status=?, updated_at=? WHERE session_id=?",
                (status, time.time(), session_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(session_id)

    def claim_call(
        self,
        *,
        session_id: str,
        call_id: str,
        tool_name: str,
        request_hash: str,
        lease_seconds: float,
    ) -> CallClaim:
        now = time.time()
        token = uuid.uuid4().hex
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            session = connection.execute(
                "SELECT status FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if session is None:
                connection.rollback()
                raise KeyError(session_id)
            if session["status"] != "ACTIVE":
                connection.rollback()
                raise RuntimeError(f"session is not active: {session_id}")
            row = connection.execute(
                "SELECT * FROM calls WHERE session_id=? AND call_id=?",
                (session_id, call_id),
            ).fetchone()
            if row is None:
                connection.execute(
                    """INSERT INTO calls(
                        session_id, call_id, tool_name, request_hash, status, attempt,
                        lease_token, lease_expires_at, created_at, updated_at
                    ) VALUES(?,?,?,?, 'RUNNING', 1, ?, ?, ?, ?)""",
                    (
                        session_id,
                        call_id,
                        tool_name,
                        request_hash,
                        token,
                        now + lease_seconds,
                        now,
                        now,
                    ),
                )
                connection.commit()
                return CallClaim("execute", lease_token=token)
            if row["request_hash"] != request_hash or row["tool_name"] != tool_name:
                connection.commit()
                return CallClaim("conflict")
            if row["status"] in {"SUCCEEDED", "FAILED"}:
                observation = json.loads(row["observation_json"])
                connection.commit()
                return CallClaim("replay", observation=observation)
            if row["lease_expires_at"] is not None and row["lease_expires_at"] > now:
                connection.commit()
                return CallClaim("wait")
            connection.execute(
                """UPDATE calls
                   SET attempt=attempt+1, lease_token=?, lease_expires_at=?, updated_at=?
                   WHERE session_id=? AND call_id=? AND status='RUNNING'""",
                (token, now + lease_seconds, now, session_id, call_id),
            )
            connection.commit()
            return CallClaim("execute", lease_token=token)

    def renew_call(
        self,
        *,
        session_id: str,
        call_id: str,
        lease_token: str,
        lease_seconds: float,
    ) -> bool:
        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE calls SET lease_expires_at=?, updated_at=?
                   WHERE session_id=? AND call_id=? AND status='RUNNING'
                     AND lease_token=?""",
                (
                    now + lease_seconds,
                    now,
                    session_id,
                    call_id,
                    lease_token,
                ),
            )
        return cursor.rowcount == 1

    def inspect_call(self, session_id: str, call_id: str) -> CallClaim:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status, observation_json FROM calls WHERE session_id=? AND call_id=?",
                (session_id, call_id),
            ).fetchone()
        if row is None or row["status"] == "RUNNING":
            return CallClaim("wait")
        return CallClaim("replay", observation=json.loads(row["observation_json"]))

    def complete_call(
        self,
        *,
        session_id: str,
        call_id: str,
        lease_token: str,
        observation: dict[str, Any],
        observation_path: str | None,
        views: Sequence[dict[str, Any]] = (),
    ) -> None:
        now = time.time()
        terminal = "SUCCEEDED" if observation.get("ok") else "FAILED"
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                """SELECT status, lease_token FROM calls
                   WHERE session_id=? AND call_id=?""",
                (session_id, call_id),
            ).fetchone()
            if (
                current is None
                or current["status"] != "RUNNING"
                or current["lease_token"] != lease_token
            ):
                connection.rollback()
                raise LostLeaseError(f"lost call lease: {session_id}/{call_id}")
            retryable = bool(
                not observation.get("ok")
                and isinstance(observation.get("error"), dict)
                and observation["error"].get("retryable")
            )
            if retryable:
                cursor = connection.execute(
                    """UPDATE calls
                       SET lease_token=NULL, lease_expires_at=0,
                           observation_json=?, updated_at=?
                       WHERE session_id=? AND call_id=? AND status='RUNNING'
                         AND lease_token=?""",
                    (
                        json.dumps(observation, ensure_ascii=False, sort_keys=True),
                        now,
                        session_id,
                        call_id,
                        lease_token,
                    ),
                )
                if cursor.rowcount != 1:
                    connection.rollback()
                    raise LostLeaseError(f"lost call lease: {session_id}/{call_id}")
                connection.commit()
                return
            for view in views:
                connection.execute(
                    """INSERT OR REPLACE INTO views(
                        session_id, view_id, call_id, navigation_id, rank,
                        transform_json, artifact_json, ranking_json, status, created_at
                    ) VALUES(?,?,?,?,?,?,?,?, 'READY', ?)""",
                    (
                        session_id,
                        view["view_id"],
                        call_id,
                        view["navigation_id"],
                        int(view["rank"]),
                        json.dumps(view["transform"], sort_keys=True, separators=(",", ":")),
                        json.dumps(view["artifact"], sort_keys=True, separators=(",", ":")),
                        json.dumps(view["ranking"], sort_keys=True, separators=(",", ":")),
                        now,
                    ),
                )
            for artifact in observation.get("images", []):
                connection.execute(
                    """INSERT OR REPLACE INTO artifacts(
                        session_id, call_id, artifact_uri, sha256, media_type,
                        view_id, status, created_at
                    ) VALUES(?,?,?,?,?,?, 'READY', ?)""",
                    (
                        session_id,
                        call_id,
                        artifact["artifact_uri"],
                        artifact["sha256"],
                        artifact["media_type"],
                        artifact.get("view_id"),
                        now,
                    ),
                )
            cursor = connection.execute(
                """UPDATE calls SET status=?, observation_json=?, observation_path=?,
                   lease_token=NULL, lease_expires_at=NULL, updated_at=?
                   WHERE session_id=? AND call_id=? AND status='RUNNING' AND lease_token=?""",
                (
                    terminal,
                    json.dumps(observation, ensure_ascii=False, sort_keys=True),
                    observation_path,
                    now,
                    session_id,
                    call_id,
                    lease_token,
                ),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                raise LostLeaseError(f"lost call lease: {session_id}/{call_id}")
            connection.commit()

    def load_view(self, session_id: str, view_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """SELECT * FROM views
                   WHERE session_id=? AND view_id=? AND status='READY'""",
                (session_id, view_id),
            ).fetchone()
        if row is None:
            return None
        payload = dict(row)
        for key in ("transform", "artifact", "ranking"):
            payload[key] = json.loads(payload.pop(f"{key}_json"))
        return payload

    def list_expired_calls(self) -> list[tuple[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT session_id, call_id FROM calls
                   WHERE status='RUNNING' AND lease_expires_at <= ?""",
                (time.time(),),
            ).fetchall()
        return [(row["session_id"], row["call_id"]) for row in rows]
