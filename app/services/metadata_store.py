"""SQLite (WAL mode) metadata repository for streams, chunks, and temp frames.

Why this file exists:
    Stores all camera stream states, completed MP4 chunk metadata, and
    temporary frame expiration records in one lightweight embedded database
    with zero external infrastructure (no Redis, Celery, or Postgres).

How async safety works:
    Uses Python's built-in `sqlite3` inside `asyncio.to_thread()` so FastAPI's
    event loop never pauses on disk I/O. One `asyncio.Lock` serializes writes
    to prevent "database is locked" errors while WAL mode allows concurrent reads.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, TypeVar

from app.models.domain import (
    ChunkRecord,
    ExtractedFrameRecord,
    StreamRecord,
    format_utc,
    parse_utc,
    utc_now,
)
from app.models.enums import (
    ACTIVE_STREAM_STATUSES,
    ChunkStatus,
    FrameStatus,
    ProcessingStatus,
    StreamStatus,
)
from app.utils.redaction import redact_text

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Build SQL tuple string like: 'starting', 'running', 'reconnecting', ...
_ACTIVE_STATUS_SQL = ", ".join(f"'{status.value}'" for status in ACTIVE_STREAM_STATUSES)

_SCHEMA_SQL = f"""
-- One row per camera recording session.
CREATE TABLE IF NOT EXISTS streams (
    stream_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    redacted_rtsp_url TEXT NOT NULL,
    status TEXT NOT NULL,
    video_codec TEXT NOT NULL,
    preset TEXT NOT NULL,
    crf INTEGER NOT NULL,
    threads INTEGER NOT NULL,
    keyframe_interval_sec REAL NOT NULL,
    target_segment_sec REAL NOT NULL,
    next_sequence_number INTEGER NOT NULL DEFAULT 1,
    reconnect_attempts INTEGER NOT NULL DEFAULT 0,
    ffmpeg_pid INTEGER,
    encoding_speed REAL,
    encoder_fps REAL,
    started_at TEXT NOT NULL,
    stopped_at TEXT,
    last_error TEXT,
    updated_at TEXT NOT NULL
);

-- Database rule: allow at most ONE active stream per camera at a time.
CREATE UNIQUE INDEX IF NOT EXISTS idx_streams_one_active_per_camera
ON streams (camera_id)
WHERE status IN ({_ACTIVE_STATUS_SQL});

CREATE INDEX IF NOT EXISTS idx_streams_camera_started
ON streams (camera_id, started_at);

-- One row per finalized (or quarantined) MP4 video chunk.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    stream_id TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    sequence_number INTEGER NOT NULL,
    file_path TEXT NOT NULL,
    start_timestamp TEXT NOT NULL,
    end_timestamp TEXT NOT NULL,
    actual_duration_sec REAL NOT NULL,
    duration_delta_sec REAL NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    fps REAL,
    output_codec TEXT,
    pix_fmt TEXT,
    is_partial INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    processing_status TEXT NOT NULL DEFAULT 'unprocessed',
    created_at TEXT NOT NULL,
    FOREIGN KEY (stream_id) REFERENCES streams(stream_id),
    UNIQUE (camera_id, sequence_number)
);

CREATE INDEX IF NOT EXISTS idx_chunks_stream_status_seq
ON chunks (stream_id, status, sequence_number);

CREATE INDEX IF NOT EXISTS idx_chunks_camera_start
ON chunks (camera_id, start_timestamp);

-- One row per temporary JPEG frame (auto-deleted after expires_at).
CREATE TABLE IF NOT EXISTS extracted_frames (
    frame_id TEXT PRIMARY KEY,
    extraction_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    pts_ms REAL,
    frame_timestamp TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    status TEXT NOT NULL,
    active_readers INTEGER NOT NULL DEFAULT 0,
    lease_until TEXT,
    delete_attempts INTEGER NOT NULL DEFAULT 0,
    last_delete_error TEXT,
    deleted_at TEXT,
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_frames_status_expires
ON extracted_frames (status, expires_at);

CREATE INDEX IF NOT EXISTS idx_frames_chunk_status_idx
ON extracted_frames (chunk_id, status, frame_index);

CREATE INDEX IF NOT EXISTS idx_frames_extraction_idx
ON extracted_frames (extraction_id, frame_index);
"""


# ---------------------------------------------------------------------------
# Custom database errors
# ---------------------------------------------------------------------------

class DatabaseError(RuntimeError):
    """Base error raised for SQLite read or write failures."""


class DuplicateActiveStreamError(DatabaseError):
    """Raised when attempting to create a second active stream for one camera."""


class DuplicateChunkError(DatabaseError):
    """Raised when inserting a duplicate chunk ID or (camera_id, sequence_number)."""


# ---------------------------------------------------------------------------
# Row conversion helpers
# ---------------------------------------------------------------------------

def _row_to_stream(row: sqlite3.Row) -> StreamRecord:
    """Convert a SQLite row from `streams` into a `StreamRecord`."""
    return StreamRecord(
        stream_id=row["stream_id"],
        camera_id=row["camera_id"],
        redacted_rtsp_url=row["redacted_rtsp_url"],
        status=StreamStatus(row["status"]),
        video_codec=row["video_codec"],
        preset=row["preset"],
        crf=int(row["crf"]),
        threads=int(row["threads"]),
        keyframe_interval_sec=float(row["keyframe_interval_sec"]),
        target_segment_sec=float(row["target_segment_sec"]),
        next_sequence_number=int(row["next_sequence_number"]),
        reconnect_attempts=int(row["reconnect_attempts"]),
        ffmpeg_pid=int(row["ffmpeg_pid"]) if row["ffmpeg_pid"] is not None else None,
        encoding_speed=(
            float(row["encoding_speed"]) if row["encoding_speed"] is not None else None
        ),
        encoder_fps=float(row["encoder_fps"]) if row["encoder_fps"] is not None else None,
        started_at=parse_utc(row["started_at"]),
        stopped_at=parse_utc(row["stopped_at"]) if row["stopped_at"] else None,
        last_error=row["last_error"],
        updated_at=parse_utc(row["updated_at"]),
    )


def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    """Convert a SQLite row from `chunks` into a `ChunkRecord`."""
    return ChunkRecord(
        chunk_id=row["chunk_id"],
        stream_id=row["stream_id"],
        camera_id=row["camera_id"],
        sequence_number=int(row["sequence_number"]),
        file_path=row["file_path"],
        start_timestamp=parse_utc(row["start_timestamp"]),
        end_timestamp=parse_utc(row["end_timestamp"]),
        actual_duration_sec=float(row["actual_duration_sec"]),
        duration_delta_sec=float(row["duration_delta_sec"]),
        file_size_bytes=int(row["file_size_bytes"]),
        width=int(row["width"]) if row["width"] is not None else None,
        height=int(row["height"]) if row["height"] is not None else None,
        fps=float(row["fps"]) if row["fps"] is not None else None,
        output_codec=row["output_codec"],
        pix_fmt=row["pix_fmt"],
        is_partial=bool(row["is_partial"]),
        status=ChunkStatus(row["status"]),
        processing_status=ProcessingStatus(row["processing_status"]),
        created_at=parse_utc(row["created_at"]),
    )


def _row_to_frame(row: sqlite3.Row) -> ExtractedFrameRecord:
    """Convert a SQLite row from `extracted_frames` into an `ExtractedFrameRecord`."""
    return ExtractedFrameRecord(
        frame_id=row["frame_id"],
        extraction_id=row["extraction_id"],
        chunk_id=row["chunk_id"],
        camera_id=row["camera_id"],
        frame_index=int(row["frame_index"]),
        pts_ms=float(row["pts_ms"]) if row["pts_ms"] is not None else None,
        frame_timestamp=parse_utc(row["frame_timestamp"]),
        file_path=row["file_path"],
        file_size_bytes=int(row["file_size_bytes"]),
        width=int(row["width"]) if row["width"] is not None else None,
        height=int(row["height"]) if row["height"] is not None else None,
        created_at=parse_utc(row["created_at"]),
        expires_at=parse_utc(row["expires_at"]),
        status=FrameStatus(row["status"]),
        active_readers=int(row["active_readers"]),
        lease_until=parse_utc(row["lease_until"]) if row["lease_until"] else None,
        delete_attempts=int(row["delete_attempts"]),
        last_delete_error=row["last_delete_error"],
        deleted_at=parse_utc(row["deleted_at"]) if row["deleted_at"] else None,
    )


# ---------------------------------------------------------------------------
# Main SQLite repository
# ---------------------------------------------------------------------------

class MetadataStore:
    """Async-friendly SQLite repository backed by WAL mode and a write lock.

    Manages CRUD queries for streams, completed/quarantined chunks, and
    temporary extracted frame expiration tracking.
    """

    def __init__(self, database_path: str | Path) -> None:
        """
        Initialize the repository pointing to a SQLite database file.

        Args:
            database_path: Path to `metadata.db`.
        """
        self.database_path = Path(database_path).resolve()
        # Keep writes lined up one at a time to avoid "database is locked" errors.
        self._write_lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        """
        Open a short-lived SQLite connection with WAL and foreign keys enabled.

        Returns:
            Configured `sqlite3.Connection`.
        """
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.database_path), timeout=5.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL;")   # Reads work alongside writes
        connection.execute("PRAGMA foreign_keys=ON;")    # Enforce table relationships
        connection.execute("PRAGMA busy_timeout=5000;")  # Wait up to 5s if briefly busy
        return connection

    async def _run_read(self, operation: Callable[[sqlite3.Connection], T]) -> T:
        """Execute a read query off the event loop in a worker thread."""
        def _execute() -> T:
            try:
                connection = self._connect()
                try:
                    return operation(connection)
                finally:
                    connection.close()
            except sqlite3.Error as exc:
                logger.error("SQLite read operation failed. error_type=%s", type(exc).__name__)
                raise DatabaseError(f"SQLite read error: {exc}") from exc

        return await asyncio.to_thread(_execute)

    async def _run_write(self, operation: Callable[[sqlite3.Connection], T]) -> T:
        """Execute a write transaction sequentially in a worker thread."""
        async with self._write_lock:
            def _execute() -> T:
                try:
                    connection = self._connect()
                    try:
                        with connection:  # Auto-commits on success, rolls back on error.
                            return operation(connection)
                    finally:
                        connection.close()
                except sqlite3.IntegrityError:
                    # Preserve IntegrityError so callers can map duplicate constraints.
                    raise
                except sqlite3.Error as exc:
                    logger.error("SQLite write operation failed. error_type=%s", type(exc).__name__)
                    raise DatabaseError(f"SQLite write error: {exc}") from exc

            return await asyncio.to_thread(_execute)

    async def initialize(self) -> None:
        """Create tables, unique constraints, and indexes if they do not exist."""
        await self._run_write(lambda conn: conn.executescript(_SCHEMA_SQL))
        logger.info("SQLite metadata store initialized. file_path=%s", self.database_path)

    # --- Stream records ---

    async def create_stream(self, stream: StreamRecord) -> StreamRecord:
        """
        Insert a new camera stream record.

        Args:
            stream: Stream metadata record to save (URL must already be redacted).

        Returns:
            The saved `StreamRecord`.

        Raises:
            DuplicateActiveStreamError: If the camera already has an active stream.
        """
        def _op(conn: sqlite3.Connection) -> StreamRecord:
            conn.execute(
                """
                INSERT INTO streams (
                    stream_id, camera_id, redacted_rtsp_url, status,
                    video_codec, preset, crf, threads,
                    keyframe_interval_sec, target_segment_sec,
                    next_sequence_number, reconnect_attempts, ffmpeg_pid,
                    encoding_speed, encoder_fps,
                    started_at, stopped_at, last_error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stream.stream_id,
                    stream.camera_id,
                    redact_text(stream.redacted_rtsp_url),
                    stream.status.value,
                    stream.video_codec,
                    stream.preset,
                    stream.crf,
                    stream.threads,
                    stream.keyframe_interval_sec,
                    stream.target_segment_sec,
                    stream.next_sequence_number,
                    stream.reconnect_attempts,
                    stream.ffmpeg_pid,
                    stream.encoding_speed,
                    stream.encoder_fps,
                    format_utc(stream.started_at),
                    format_utc(stream.stopped_at) if stream.stopped_at else None,
                    redact_text(stream.last_error) if stream.last_error else None,
                    format_utc(stream.updated_at),
                ),
            )
            return stream

        try:
            saved = await self._run_write(_op)
        except sqlite3.IntegrityError as exc:
            logger.warning(
                "Blocked duplicate active stream in database. camera_id=%s stream_id=%s",
                stream.camera_id,
                stream.stream_id,
            )
            raise DuplicateActiveStreamError(
                f"Active stream already exists for camera '{stream.camera_id}'"
            ) from exc

        logger.info(
            "Created stream record. camera_id=%s stream_id=%s status=%s",
            stream.camera_id,
            stream.stream_id,
            stream.status.value,
        )
        return saved

    async def get_stream(self, stream_id: str) -> StreamRecord | None:
        """
        Fetch one stream record by ID.

        Args:
            stream_id: Unique stream session identifier.

        Returns:
            Matching `StreamRecord`, or `None` if not found.
        """
        def _op(conn: sqlite3.Connection) -> StreamRecord | None:
            row = conn.execute(
                "SELECT * FROM streams WHERE stream_id = ?",
                (stream_id,),
            ).fetchone()
            return _row_to_stream(row) if row else None

        return await self._run_read(_op)

    async def get_active_stream_for_camera(self, camera_id: str) -> StreamRecord | None:
        """
        Return the currently active stream record for a camera, if any.

        Args:
            camera_id: Camera identifier.

        Returns:
            Active `StreamRecord`, or `None` if the camera is idle.
        """
        def _op(conn: sqlite3.Connection) -> StreamRecord | None:
            row = conn.execute(
                f"""
                SELECT * FROM streams
                WHERE camera_id = ? AND status IN ({_ACTIVE_STATUS_SQL})
                LIMIT 1
                """,
                (camera_id,),
            ).fetchone()
            return _row_to_stream(row) if row else None

        return await self._run_read(_op)

    async def list_streams(self, status: StreamStatus | None = None) -> list[StreamRecord]:
        """
        List all streams ordered newest-first, optionally filtered by status.

        Args:
            status: Optional `StreamStatus` filter.

        Returns:
            List of matching `StreamRecord` objects.
        """
        def _op(conn: sqlite3.Connection) -> list[StreamRecord]:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM streams WHERE status = ? ORDER BY started_at DESC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM streams ORDER BY started_at DESC"
                ).fetchall()
            return [_row_to_stream(row) for row in rows]

        return await self._run_read(_op)

    async def update_stream_status(
        self,
        stream_id: str,
        status: StreamStatus,
        *,
        ffmpeg_pid: int | None = None,
        update_pid: bool = False,
        reconnect_attempts: int | None = None,
        last_error: str | None = None,
        stopped_at: datetime | None = None,
    ) -> None:
        """
        Update a stream's lifecycle status and optional diagnostic fields.

        Args:
            stream_id: Unique stream session identifier.
            status: New `StreamStatus`.
            ffmpeg_pid: New PID value (applied only when `update_pid=True`).
            update_pid: Set True to overwrite `ffmpeg_pid` (including setting None).
            reconnect_attempts: Optional updated reconnect counter.
            last_error: Optional error summary (redacted before saving).
            stopped_at: Optional UTC stop timestamp.
        """
        now_str = format_utc(utc_now())
        assignments = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status.value, now_str]

        if update_pid:
            assignments.append("ffmpeg_pid = ?")
            params.append(ffmpeg_pid)
        if reconnect_attempts is not None:
            assignments.append("reconnect_attempts = ?")
            params.append(reconnect_attempts)
        if last_error is not None:
            assignments.append("last_error = ?")
            params.append(redact_text(last_error))
        if stopped_at is not None:
            assignments.append("stopped_at = ?")
            params.append(format_utc(stopped_at))

        params.append(stream_id)
        sql = f"UPDATE streams SET {', '.join(assignments)} WHERE stream_id = ?"
        await self._run_write(lambda conn: conn.execute(sql, params))
        logger.debug(
            "Updated stream status. stream_id=%s status=%s pid_updated=%s",
            stream_id,
            status.value,
            update_pid,
        )

    async def update_stream_encoding_metrics(
        self,
        stream_id: str,
        *,
        encoding_speed: float | None,
        encoder_fps: float | None,
    ) -> None:
        """
        Save the latest live FFmpeg encoding speed (e.g. 1.0x) and FPS.

        Args:
            stream_id: Unique stream session identifier.
            encoding_speed: Encoding speed relative to real time (`>= 1.0` keeps up).
            encoder_fps: Current FFmpeg encoding frames per second.
        """
        now_str = format_utc(utc_now())
        await self._run_write(
            lambda conn: conn.execute(
                """
                UPDATE streams
                SET encoding_speed = ?, encoder_fps = ?, updated_at = ?
                WHERE stream_id = ?
                """,
                (encoding_speed, encoder_fps, now_str, stream_id),
            )
        )

    async def set_next_sequence_number(self, stream_id: str, next_seq: int) -> None:
        """
        Persist the next monotonic chunk sequence number for a stream.

        Args:
            stream_id: Unique stream session identifier.
            next_seq: Next integer sequence number to use on reconnect/restart.
        """
        now_str = format_utc(utc_now())
        await self._run_write(
            lambda conn: conn.execute(
                """
                UPDATE streams
                SET next_sequence_number = ?, updated_at = ?
                WHERE stream_id = ?
                """,
                (next_seq, now_str, stream_id),
            )
        )

    # --- Video chunk records (permanent MP4 chunks) ---

    async def create_chunk(self, chunk: ChunkRecord) -> ChunkRecord:
        """
        Insert metadata for one finalized or quarantined MP4 chunk.

        Args:
            chunk: Chunk metadata record to store.

        Returns:
            The saved `ChunkRecord`.

        Raises:
            DuplicateChunkError: If `chunk_id` or `(camera_id, sequence_number)` exists.
        """
        def _op(conn: sqlite3.Connection) -> ChunkRecord:
            conn.execute(
                """
                INSERT INTO chunks (
                    chunk_id, stream_id, camera_id, sequence_number, file_path,
                    start_timestamp, end_timestamp, actual_duration_sec,
                    duration_delta_sec, file_size_bytes, width, height, fps,
                    output_codec, pix_fmt, is_partial, status,
                    processing_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk.chunk_id,
                    chunk.stream_id,
                    chunk.camera_id,
                    chunk.sequence_number,
                    chunk.file_path,
                    format_utc(chunk.start_timestamp),
                    format_utc(chunk.end_timestamp),
                    chunk.actual_duration_sec,
                    chunk.duration_delta_sec,
                    chunk.file_size_bytes,
                    chunk.width,
                    chunk.height,
                    chunk.fps,
                    chunk.output_codec,
                    chunk.pix_fmt,
                    int(chunk.is_partial),
                    chunk.status.value,
                    chunk.processing_status.value,
                    format_utc(chunk.created_at),
                ),
            )
            return chunk

        try:
            saved = await self._run_write(_op)
        except sqlite3.IntegrityError as exc:
            logger.debug(
                "Duplicate chunk skipped by DB constraint. camera_id=%s chunk_id=%s chunk_sequence=%d",
                chunk.camera_id,
                chunk.chunk_id,
                chunk.sequence_number,
            )
            raise DuplicateChunkError(
                f"Duplicate chunk '{chunk.chunk_id}' or sequence "
                f"({chunk.camera_id}, {chunk.sequence_number})"
            ) from exc

        logger.debug(
            "Saved chunk metadata. camera_id=%s stream_id=%s chunk_id=%s status=%s",
            chunk.camera_id,
            chunk.stream_id,
            chunk.chunk_id,
            chunk.status.value,
        )
        return saved

    async def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        """
        Fetch one chunk record by its identifier.

        Args:
            chunk_id: Canonical chunk ID (e.g. 'camera_001_000001').

        Returns:
            Matching `ChunkRecord`, or `None` if not found.
        """
        def _op(conn: sqlite3.Connection) -> ChunkRecord | None:
            row = conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            return _row_to_chunk(row) if row else None

        return await self._run_read(_op)

    async def list_chunks_for_stream(
        self,
        stream_id: str,
        *,
        status: ChunkStatus = ChunkStatus.READY,
        after_sequence: int = 0,
        limit: int = 50,
    ) -> list[ChunkRecord]:
        """
        List chunks for a stream in strict chronological order (oldest first).

        Args:
            stream_id: Stream session identifier.
            status: Chunk status filter (defaults to `ChunkStatus.READY`).
            after_sequence: Return only chunks with sequence number strictly greater.
            limit: Maximum number of rows to return.

        Returns:
            Ordered list of `ChunkRecord` objects.
        """
        def _op(conn: sqlite3.Connection) -> list[ChunkRecord]:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE stream_id = ? AND status = ? AND sequence_number > ?
                ORDER BY sequence_number ASC
                LIMIT ?
                """,
                (stream_id, status.value, after_sequence, limit),
            ).fetchall()
            return [_row_to_chunk(row) for row in rows]

        return await self._run_read(_op)

    async def count_ready_chunks(self, stream_id: str) -> int:
        """
        Count how many ready chunks belong to a stream.

        Args:
            stream_id: Stream session identifier.

        Returns:
            Number of `READY` chunks for this stream.
        """
        def _op(conn: sqlite3.Connection) -> int:
            row = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE stream_id = ? AND status = ?",
                (stream_id, ChunkStatus.READY.value),
            ).fetchone()
            return int(row[0]) if row else 0

        return await self._run_read(_op)

    async def get_latest_ready_chunk(self, stream_id: str) -> ChunkRecord | None:
        """
        Return the most recent `READY` chunk for a stream.

        Args:
            stream_id: Stream session identifier.

        Returns:
            Newest `ChunkRecord`, or `None` if no chunks are ready yet.
        """
        def _op(conn: sqlite3.Connection) -> ChunkRecord | None:
            row = conn.execute(
                """
                SELECT * FROM chunks
                WHERE stream_id = ? AND status = ?
                ORDER BY sequence_number DESC
                LIMIT 1
                """,
                (stream_id, ChunkStatus.READY.value),
            ).fetchone()
            return _row_to_chunk(row) if row else None

        return await self._run_read(_op)

    async def get_max_sequence_number(self, camera_id: str) -> int:
        """
        Return the highest chunk sequence number recorded for a camera.

        Args:
            camera_id: Camera identifier.

        Returns:
            Highest integer sequence number, or `0` if the camera has no chunks yet.
        """
        def _op(conn: sqlite3.Connection) -> int:
            row = conn.execute(
                "SELECT MAX(sequence_number) FROM chunks WHERE camera_id = ?",
                (camera_id,),
            ).fetchone()
            return int(row[0]) if row and row[0] is not None else 0

        return await self._run_read(_op)

    async def update_chunk_status(
        self,
        chunk_id: str,
        status: ChunkStatus,
        *,
        processing_status: ProcessingStatus | None = None,
    ) -> None:
        """
        Update a chunk's availability status and optional processing status.

        Args:
            chunk_id: Canonical chunk identifier.
            status: New `ChunkStatus`.
            processing_status: Optional new `ProcessingStatus`.
        """
        if processing_status is not None:
            await self._run_write(
                lambda conn: conn.execute(
                    "UPDATE chunks SET status = ?, processing_status = ? WHERE chunk_id = ?",
                    (status.value, processing_status.value, chunk_id),
                )
            )
        else:
            await self._run_write(
                lambda conn: conn.execute(
                    "UPDATE chunks SET status = ? WHERE chunk_id = ?",
                    (status.value, chunk_id),
                )
            )

    # --- Temporary extracted frame records (3-minute expiration & cleanup) ---

    async def create_extracted_frames(self, frames: list[ExtractedFrameRecord]) -> None:
        """
        Bulk-insert a batch of extracted frame records inside one transaction.

        Args:
            frames: List of `ExtractedFrameRecord` items to persist.
        """
        if not frames:
            return

        def _op(conn: sqlite3.Connection) -> None:
            conn.executemany(
                """
                INSERT INTO extracted_frames (
                    frame_id, extraction_id, chunk_id, camera_id,
                    frame_index, pts_ms, frame_timestamp, file_path,
                    file_size_bytes, width, height, created_at, expires_at,
                    status, active_readers, lease_until,
                    delete_attempts, last_delete_error, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        frame.frame_id,
                        frame.extraction_id,
                        frame.chunk_id,
                        frame.camera_id,
                        frame.frame_index,
                        frame.pts_ms,
                        format_utc(frame.frame_timestamp),
                        frame.file_path,
                        frame.file_size_bytes,
                        frame.width,
                        frame.height,
                        format_utc(frame.created_at),
                        format_utc(frame.expires_at),
                        frame.status.value,
                        frame.active_readers,
                        format_utc(frame.lease_until) if frame.lease_until else None,
                        frame.delete_attempts,
                        frame.last_delete_error,
                        format_utc(frame.deleted_at) if frame.deleted_at else None,
                    )
                    for frame in frames
                ],
            )

        await self._run_write(_op)

    async def get_frame(self, frame_id: str) -> ExtractedFrameRecord | None:
        """
        Fetch one extracted frame record by ID (even if expired or deleted).

        Args:
            frame_id: Unique frame identifier.

        Returns:
            Matching `ExtractedFrameRecord`, or `None` if unknown.
        """
        def _op(conn: sqlite3.Connection) -> ExtractedFrameRecord | None:
            row = conn.execute(
                "SELECT * FROM extracted_frames WHERE frame_id = ?",
                (frame_id,),
            ).fetchone()
            return _row_to_frame(row) if row else None

        return await self._run_read(_op)

    async def list_active_frames_for_chunk(
        self,
        chunk_id: str,
        *,
        extraction_id: str | None = None,
        now: datetime | None = None,
    ) -> list[ExtractedFrameRecord]:
        """
        Return only unexpired, `READY` extracted frames for a chunk.

        Args:
            chunk_id: Chunk identifier.
            extraction_id: Optional batch filter.
            now: Optional UTC reference time (defaults to current UTC time).

        Returns:
            List of active `ExtractedFrameRecord` items.
        """
        now_str = format_utc(now or utc_now())

        def _op(conn: sqlite3.Connection) -> list[ExtractedFrameRecord]:
            if extraction_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM extracted_frames
                    WHERE chunk_id = ? AND extraction_id = ?
                      AND status = ? AND expires_at > ?
                    ORDER BY frame_index ASC
                    """,
                    (chunk_id, extraction_id, FrameStatus.READY.value, now_str),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM extracted_frames
                    WHERE chunk_id = ? AND status = ? AND expires_at > ?
                    ORDER BY created_at DESC, frame_index ASC
                    """,
                    (chunk_id, FrameStatus.READY.value, now_str),
                ).fetchall()
            return [_row_to_frame(row) for row in rows]

        return await self._run_read(_op)

    async def acquire_frame_reader_lease(
        self,
        frame_id: str,
        *,
        lease_seconds: int = 30,
        now: datetime | None = None,
    ) -> ExtractedFrameRecord | None:
        """
        Increment `active_readers` on an unexpired frame so cleanup waits.

        Args:
            frame_id: Unique frame identifier.
            lease_seconds: Safety lease duration so crashed readers don't pin files forever.
            now: Optional UTC reference time.

        Returns:
            Updated `ExtractedFrameRecord` if lease succeeded, else `None`.
        """
        current = now or utc_now()
        now_str = format_utc(current)
        lease_str = format_utc(current + timedelta(seconds=lease_seconds))

        def _op(conn: sqlite3.Connection) -> ExtractedFrameRecord | None:
            cursor = conn.execute(
                """
                UPDATE extracted_frames
                SET active_readers = active_readers + 1,
                    lease_until = CASE
                        WHEN lease_until IS NULL OR lease_until < ? THEN ?
                        ELSE lease_until
                    END
                WHERE frame_id = ? AND status = ? AND expires_at > ?
                """,
                (lease_str, lease_str, frame_id, FrameStatus.READY.value, now_str),
            )
            if cursor.rowcount != 1:
                return None

            row = conn.execute(
                "SELECT * FROM extracted_frames WHERE frame_id = ?",
                (frame_id,),
            ).fetchone()
            return _row_to_frame(row) if row else None

        return await self._run_write(_op)

    async def release_frame_reader_lease(self, frame_id: str) -> None:
        """
        Decrement `active_readers` after a reader finishes sending a frame.

        Args:
            frame_id: Unique frame identifier.
        """
        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                UPDATE extracted_frames
                SET active_readers = CASE
                        WHEN active_readers > 0 THEN active_readers - 1
                        ELSE 0
                    END,
                    lease_until = CASE
                        WHEN active_readers <= 1 THEN NULL
                        ELSE lease_until
                    END
                WHERE frame_id = ?
                """,
                (frame_id,),
            )

        await self._run_write(_op)

    async def list_expired_frames_for_cleanup(
        self,
        *,
        limit: int = 200,
        now: datetime | None = None,
    ) -> list[ExtractedFrameRecord]:
        """
        Find extracted frames whose retention time has passed.

        Args:
            limit: Maximum number of records returned in one cleanup sweep.
            now: Optional UTC reference time.

        Returns:
            List of expired `ExtractedFrameRecord` items ordered oldest-expiry first.
        """
        now_str = format_utc(now or utc_now())

        def _op(conn: sqlite3.Connection) -> list[ExtractedFrameRecord]:
            rows = conn.execute(
                """
                SELECT * FROM extracted_frames
                WHERE expires_at <= ?
                  AND status IN (?, ?, ?)
                ORDER BY expires_at ASC
                LIMIT ?
                """,
                (
                    now_str,
                    FrameStatus.READY.value,
                    FrameStatus.EXPIRED.value,
                    FrameStatus.DELETE_FAILED.value,
                    limit,
                ),
            ).fetchall()
            return [_row_to_frame(row) for row in rows]

        return await self._run_read(_op)

    async def mark_frame_expired(self, frame_id: str) -> None:
        """
        Mark a frame expired so no new readers start while waiting for deletion.

        Args:
            frame_id: Unique frame identifier.
        """
        await self._run_write(
            lambda conn: conn.execute(
                """
                UPDATE extracted_frames
                SET status = ?
                WHERE frame_id = ? AND status = ?
                """,
                (FrameStatus.EXPIRED.value, frame_id, FrameStatus.READY.value),
            )
        )

    async def claim_frame_for_deletion(
        self,
        frame_id: str,
        *,
        now: datetime | None = None,
    ) -> bool:
        """
        Atomically claim an expired frame so two cleanup tasks never delete it together.

        Args:
            frame_id: Unique frame identifier.
            now: Optional UTC reference time.

        Returns:
            True if this caller won the claim, False otherwise.
        """
        now_str = format_utc(now or utc_now())

        def _op(conn: sqlite3.Connection) -> bool:
            cursor = conn.execute(
                """
                UPDATE extracted_frames
                SET status = ?
                WHERE frame_id = ?
                  AND expires_at <= ?
                  AND status IN (?, ?, ?)
                  AND (active_readers = 0 OR lease_until IS NULL OR lease_until <= ?)
                """,
                (
                    FrameStatus.DELETING.value,
                    frame_id,
                    now_str,
                    FrameStatus.READY.value,
                    FrameStatus.EXPIRED.value,
                    FrameStatus.DELETE_FAILED.value,
                    now_str,
                ),
            )
            return cursor.rowcount == 1

        return await self._run_write(_op)

    async def mark_frame_deleted(self, frame_id: str, *, now: datetime | None = None) -> None:
        """
        Record that a temporary frame file has been deleted from disk.

        Args:
            frame_id: Unique frame identifier.
            now: Optional UTC reference time.
        """
        now_str = format_utc(now or utc_now())
        await self._run_write(
            lambda conn: conn.execute(
                """
                UPDATE extracted_frames
                SET status = ?, deleted_at = ?, active_readers = 0,
                    lease_until = NULL, last_delete_error = NULL
                WHERE frame_id = ?
                """,
                (FrameStatus.DELETED.value, now_str, frame_id),
            )
        )

    async def mark_frame_delete_failed(self, frame_id: str, error: str) -> None:
        """
        Save a failed deletion attempt so cleanup retries on future sweeps.

        Args:
            frame_id: Unique frame identifier.
            error: Failure reason (redacted before saving).
        """
        sanitized = redact_text(error)
        await self._run_write(
            lambda conn: conn.execute(
                """
                UPDATE extracted_frames
                SET status = ?,
                    delete_attempts = delete_attempts + 1,
                    last_delete_error = ?
                WHERE frame_id = ?
                """,
                (FrameStatus.DELETE_FAILED.value, sanitized, frame_id),
            )
        )

    async def reset_stuck_leases_and_claims(self, *, now: datetime | None = None) -> int:
        """
        Reset stale reader leases and stuck `deleting` rows after an app restart.

        Args:
            now: Optional UTC reference time.

        Returns:
            Total number of rows reset.
        """
        now_str = format_utc(now or utc_now())

        def _op(conn: sqlite3.Connection) -> int:
            # No readers exist right after restart, so clear all active reader counts.
            cleared_leases = conn.execute(
                """
                UPDATE extracted_frames
                SET active_readers = 0, lease_until = NULL
                WHERE active_readers > 0 OR lease_until IS NOT NULL
                """
            )
            # Move interrupted 'deleting' rows back to 'expired' or 'ready' by time.
            reset_claims = conn.execute(
                """
                UPDATE extracted_frames
                SET status = CASE WHEN expires_at <= ? THEN ? ELSE ? END
                WHERE status = ?
                """,
                (
                    now_str,
                    FrameStatus.EXPIRED.value,
                    FrameStatus.READY.value,
                    FrameStatus.DELETING.value,
                ),
            )
            return cleared_leases.rowcount + reset_claims.rowcount

        return await self._run_write(_op)
