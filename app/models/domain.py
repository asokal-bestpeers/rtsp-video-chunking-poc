"""Shared data models and UTC timestamp helpers used across the project.

Why this file exists:
    Defines clean, immutable dataclasses for streams, chunks, FFprobe results,
    temporary extracted frames, and system resource snapshots so all services
    exchange structured data instead of loose dictionaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.models.enums import ChunkStatus, FrameStatus, ProcessingStatus, StreamStatus


# ---------------------------------------------------------------------------
# UTC time helpers
# ---------------------------------------------------------------------------

def utc_now() -> datetime:
    """
    Return the current date and time in UTC.

    Returns:
        Timezone-aware `datetime` in UTC.
    """
    return datetime.now(timezone.utc)


def format_utc(dt: datetime) -> str:
    """
    Convert a datetime into a fixed-width sortable UTC ISO 8601 string.

    Keeping every timestamp in the exact same format
    (`YYYY-MM-DDTHH:MM:SS.ffffffZ`) ensures SQLite text comparisons and sorting
    behave accurately.

    Args:
        dt: Datetime object (assumed UTC if timezone-naive).

    Returns:
        Formatted UTC timestamp string ending with 'Z'.
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc(value: str) -> datetime:
    """
    Parse a stored UTC ISO 8601 timestamp string back into a datetime object.

    Args:
        value: Timestamp string read from SQLite or an API payload.

    Returns:
        Timezone-aware `datetime` in UTC.
    """
    normalized = value.replace("Z", "+00:00") if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Encoding, stream, and chunk records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EncodingConfig:
    """Snapshot of FFmpeg `libx264` encoding settings for one camera stream.

    Passed to FFmpegRecorder and stored alongside stream metadata so we know
    exactly which encoding profile produced each chunk.
    """

    video_codec: str = "libx264"
    preset: str = "veryfast"
    crf: int = 23
    pix_fmt: str = "yuv420p"
    threads: int = 2
    keyframe_interval_sec: int = 5
    target_segment_sec: int = 5
    maxrate: str | None = None
    bufsize: str | None = None


@dataclass(frozen=True)
class StreamRecord:
    """Persisted metadata record for one camera RTSP recording session.

    Stored in the SQLite `streams` table and returned by StreamManager.
    """

    stream_id: str
    camera_id: str
    redacted_rtsp_url: str        # Always masked — never stores raw passwords
    status: StreamStatus
    video_codec: str
    preset: str
    crf: int
    threads: int
    keyframe_interval_sec: float
    target_segment_sec: float
    next_sequence_number: int     # Next chunk number to write (1, 2, 3, ...)
    reconnect_attempts: int
    ffmpeg_pid: int | None
    encoding_speed: float | None  # >= 1.0 means keeping up with live video
    encoder_fps: float | None
    started_at: datetime
    stopped_at: datetime | None
    last_error: str | None        # Always redacted before saving
    updated_at: datetime


@dataclass(frozen=True)
class ChunkRecord:
    """Persisted UTC metadata for one finalized (or quarantined) MP4 chunk.

    Stored in the SQLite `chunks` table by ChunkFinalizer.
    """

    chunk_id: str
    stream_id: str
    camera_id: str
    sequence_number: int          # Strictly increasing per camera
    file_path: str                # Relative path inside recordings/
    start_timestamp: datetime
    end_timestamp: datetime
    actual_duration_sec: float    # Measured by FFprobe (may be ~5s, not exact)
    duration_delta_sec: float     # actual_duration_sec - target_segment_sec
    file_size_bytes: int
    width: int | None
    height: int | None
    fps: float | None
    output_codec: str | None      # e.g. 'h264'
    pix_fmt: str | None           # e.g. 'yuv420p'
    is_partial: bool              # True if shorter due to stop/disconnect
    status: ChunkStatus
    processing_status: ProcessingStatus
    created_at: datetime


@dataclass(frozen=True)
class ProbeResult:
    """Validation result returned by FFprobe after checking a video chunk."""

    valid: bool
    duration_sec: float = 0.0
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    codec: str | None = None
    pix_fmt: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Temporary extracted frame records (3-minute retention)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExtractedFrameRecord:
    """Persisted metadata for one temporary JPEG frame pulled from a chunk.

    Stored in the SQLite `extracted_frames` table to support restart-safe
    3-minute automatic expiration.
    """

    frame_id: str
    extraction_id: str            # Groups frames from the same API call
    chunk_id: str
    camera_id: str
    frame_index: int              # Position inside the MP4 chunk (0, 1, 2, ...)
    pts_ms: float | None          # Timestamp inside the chunk in milliseconds
    frame_timestamp: datetime     # Estimated real-world UTC time of this frame
    file_path: str                # Relative path inside temp_frames/
    file_size_bytes: int
    width: int | None
    height: int | None
    created_at: datetime
    expires_at: datetime          # Cleanup deletes the file after this UTC time
    status: FrameStatus
    active_readers: int = 0       # >0 pauses deletion while frame is being read
    lease_until: datetime | None = None
    delete_attempts: int = 0
    last_delete_error: str | None = None
    deleted_at: datetime | None = None


@dataclass(frozen=True)
class ExtractionResult:
    """Summary returned after extracting a batch of frames from one chunk."""

    extraction_id: str
    chunk_id: str
    camera_id: str
    created_at: datetime
    expires_at: datetime
    frames: list[ExtractedFrameRecord] = field(default_factory=list)


# ---------------------------------------------------------------------------
# System health snapshots
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HostMetrics:
    """Point-in-time CPU, RAM, and load snapshot for the host machine."""

    cpu_percent: float
    ram_total_mb: float
    ram_available_mb: float
    ram_percent: float
    cpu_count: int
    load_avg_1m: float | None = None


@dataclass(frozen=True)
class ProcessMetrics:
    """Point-in-time CPU and RAM snapshot for one subprocess (e.g. FFmpeg)."""

    pid: int
    cpu_percent: float
    rss_mb: float                 # Resident memory usage in megabytes
    status: str
