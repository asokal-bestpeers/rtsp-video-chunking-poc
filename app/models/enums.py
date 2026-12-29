"""Shared status enums used across streams, video chunks, and extracted frames.

Why this file exists:
    Replaces raw strings like "running" or "ready" with typed enums so typos
    are caught immediately and every service agrees on valid lifecycle states.
"""

from enum import Enum


class StreamStatus(str, Enum):
    """Lifecycle states of a camera's RTSP recording stream.

    Used by StreamManager, MetadataStore, and API responses.
    """

    STARTING = "starting"          # Setting up folders and launching FFmpeg
    RUNNING = "running"            # Receiving video and creating MP4 chunks
    RECONNECTING = "reconnecting"  # Lost connection, waiting to retry
    DISCONNECTED = "disconnected"  # Camera stopped sending frames (stalled)
    STOPPING = "stopping"          # Shutting down FFmpeg gracefully
    STOPPED = "stopped"            # Cleanly stopped
    ERROR = "error"                # Stopped due to a permanent error


# Statuses that mean a camera is currently busy (used to block duplicate starts).
ACTIVE_STREAM_STATUSES: tuple[StreamStatus, ...] = (
    StreamStatus.STARTING,
    StreamStatus.RUNNING,
    StreamStatus.RECONNECTING,
    StreamStatus.DISCONNECTED,
    StreamStatus.STOPPING,
)


class ChunkStatus(str, Enum):
    """Health and availability states of a saved MP4 video chunk."""

    READY = "ready"          # Validated by FFprobe and safe for readers
    PARTIAL = "partial"      # Shorter than target duration
    CORRUPTED = "corrupted"  # Broken or unreadable video file
    MISSING = "missing"      # Present in database, missing from disk


class ProcessingStatus(str, Enum):
    """Tracking states for future services that process completed chunks."""

    UNPROCESSED = "unprocessed"
    READING = "reading"
    PROCESSED = "processed"
    FAILED = "failed"


class FrameStatus(str, Enum):
    """Lifecycle states of a temporary extracted JPEG frame (3-minute TTL)."""

    READY = "ready"                  # Valid and still within its 3-minute lifetime
    EXPIRED = "expired"              # Past expiration time, waiting for cleanup
    DELETING = "deleting"            # Claimed by cleanup worker during deletion
    DELETED = "deleted"              # Removed from disk
    DELETE_FAILED = "delete_failed"  # Deletion failed; cleanup will retry later
