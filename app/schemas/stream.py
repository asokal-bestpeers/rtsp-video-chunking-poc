"""Pydantic request and response schemas for camera stream APIs.

Why this file exists:
    Defines the exact JSON payloads shown in Swagger UI for starting, stopping,
    and checking camera recording streams. Never exposes raw RTSP URLs or
    camera passwords in any response model.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StartStreamRequest(BaseModel):
    """Request body for `POST /api/streams/start`."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "camera_id": "camera_001",
                "rtsp_url": "rtsp://<USERNAME>:<URL_ENCODED_PASSWORD>@192.0.2.10:554/streaming/channels/101",
            }
        }
    )

    camera_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Unique camera ID using only letters, numbers, '-' or '_'.",
    )
    rtsp_url: str = Field(
        ...,
        min_length=1,
        description=(
            "Live camera URL starting with rtsp:// or rtsps://. "
            "URL-encode special characters in the password (for example, '@' as '%40')."
        ),
    )


class StartStreamResponse(BaseModel):
    """Safe response returned when camera recording starts successfully."""

    success: bool = Field(..., description="True when the recording request succeeded.")
    camera_id: str = Field(..., description="Camera identifier.")
    stream_id: str = Field(..., description="Unique ID for this recording session.")
    status: str = Field(..., description="Current stream lifecycle status.")
    message: str = Field(..., description="Simple human-readable summary message.")


class StopStreamRequest(BaseModel):
    """Request body for `POST /api/streams/stop`."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "camera_id": "camera_001",
            }
        }
    )

    camera_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="ID of the camera whose recording should be stopped.",
    )


class StopStreamResponse(BaseModel):
    """Safe response returned after a camera recording stops gracefully."""

    success: bool = Field(..., description="True when the recording stopped cleanly.")
    camera_id: str = Field(..., description="Camera identifier.")
    stream_id: str = Field(..., description="Stopped recording session ID.")
    status: str = Field(..., description="Final stream lifecycle status.")
    message: str = Field(..., description="Simple human-readable summary message.")


class LatestChunkSummary(BaseModel):
    """Compact summary of the newest completed MP4 chunk for a camera."""

    chunk_id: str
    sequence_number: int
    actual_duration_sec: float
    is_partial: bool
    status: str
    file_size_bytes: int


class ProcessStatusInfo(BaseModel):
    """Resource snapshot for the camera's active FFmpeg subprocess."""

    pid: int
    cpu_percent: float
    rss_mb: float
    status: str


class CameraStatusResponse(BaseModel):
    """Current recording status and diagnostics for one camera (no credentials)."""

    camera_id: str = Field(..., description="Camera identifier.")
    stream_id: str = Field(..., description="Most recent or active recording session ID.")
    status: str = Field(..., description="Current stream state (e.g. running, reconnecting, stopped).")
    is_recording: bool = Field(..., description="True when the camera currently has an active session.")
    completed_chunks_count: int = Field(..., description="Number of verified ready MP4 chunks.")
    latest_chunk: LatestChunkSummary | None = Field(
        default=None,
        description="Details of the newest completed chunk, if available.",
    )
    reconnect_attempts: int = Field(..., description="Consecutive reconnect retries.")
    encoding_speed: float | None = Field(
        default=None,
        description="Latest FFmpeg encoding speed (>= 1.0x keeps up with live video).",
    )
    encoder_fps: float | None = Field(
        default=None,
        description="Latest FFmpeg encoding frame rate.",
    )
    uptime_seconds: float = Field(..., description="Elapsed seconds for this stream session.")
    process: ProcessStatusInfo | None = Field(
        default=None,
        description="FFmpeg process metrics when the process is running.",
    )
    last_error: str | None = Field(
        default=None,
        description="Most recent error message with any credentials removed.",
    )
