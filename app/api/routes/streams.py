"""Stream management API routes for starting, stopping, and checking cameras.

Why this file exists:
    Exposes the existing Step 3 `StreamManager` through FastAPI so users can
    control live RTSP recording directly from Swagger UI without running long
    terminal commands. All routes reuse the single shared `StreamManager`
    stored in `app.state` and never expose camera credentials.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_metadata_store, get_stream_manager
from app.models.enums import ACTIVE_STREAM_STATUSES
from app.schemas.stream import (
    CameraStatusResponse,
    LatestChunkSummary,
    ProcessStatusInfo,
    StartStreamRequest,
    StartStreamResponse,
    StopStreamRequest,
    StopStreamResponse,
)
from app.services.chunk_storage import (
    InsufficientStorageError,
    InvalidIdentifierError,
    validate_camera_id,
)
from app.services.metadata_store import DatabaseError, MetadataStore
from app.services.stream_manager import (
    CapacityExceededError,
    DuplicateStreamError,
    InvalidStreamUrlError,
    StreamManager,
    StreamNotFoundError,
)
from app.utils.redaction import redact_text

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/streams", tags=["streams"])


def _safe_error_message(error: Exception, fallback: str) -> str:
    """
    Sanitize an error message before returning it to an API client.

    Args:
        error: Exception raised by a service.
        fallback: Generic message used when details could be empty or noisy.

    Returns:
        Credential-safe error string.
    """
    message = redact_text(str(error)).strip()
    return message or fallback


@router.post(
    "/start",
    response_model=StartStreamResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start camera recording",
    description=(
        "Start live RTSP ingestion and ~5-second MP4 chunk recording for one camera "
        "using the existing shared StreamManager. Credentials are never returned."
    ),
    responses={
        400: {"description": "Invalid camera ID or unsupported/invalid RTSP URL."},
        409: {"description": "Camera is already recording."},
        503: {"description": "System capacity limit reached or database unavailable."},
        507: {"description": "Insufficient free disk space to start recording."},
        500: {"description": "Unexpected error while starting camera recording."},
    },
)
async def start_stream(
    payload: StartStreamRequest,
    stream_manager: StreamManager = Depends(get_stream_manager),
) -> StartStreamResponse:
    """
    Validate request fields and start live recording through `StreamManager`.

    Args:
        payload: JSON request containing `camera_id` and `rtsp_url`.
        stream_manager: Shared `StreamManager` instance.

    Returns:
        `StartStreamResponse` with success flag, IDs, status, and safe message.
    """
    logger.info("Camera start API received. camera_id=%s", payload.camera_id)

    try:
        record = await stream_manager.start_stream(
            camera_id=payload.camera_id,
            rtsp_url=payload.rtsp_url,
        )
    except (InvalidIdentifierError, InvalidStreamUrlError) as exc:
        logger.warning(
            "Camera start rejected due to invalid input. camera_id=%s error_type=%s",
            payload.camera_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_safe_error_message(exc, "Invalid camera ID or RTSP URL."),
        ) from exc
    except DuplicateStreamError as exc:
        logger.warning("Camera is already recording. camera_id=%s", payload.camera_id)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=_safe_error_message(exc, f"Camera '{payload.camera_id}' is already recording."),
        ) from exc
    except InsufficientStorageError as exc:
        logger.error("Camera start blocked by low disk space. camera_id=%s", payload.camera_id)
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail=_safe_error_message(exc, "Insufficient free disk space."),
        ) from exc
    except CapacityExceededError as exc:
        logger.warning("Camera start blocked by capacity limit. camera_id=%s", payload.camera_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_safe_error_message(exc, "Server recording capacity limit reached."),
        ) from exc
    except DatabaseError as exc:
        logger.error("Database error while starting camera. camera_id=%s", payload.camera_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is temporarily unavailable.",
        ) from exc
    except Exception:
        logger.exception("Unexpected error while starting camera. camera_id=%s", payload.camera_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start camera recording due to an internal error.",
        )

    logger.info(
        "Camera recording started successfully via API. camera_id=%s stream_id=%s status=%s",
        record.camera_id,
        record.stream_id,
        record.status.value,
    )
    return StartStreamResponse(
        success=True,
        camera_id=record.camera_id,
        stream_id=record.stream_id,
        status=record.status.value,
        message=f"Recording started for camera '{record.camera_id}'.",
    )


@router.post(
    "/stop",
    response_model=StopStreamResponse,
    status_code=status.HTTP_200_OK,
    summary="Stop camera recording",
    description=(
        "Gracefully stop an active camera recording using the shared StreamManager. "
        "Waits for FFmpeg to close the current chunk, finalizes/quarantines it, "
        "and releases the camera lock."
    ),
    responses={
        400: {"description": "Invalid camera ID."},
        404: {"description": "Camera is not currently recording."},
        503: {"description": "Database unavailable."},
        500: {"description": "Unexpected error while stopping camera recording."},
    },
)
async def stop_stream(
    payload: StopStreamRequest,
    stream_manager: StreamManager = Depends(get_stream_manager),
    metadata_store: MetadataStore = Depends(get_metadata_store),
) -> StopStreamResponse:
    """
    Gracefully stop the active stream belonging to `camera_id`.

    Args:
        payload: JSON request containing `camera_id`.
        stream_manager: Shared `StreamManager` instance.
        metadata_store: Shared `MetadataStore` instance.

    Returns:
        `StopStreamResponse` describing the stopped session.
    """
    logger.info("Camera stop API received. camera_id=%s", payload.camera_id)

    try:
        safe_camera_id = validate_camera_id(payload.camera_id)
    except InvalidIdentifierError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_safe_error_message(exc, "Invalid camera ID."),
        ) from exc

    try:
        active_stream = await metadata_store.get_active_stream_for_camera(safe_camera_id)
        if active_stream is None:
            logger.warning("Stop requested for non-recording camera. camera_id=%s", safe_camera_id)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Camera '{safe_camera_id}' is not currently recording.",
            )

        stopped_record = await stream_manager.stop_stream(active_stream.stream_id)
    except HTTPException:
        raise
    except StreamNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera '{safe_camera_id}' is not currently recording.",
        ) from exc
    except DatabaseError as exc:
        logger.error("Database error while stopping camera. camera_id=%s", safe_camera_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is temporarily unavailable.",
        ) from exc
    except Exception:
        logger.exception("Unexpected error while stopping camera. camera_id=%s", safe_camera_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to stop camera recording due to an internal error.",
        )

    logger.info(
        "Camera stop API completed. camera_id=%s stream_id=%s status=%s",
        stopped_record.camera_id,
        stopped_record.stream_id,
        stopped_record.status.value,
    )
    return StopStreamResponse(
        success=True,
        camera_id=stopped_record.camera_id,
        stream_id=stopped_record.stream_id,
        status=stopped_record.status.value,
        message=f"Recording stopped for camera '{stopped_record.camera_id}'.",
    )


@router.get(
    "/{camera_id}/status",
    response_model=CameraStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get camera recording status",
    description=(
        "Return current recording status, FFmpeg process state, completed chunk count, "
        "latest chunk info, and redacted error details for a camera."
    ),
    responses={
        400: {"description": "Invalid camera ID."},
        404: {"description": "No recording session found for this camera."},
        503: {"description": "Database unavailable."},
    },
)
async def get_camera_status(
    camera_id: str,
    stream_manager: StreamManager = Depends(get_stream_manager),
    metadata_store: MetadataStore = Depends(get_metadata_store),
) -> CameraStatusResponse:
    """
    Fetch active (or most recent) recording status for `camera_id`.

    Args:
        camera_id: Camera identifier from the URL path.
        stream_manager: Shared `StreamManager` instance.
        metadata_store: Shared `MetadataStore` instance.

    Returns:
        `CameraStatusResponse` with safe diagnostic details (no credentials or URLs).
    """
    try:
        safe_camera_id = validate_camera_id(camera_id)
    except InvalidIdentifierError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_safe_error_message(exc, "Invalid camera ID."),
        ) from exc

    try:
        target_stream = await metadata_store.get_active_stream_for_camera(safe_camera_id)
        if target_stream is None:
            # Fall back to the camera's most recent finished/errored session.
            all_streams = await stream_manager.list_streams()
            target_stream = next(
                (stream for stream in all_streams if stream.camera_id == safe_camera_id),
                None,
            )

        if target_stream is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No recording session found for camera '{safe_camera_id}'.",
            )

        status_data = await stream_manager.get_status(target_stream.stream_id)
    except HTTPException:
        raise
    except StreamNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No recording session found for camera '{safe_camera_id}'.",
        ) from exc
    except DatabaseError as exc:
        logger.error("Database error while reading camera status. camera_id=%s", safe_camera_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is temporarily unavailable.",
        ) from exc

    latest_chunk_raw = status_data["latest_chunk"]
    latest_chunk = (
        LatestChunkSummary(
            chunk_id=latest_chunk_raw.chunk_id,
            sequence_number=latest_chunk_raw.sequence_number,
            actual_duration_sec=latest_chunk_raw.actual_duration_sec,
            is_partial=latest_chunk_raw.is_partial,
            status=latest_chunk_raw.status.value,
            file_size_bytes=latest_chunk_raw.file_size_bytes,
        )
        if latest_chunk_raw is not None
        else None
    )

    process_raw = status_data["process_metrics"]
    process_info = (
        ProcessStatusInfo(
            pid=process_raw.pid,
            cpu_percent=process_raw.cpu_percent,
            rss_mb=process_raw.rss_mb,
            status=process_raw.status,
        )
        if process_raw is not None
        else None
    )

    active_values = {state.value for state in ACTIVE_STREAM_STATUSES}
    is_recording = status_data["status"] in active_values

    return CameraStatusResponse(
        camera_id=status_data["camera_id"],
        stream_id=status_data["stream_id"],
        status=status_data["status"],
        is_recording=is_recording,
        completed_chunks_count=status_data["completed_chunks_count"],
        latest_chunk=latest_chunk,
        reconnect_attempts=status_data["reconnect_attempts"],
        encoding_speed=status_data["encoding_speed"],
        encoder_fps=status_data["encoder_fps"],
        uptime_seconds=status_data["uptime_seconds"],
        process=process_info,
        last_error=(
            redact_text(status_data["last_error"])
            if status_data["last_error"] is not None
            else None
        ),
    )
