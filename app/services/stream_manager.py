"""Async stream manager coordinating multiple live RTSP camera recordings.

Why this file exists:
    Acts as the central controller for live camera ingestion. Ensures at most
    ONE FFmpeg process runs per camera using three layers of protection:
      1. In-process asyncio lock and active runner registry.
      2. Cross-process advisory file lock (`CameraFileLock`).
      3. SQLite partial unique index on active streams.

    Also enforces disk/CPU/RAM capacity limits, detects stalled streams,
    reconnects with exponential backoff, recovers leftover files on startup,
    and shuts down all FFmpeg processes gracefully.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import time
import uuid
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psutil

from app.config.settings import Settings
from app.models.domain import ChunkRecord, EncodingConfig, StreamRecord, utc_now
from app.models.enums import (
    ACTIVE_STREAM_STATUSES,
    ChunkStatus,
    ProcessingStatus,
    StreamStatus,
)
from app.services.chunk_finalizer import (
    ChunkFinalizer,
    make_chunk_id,
    parse_sequence_number,
)
from app.services.chunk_storage import (
    ChunkStorage,
    InsufficientStorageError,
    validate_camera_id,
)
from app.services.ffmpeg_recorder import FFmpegRecorder, RecorderProgress
from app.services.metadata_store import (
    DuplicateActiveStreamError,
    DuplicateChunkError,
    MetadataStore,
)
from app.utils.ffprobe import probe_media
from app.utils.locking import CameraFileLock, FileLockError
from app.utils.redaction import redact_rtsp_url, redact_text
from app.utils.system_metrics import get_host_metrics, get_process_metrics

logger = logging.getLogger(__name__)

# Error categories that will not recover automatically on retry.
_PERMANENT_ERRORS = frozenset({"auth_failed", "invalid_input", "disk_full"})


# ---------------------------------------------------------------------------
# Custom stream manager errors
# ---------------------------------------------------------------------------

class StreamManagerError(RuntimeError):
    """Base error raised by StreamManager operations."""


class InvalidStreamUrlError(StreamManagerError, ValueError):
    """Raised when a supplied camera URL is not a valid RTSP/RTSPS URL."""


class DuplicateStreamError(StreamManagerError):
    """Raised when trying to start a camera that already has an active stream."""


class CapacityExceededError(StreamManagerError):
    """Raised when stream count, CPU, or RAM limits prevent starting a new camera."""


class StreamNotFoundError(StreamManagerError, KeyError):
    """Raised when a requested `stream_id` does not exist in SQLite."""


def _mask_any_url(url: str) -> str:
    """
    Mask credentials in error messages even when the URL scheme is not RTSP.

    Args:
        url: Raw URL text.

    Returns:
        URL string with login credentials replaced by '***:***'.
    """
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        if "/" in rest:
            authority, path = rest.split("/", 1)
            path = f"/{path}"
        else:
            authority, path = rest, ""
        if "@" in authority:
            _, host = authority.rsplit("@", 1)
            return f"{scheme}://***:***@{host}{path}"
    return redact_rtsp_url(url)


def validate_rtsp_url(url: str) -> str:
    """
    Verify that a camera URL uses `rtsp://` or `rtsps://` and includes a host.

    Does NOT silently convert `http://` URLs into `rtsp://`.

    Args:
        url: Camera stream URL supplied by the user.

    Returns:
        Trimmed, validated RTSP URL string.

    Raises:
        InvalidStreamUrlError: If the URL is empty, contains whitespace, uses an
            unsupported scheme, or is missing a hostname.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise InvalidStreamUrlError("Stream URL cannot be empty")
    if any(character.isspace() for character in cleaned):
        raise InvalidStreamUrlError("Stream URL must not contain whitespace")

    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    if scheme not in {"rtsp", "rtsps"}:
        raise InvalidStreamUrlError(
            f"Unsupported URL scheme '{scheme or 'missing'}': "
            f"expected 'rtsp://' or 'rtsps://' (got {_mask_any_url(cleaned)})"
        )
    if not parts.hostname:
        raise InvalidStreamUrlError(
            f"Stream URL is missing a hostname: {_mask_any_url(cleaned)}"
        )
    return cleaned


def compute_backoff_seconds(attempt: int, base_sec: int, max_sec: int) -> int:
    """
    Calculate exponential reconnect delay: 2, 4, 8, 16, 32, 60 (capped at `max_sec`).

    Args:
        attempt: 1-based consecutive retry attempt number.
        base_sec: Delay for the first retry attempt.
        max_sec: Maximum delay cap in seconds.

    Returns:
        Seconds to wait before retrying.
    """
    safe_attempt = max(1, attempt)
    return int(min(base_sec * (2 ** (safe_attempt - 1)), max_sec))


def _is_ffmpeg_pid(pid: int) -> bool:
    """
    Confirm a stale PID actually belongs to FFmpeg before sending a signal.

    Args:
        pid: Process ID stored in SQLite from a previous run.

    Returns:
        True if the process exists and appears to be FFmpeg.
    """
    try:
        process = psutil.Process(pid)
        name = process.name().lower()
        cmdline = " ".join(process.cmdline()).lower()
        return "ffmpeg" in name or "ffmpeg" in cmdline
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


def _terminate_orphan_ffmpeg(pid: int) -> None:
    """
    Stop a leftover FFmpeg process discovered during startup recovery.

    Args:
        pid: Orphan FFmpeg process ID.
    """
    if not _is_ffmpeg_pid(pid):
        return

    logger.warning("Terminating orphaned FFmpeg process from previous run. pid=%d", pid)
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return

    try:
        psutil.Process(pid).wait(timeout=3.0)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


# ---------------------------------------------------------------------------
# Per-camera runtime state
# ---------------------------------------------------------------------------

@dataclass
class CameraRunner:
    """Holds live handles, locks, and background tasks for one active camera."""

    stream_id: str
    camera_id: str
    rtsp_url: str  # Kept in memory only; never logged or stored unredacted
    encoding_config: EncodingConfig
    file_lock: CameraFileLock
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    supervisor_task: asyncio.Task[None] | None = None
    recorder: FFmpegRecorder | None = None
    finalizer: ChunkFinalizer | None = None
    next_sequence_number: int = 1
    reconnect_attempts: int = 0
    last_error: str | None = None
    status: StreamStatus = StreamStatus.STARTING
    last_metrics_persist_mono: float = 0.0
    last_disk_check_mono: float = 0.0


# ---------------------------------------------------------------------------
# Main StreamManager service
# ---------------------------------------------------------------------------

class StreamManager:
    """Starts, supervises, reconnects, and cleanly stops per-camera FFmpeg streams."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: ChunkStorage,
        metadata_store: MetadataStore,
    ) -> None:
        """
        Initialize the stream manager with shared storage and database services.

        Args:
            settings: Application settings.
            storage: Shared `ChunkStorage` instance.
            metadata_store: Shared `MetadataStore` instance.
        """
        self.settings = settings
        self.storage = storage
        self.metadata_store = metadata_store

        self._runners: dict[str, CameraRunner] = {}        # camera_id -> live runner
        self._stream_to_camera: dict[str, str] = {}        # stream_id -> camera_id
        self._camera_locks: dict[str, asyncio.Lock] = {}   # per-camera in-process lock
        self._registry_lock = asyncio.Lock()

        logger.debug(
            "StreamManager initialized. max_active_streams=%d",
            self.settings.max_active_streams,
        )

    def _get_camera_lock(self, camera_id: str) -> asyncio.Lock:
        """Return (or create) the in-process asyncio lock for one camera."""
        lock = self._camera_locks.get(camera_id)
        if lock is None:
            lock = asyncio.Lock()
            self._camera_locks[camera_id] = lock
        return lock

    async def startup(self) -> dict[str, int]:
        """
        Prepare storage roots, initialize SQLite, prime CPU metrics, and recover state.

        Returns:
            Summary dictionary counting recovered/cleaned records.
        """
        logger.info("StreamManager startup initiated.")
        self.storage.ensure_roots()
        await self.metadata_store.initialize()
        # Prime psutil's CPU counter so the first capacity check is not always 0.0%.
        get_host_metrics()
        return await self.reconcile_on_startup()

    async def reconcile_on_startup(self) -> dict[str, int]:
        """
        Recover safely from any prior crash or unexpected restart.

        Actions performed:
          1. Terminate orphaned FFmpeg PIDs and mark stale active streams STOPPED.
          2. Probe leftover `.staging/*.part` files (promote playable, quarantine corrupt).
          3. Index any `completed/*.mp4` files missing from SQLite.
          4. Advance `next_sequence_number` for each camera.

        Returns:
            Dictionary summarizing recovery counts.
        """
        summary = {
            "stale_streams_stopped": 0,
            "orphans_killed": 0,
            "staging_promoted": 0,
            "staging_quarantined": 0,
            "completed_indexed": 0,
        }

        all_streams = await self.metadata_store.list_streams()
        latest_stream_by_camera: dict[str, StreamRecord] = {}
        for stream in all_streams:
            latest_stream_by_camera.setdefault(stream.camera_id, stream)
            if stream.status in ACTIVE_STREAM_STATUSES:
                if stream.ffmpeg_pid is not None:
                    was_ffmpeg = await asyncio.to_thread(_is_ffmpeg_pid, stream.ffmpeg_pid)
                    if was_ffmpeg:
                        await asyncio.to_thread(_terminate_orphan_ffmpeg, stream.ffmpeg_pid)
                        summary["orphans_killed"] += 1
                await self.metadata_store.update_stream_status(
                    stream.stream_id,
                    StreamStatus.STOPPED,
                    ffmpeg_pid=None,
                    update_pid=True,
                    last_error="app_restarted",
                    stopped_at=utc_now(),
                )
                summary["stale_streams_stopped"] += 1

        camera_dirs = await asyncio.to_thread(
            lambda: sorted(
                entry for entry in self.storage.recording_root.iterdir() if entry.is_dir()
            )
            if self.storage.recording_root.is_dir()
            else []
        )

        for camera_dir in camera_dirs:
            camera_id = camera_dir.name
            try:
                validate_camera_id(camera_id)
            except ValueError:
                continue

            stream_for_camera = latest_stream_by_camera.get(camera_id)
            if stream_for_camera is None:
                staging_files = await asyncio.to_thread(self.storage.list_staging_files, camera_id)
                completed_files = await asyncio.to_thread(
                    self.storage.list_completed_chunk_files, camera_id
                )
                if not staging_files and not completed_files:
                    continue

                # Create a stopped recovery stream row so chunks satisfy the SQLite foreign key.
                now = utc_now()
                stream_for_camera = await self.metadata_store.create_stream(
                    StreamRecord(
                        stream_id=str(uuid.uuid4()),
                        camera_id=camera_id,
                        redacted_rtsp_url="rtsp://recovered",
                        status=StreamStatus.STOPPED,
                        video_codec=self.settings.video_codec,
                        preset=self.settings.x264_preset,
                        crf=self.settings.x264_crf,
                        threads=self.settings.x264_threads_per_camera,
                        keyframe_interval_sec=self.settings.keyframe_interval_sec,
                        target_segment_sec=self.settings.segment_duration_sec,
                        next_sequence_number=1,
                        reconnect_attempts=0,
                        ffmpeg_pid=None,
                        encoding_speed=None,
                        encoder_fps=None,
                        started_at=now,
                        stopped_at=now,
                        last_error="recovered_from_disk",
                        updated_at=now,
                    )
                )

            dirs = self.storage.get_camera_dirs(camera_id)
            finalizer = ChunkFinalizer(
                stream_id=stream_for_camera.stream_id,
                camera_id=camera_id,
                segment_list_path=dirs.segments_csv,
                run_anchor_utc=stream_for_camera.started_at,
                target_segment_sec=self.settings.segment_duration_sec,
                storage=self.storage,
                metadata_store=self.metadata_store,
                settings=self.settings,
            )

            staging_files = await asyncio.to_thread(self.storage.list_staging_files, camera_id)
            for part_path in staging_files:
                if part_path.suffix.lower() != ".part":
                    continue
                sequence_number = parse_sequence_number(part_path.name)
                if sequence_number is None:
                    continue
                result = await finalizer.finalize_file(
                    part_path=part_path,
                    sequence_number=sequence_number,
                    start_offset_sec=None,
                    end_offset_sec=None,
                    is_partial=True,
                )
                if result is not None and result.status == ChunkStatus.READY:
                    summary["staging_promoted"] += 1
                elif result is not None:
                    summary["staging_quarantined"] += 1

            completed_files = await asyncio.to_thread(
                self.storage.list_completed_chunk_files, camera_id
            )
            for mp4_path in completed_files:
                sequence_number = parse_sequence_number(mp4_path.name)
                if sequence_number is None:
                    continue
                chunk_id = make_chunk_id(camera_id, sequence_number)
                if await self.metadata_store.get_chunk(chunk_id) is not None:
                    continue

                probe = await probe_media(
                    mp4_path,
                    ffprobe_path=self.settings.ffprobe_path,
                    timeout_sec=self.settings.ffprobe_timeout_sec,
                    expected_codec="h264",
                    expected_pix_fmt=self.settings.x264_pix_fmt,
                )
                if not probe.valid:
                    await self.storage.quarantine_file_async(
                        mp4_path, camera_id, suffix="_corrupt"
                    )
                    summary["staging_quarantined"] += 1
                    continue

                stat = await asyncio.to_thread(mp4_path.stat)
                now = utc_now()
                start_ts = now - timedelta(seconds=probe.duration_sec)
                try:
                    await self.metadata_store.create_chunk(
                        ChunkRecord(
                            chunk_id=chunk_id,
                            stream_id=stream_for_camera.stream_id,
                            camera_id=camera_id,
                            sequence_number=sequence_number,
                            file_path=self.storage.relative_recording_path(mp4_path),
                            start_timestamp=start_ts,
                            end_timestamp=now,
                            actual_duration_sec=probe.duration_sec,
                            duration_delta_sec=round(
                                probe.duration_sec - self.settings.segment_duration_sec, 3
                            ),
                            file_size_bytes=stat.st_size,
                            width=probe.width,
                            height=probe.height,
                            fps=probe.fps,
                            output_codec=probe.codec,
                            pix_fmt=probe.pix_fmt,
                            is_partial=(probe.duration_sec < self.settings.min_chunk_duration_sec),
                            status=ChunkStatus.READY,
                            processing_status=ProcessingStatus.UNPROCESSED,
                            created_at=now,
                        )
                    )
                    summary["completed_indexed"] += 1
                except DuplicateChunkError:
                    continue

            max_sequence = await self.metadata_store.get_max_sequence_number(camera_id)
            await self.metadata_store.set_next_sequence_number(
                stream_for_camera.stream_id,
                max_sequence + 1,
            )

        logger.info("Startup recovery completed. summary=%s", summary)
        return summary

    def _check_capacity(self) -> None:
        """
        Verify stream count, host CPU, and free RAM before launching a new camera.

        Raises:
            CapacityExceededError: If any resource limit is already exceeded.
        """
        active_count = len(self._runners)
        if active_count >= self.settings.max_active_streams:
            logger.warning(
                "Stream capacity limit reached. active=%d max_active_streams=%d",
                active_count,
                self.settings.max_active_streams,
            )
            raise CapacityExceededError(
                f"Maximum active streams reached ({active_count}/{self.settings.max_active_streams})"
            )

        metrics = get_host_metrics()
        if metrics.cpu_percent > self.settings.max_host_cpu_percent:
            logger.warning(
                "Host CPU limit exceeded. cpu_percent=%.1f limit=%.1f",
                metrics.cpu_percent,
                self.settings.max_host_cpu_percent,
            )
            raise CapacityExceededError(
                f"Host CPU usage too high: {metrics.cpu_percent:.1f}% "
                f"(limit {self.settings.max_host_cpu_percent:.1f}%)"
            )
        if metrics.ram_available_mb < self.settings.min_available_ram_mb:
            logger.warning(
                "Available RAM below limit. ram_available_mb=%.1f min_required_mb=%d",
                metrics.ram_available_mb,
                self.settings.min_available_ram_mb,
            )
            raise CapacityExceededError(
                f"Available RAM too low: {metrics.ram_available_mb:.1f} MB "
                f"(minimum {self.settings.min_available_ram_mb} MB)"
            )

    def _build_encoding_config(
        self,
        *,
        preset: str | None = None,
        crf: int | None = None,
        segment_duration_sec: int | None = None,
    ) -> EncodingConfig:
        """Build an `EncodingConfig` snapshot combining defaults and optional overrides."""
        target_segment = (
            self.settings.segment_duration_sec
            if segment_duration_sec is None
            else segment_duration_sec
        )
        return EncodingConfig(
            video_codec=self.settings.video_codec,
            preset=self.settings.x264_preset if preset is None else preset,
            crf=self.settings.x264_crf if crf is None else crf,
            pix_fmt=self.settings.x264_pix_fmt,
            threads=self.settings.x264_threads_per_camera,
            keyframe_interval_sec=target_segment,
            target_segment_sec=target_segment,
            maxrate=self.settings.x264_maxrate,
            bufsize=self.settings.x264_bufsize,
        )

    async def start_stream(
        self,
        camera_id: str,
        rtsp_url: str,
        *,
        preset: str | None = None,
        crf: int | None = None,
        segment_duration_sec: int | None = None,
    ) -> StreamRecord:
        """
        Validate inputs, reserve locks and resources, and start recording a camera.

        Args:
            camera_id: Safe unique camera identifier.
            rtsp_url: Live `rtsp://` or `rtsps://` camera URL.
            preset: Optional `libx264` preset override.
            crf: Optional CRF quality override.
            segment_duration_sec: Optional chunk duration override in seconds.

        Returns:
            Initial `StreamRecord` saved with status `STARTING`.

        Raises:
            InvalidIdentifierError: If `camera_id` contains unsafe characters.
            InvalidStreamUrlError: If `rtsp_url` is not a valid RTSP/RTSPS URL.
            DuplicateStreamError: If this camera is already being recorded.
            InsufficientStorageError: If free disk space is below the minimum.
            CapacityExceededError: If stream count, CPU, or RAM limits are reached.
        """
        logger.info("Received request to start camera recording. camera_id=%s", camera_id)

        safe_camera_id = validate_camera_id(camera_id)
        clean_url = validate_rtsp_url(rtsp_url)
        redacted_url = redact_rtsp_url(clean_url)
        logger.debug(
            "Camera URL validated successfully. camera_id=%s url=%s",
            safe_camera_id,
            redacted_url,
        )

        encoding_config = self._build_encoding_config(
            preset=preset,
            crf=crf,
            segment_duration_sec=segment_duration_sec,
        )

        async with self._registry_lock:
            camera_lock = self._get_camera_lock(safe_camera_id)

        async with camera_lock:
            # Protection layer 1: in-process active camera map.
            if safe_camera_id in self._runners:
                logger.warning(
                    "Duplicate camera start blocked (in-process). camera_id=%s",
                    safe_camera_id,
                )
                raise DuplicateStreamError(
                    f"Camera '{safe_camera_id}' is already running in this process"
                )

            # Protection layer 2: existing active stream row in SQLite.
            existing = await self.metadata_store.get_active_stream_for_camera(safe_camera_id)
            if existing is not None:
                logger.warning(
                    "Duplicate camera start blocked (database). camera_id=%s stream_id=%s",
                    safe_camera_id,
                    existing.stream_id,
                )
                raise DuplicateStreamError(
                    f"Camera '{safe_camera_id}' already has active stream '{existing.stream_id}'"
                )

            dirs = await self.storage.ensure_camera_dirs_async(safe_camera_id)

            # Protection layer 3: cross-process OS advisory file lock.
            file_lock = CameraFileLock(dirs.lock_file)
            try:
                file_lock.acquire()
            except FileLockError as exc:
                logger.warning(
                    "Duplicate camera start blocked (file lock). camera_id=%s",
                    safe_camera_id,
                )
                raise DuplicateStreamError(
                    f"Camera '{safe_camera_id}' is locked by another process"
                ) from exc

            stream_id = str(uuid.uuid4())
            db_created = False
            try:
                await self.storage.ensure_free_disk_space_async()
                self._check_capacity()

                next_sequence = (
                    await self.metadata_store.get_max_sequence_number(safe_camera_id)
                ) + 1
                now = utc_now()
                record = StreamRecord(
                    stream_id=stream_id,
                    camera_id=safe_camera_id,
                    redacted_rtsp_url=redacted_url,
                    status=StreamStatus.STARTING,
                    video_codec=encoding_config.video_codec,
                    preset=encoding_config.preset,
                    crf=encoding_config.crf,
                    threads=encoding_config.threads,
                    keyframe_interval_sec=float(encoding_config.keyframe_interval_sec),
                    target_segment_sec=float(encoding_config.target_segment_sec),
                    next_sequence_number=next_sequence,
                    reconnect_attempts=0,
                    ffmpeg_pid=None,
                    encoding_speed=None,
                    encoder_fps=None,
                    started_at=now,
                    stopped_at=None,
                    last_error=None,
                    updated_at=now,
                )

                try:
                    await self.metadata_store.create_stream(record)
                    db_created = True
                except DuplicateActiveStreamError as exc:
                    raise DuplicateStreamError(str(exc)) from exc

                runner = CameraRunner(
                    stream_id=stream_id,
                    camera_id=safe_camera_id,
                    rtsp_url=clean_url,
                    encoding_config=encoding_config,
                    file_lock=file_lock,
                    next_sequence_number=next_sequence,
                )
                self._runners[safe_camera_id] = runner
                self._stream_to_camera[stream_id] = safe_camera_id

                runner.supervisor_task = asyncio.create_task(
                    self._supervise_camera(runner),
                    name=f"camera-supervisor-{safe_camera_id}",
                )
                logger.info(
                    "Camera recording started. camera_id=%s stream_id=%s next_sequence=%d",
                    safe_camera_id,
                    stream_id,
                    next_sequence,
                )
                return record
            except Exception as exc:
                # Roll back every resource we grabbed so nothing leaks on failure.
                logger.error(
                    "Could not start camera recording. camera_id=%s error_type=%s error=%s",
                    safe_camera_id,
                    type(exc).__name__,
                    redact_text(str(exc)),
                )
                self._runners.pop(safe_camera_id, None)
                self._stream_to_camera.pop(stream_id, None)
                if db_created:
                    await self.metadata_store.update_stream_status(
                        stream_id,
                        StreamStatus.ERROR,
                        last_error=redact_text(str(exc)),
                        stopped_at=utc_now(),
                    )
                file_lock.release()
                raise

    async def _supervise_camera(self, runner: CameraRunner) -> None:
        """
        Keep one camera recording alive with monitoring, stall detection, and reconnect.

        Args:
            runner: `CameraRunner` holding this camera's state and locks.
        """
        dirs = self.storage.get_camera_dirs(runner.camera_id)
        staging_pattern = dirs.staging / "chunk_%06d.part"
        stall_timeout = (
            runner.encoding_config.target_segment_sec
            * self.settings.ffmpeg_stall_timeout_multiplier
        )
        final_status = StreamStatus.STOPPED
        final_error: str | None = None

        try:
            while not runner.stop_event.is_set():
                # Check disk space before every (re)start attempt.
                try:
                    await self.storage.ensure_free_disk_space_async()
                except InsufficientStorageError as exc:
                    final_status = StreamStatus.ERROR
                    final_error = str(exc)
                    logger.error(
                        "Stopping camera due to insufficient disk space. camera_id=%s stream_id=%s",
                        runner.camera_id,
                        runner.stream_id,
                    )
                    break

                # Use a fresh CSV per FFmpeg run so reconnects never clash with old lines.
                run_id = uuid.uuid4().hex[:8]
                segment_csv = dirs.state / f"segments_{run_id}.csv"
                run_anchor = utc_now()

                finalizer = ChunkFinalizer(
                    stream_id=runner.stream_id,
                    camera_id=runner.camera_id,
                    segment_list_path=segment_csv,
                    run_anchor_utc=run_anchor,
                    target_segment_sec=runner.encoding_config.target_segment_sec,
                    storage=self.storage,
                    metadata_store=self.metadata_store,
                    settings=self.settings,
                )
                recorder = FFmpegRecorder(
                    camera_id=runner.camera_id,
                    rtsp_url=runner.rtsp_url,
                    staging_pattern=staging_pattern,
                    segment_list_path=segment_csv,
                    start_sequence=runner.next_sequence_number,
                    encoding_config=runner.encoding_config,
                    settings=self.settings,
                )
                runner.recorder = recorder
                runner.finalizer = finalizer

                finalizer_stop = asyncio.Event()
                pid = await recorder.start()
                runner.last_metrics_persist_mono = time.monotonic()
                runner.last_disk_check_mono = time.monotonic()

                await self.metadata_store.update_stream_status(
                    runner.stream_id,
                    runner.status,
                    ffmpeg_pid=pid,
                    update_pid=True,
                )

                finalizer_task = asyncio.create_task(
                    finalizer.run_loop(finalizer_stop),
                    name=f"chunk-finalizer-{runner.camera_id}-{run_id}",
                )

                stalled = False
                disk_full_mid_run = False
                while recorder.is_running and not runner.stop_event.is_set():
                    await self._monitor_tick(runner, recorder)
                    now_mono = time.monotonic()

                    if now_mono - runner.last_disk_check_mono >= 10.0:
                        runner.last_disk_check_mono = now_mono
                        try:
                            await self.storage.ensure_free_disk_space_async()
                        except InsufficientStorageError as exc:
                            final_status = StreamStatus.ERROR
                            final_error = str(exc)
                            disk_full_mid_run = True
                            logger.error(
                                "Disk space exhausted mid-recording. camera_id=%s stream_id=%s",
                                runner.camera_id,
                                runner.stream_id,
                            )
                            break

                    if recorder.is_stalled(now_mono, stall_timeout):
                        stalled = True
                        logger.warning(
                            "Stream stalled (no frame progress). camera_id=%s stream_id=%s "
                            "stall_timeout_sec=%.1f",
                            runner.camera_id,
                            runner.stream_id,
                            stall_timeout,
                        )
                        runner.status = StreamStatus.DISCONNECTED
                        await self.metadata_store.update_stream_status(
                            runner.stream_id,
                            StreamStatus.DISCONNECTED,
                            last_error="stream_stalled",
                        )
                        break

                    try:
                        await asyncio.wait_for(runner.stop_event.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        continue

                # Stop FFmpeg cleanly if it is still alive (stop request, stall, or disk full).
                if recorder.is_running:
                    exit_info = await recorder.stop(self.settings.stop_timeout_sec)
                else:
                    exit_info = await recorder.wait()

                # Stop the finalizer loop, then drain any last chunks written before exit.
                finalizer_stop.set()
                await asyncio.gather(finalizer_task, return_exceptions=True)
                await finalizer.drain_once()

                is_final_stop = runner.stop_event.is_set()
                await finalizer.handle_remaining_staging_files(is_final_stop=is_final_stop)

                # Advance sequence number so reconnects continue cleanly (never reset to 1).
                db_max = await self.metadata_store.get_max_sequence_number(runner.camera_id)
                runner.next_sequence_number = (
                    max(db_max, finalizer.highest_sequence, runner.next_sequence_number - 1) + 1
                )
                await self.metadata_store.set_next_sequence_number(
                    runner.stream_id,
                    runner.next_sequence_number,
                )
                await self.metadata_store.update_stream_status(
                    runner.stream_id,
                    runner.status,
                    ffmpeg_pid=None,
                    update_pid=True,
                )

                if is_final_stop:
                    final_status = StreamStatus.STOPPED
                    break
                if disk_full_mid_run:
                    break

                error_code = "stream_stalled" if stalled else exit_info.classified_error
                stderr_tail = "; ".join(exit_info.last_stderr_lines[-3:])
                runner.last_error = redact_text(
                    f"{error_code}: {stderr_tail}" if stderr_tail else (error_code or "ffmpeg_exited")
                )

                if error_code in _PERMANENT_ERRORS:
                    final_status = StreamStatus.ERROR
                    final_error = runner.last_error
                    logger.error(
                        "Permanent stream error; stopping retries. camera_id=%s stream_id=%s "
                        "error_type=%s",
                        runner.camera_id,
                        runner.stream_id,
                        error_code,
                    )
                    break

                runner.reconnect_attempts += 1
                retry_delay = compute_backoff_seconds(
                    runner.reconnect_attempts,
                    self.settings.ffmpeg_reconnect_base_sec,
                    self.settings.ffmpeg_reconnect_max_sec,
                )
                runner.status = StreamStatus.RECONNECTING
                await self.metadata_store.update_stream_status(
                    runner.stream_id,
                    StreamStatus.RECONNECTING,
                    reconnect_attempts=runner.reconnect_attempts,
                    last_error=runner.last_error,
                )
                logger.warning(
                    "Camera connection lost. Retrying in %s seconds. "
                    "camera_id=%s stream_id=%s retry_attempt=%d retry_delay=%d error_type=%s",
                    retry_delay,
                    runner.camera_id,
                    runner.stream_id,
                    runner.reconnect_attempts,
                    retry_delay,
                    error_code,
                )
                try:
                    await asyncio.wait_for(runner.stop_event.wait(), timeout=retry_delay)
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            final_status = StreamStatus.STOPPED
            if runner.recorder is not None and runner.recorder.is_running:
                await runner.recorder.stop(self.settings.stop_timeout_sec)
            raise
        except Exception as exc:
            final_status = StreamStatus.ERROR
            final_error = redact_text(str(exc))
            logger.exception(
                "Unexpected camera supervisor error. camera_id=%s stream_id=%s",
                runner.camera_id,
                runner.stream_id,
            )
        finally:
            runner.status = final_status
            await self.metadata_store.update_stream_status(
                runner.stream_id,
                final_status,
                ffmpeg_pid=None,
                update_pid=True,
                last_error=final_error,
                stopped_at=utc_now(),
            )
            runner.file_lock.release()
            self._runners.pop(runner.camera_id, None)
            self._stream_to_camera.pop(runner.stream_id, None)
            logger.info(
                "Camera recording stopped. camera_id=%s stream_id=%s status=%s",
                runner.camera_id,
                runner.stream_id,
                final_status.value,
            )

    async def _monitor_tick(self, runner: CameraRunner, recorder: FFmpegRecorder) -> None:
        """Promote stream status to `RUNNING` once frames arrive and save live metrics."""
        progress: RecorderProgress | None = recorder.latest_progress
        if progress is None:
            return

        if progress.frame > 0 and runner.status != StreamStatus.RUNNING:
            was_reconnecting = runner.status == StreamStatus.RECONNECTING
            runner.status = StreamStatus.RUNNING
            runner.reconnect_attempts = 0
            await self.metadata_store.update_stream_status(
                runner.stream_id,
                StreamStatus.RUNNING,
                reconnect_attempts=0,
            )
            if was_reconnecting:
                logger.info(
                    "Camera reconnection successful. camera_id=%s stream_id=%s",
                    runner.camera_id,
                    runner.stream_id,
                )
            else:
                logger.info(
                    "Camera stream status changed to running. camera_id=%s stream_id=%s",
                    runner.camera_id,
                    runner.stream_id,
                )

        now_mono = time.monotonic()
        if now_mono - runner.last_metrics_persist_mono >= 5.0:
            runner.last_metrics_persist_mono = now_mono
            if progress.speed is not None and progress.speed < 1.0:
                logger.warning(
                    "Encoding speed below real time. camera_id=%s stream_id=%s "
                    "speed=%.2fx fps=%.1f",
                    runner.camera_id,
                    runner.stream_id,
                    progress.speed,
                    progress.fps,
                )
            await self.metadata_store.update_stream_encoding_metrics(
                runner.stream_id,
                encoding_speed=progress.speed,
                encoder_fps=progress.fps,
            )

    async def stop_stream(self, stream_id: str) -> StreamRecord:
        """
        Safely stop an active camera stream and wait for final chunk cleanup.

        Args:
            stream_id: Unique stream session identifier.

        Returns:
            Updated `StreamRecord` after shutdown finishes.

        Raises:
            StreamNotFoundError: If `stream_id` does not exist in SQLite.
        """
        record = await self.metadata_store.get_stream(stream_id)
        if record is None:
            raise StreamNotFoundError(f"Stream '{stream_id}' not found")

        camera_id = self._stream_to_camera.get(stream_id)
        runner = self._runners.get(camera_id) if camera_id else None
        if runner is None:
            logger.debug(
                "Stop requested for non-active stream. stream_id=%s status=%s",
                stream_id,
                record.status.value,
            )
            return record

        logger.info(
            "Stopping camera recording. camera_id=%s stream_id=%s",
            runner.camera_id,
            stream_id,
        )
        runner.status = StreamStatus.STOPPING
        # Signal the supervisor task and let it write the final terminal status
        # (STOPPED or ERROR) so concurrent DB updates cannot overwrite an error.
        runner.stop_event.set()

        if runner.supervisor_task is not None:
            await asyncio.gather(runner.supervisor_task, return_exceptions=True)

        updated = await self.metadata_store.get_stream(stream_id)
        return updated or record

    async def shutdown(self) -> None:
        """Gracefully stop all active camera streams concurrently."""
        active_ids = list(self._stream_to_camera.keys())
        if not active_ids:
            logger.info("StreamManager shutdown: no active streams to stop.")
            return

        logger.info("StreamManager graceful shutdown started. active_streams=%d", len(active_ids))
        await asyncio.gather(
            *(self.stop_stream(stream_id) for stream_id in active_ids),
            return_exceptions=True,
        )
        logger.info("StreamManager graceful shutdown completed.")

    async def get_status(self, stream_id: str) -> dict[str, Any]:
        """
        Return live status, chunk counts, latest chunk, and FFmpeg PID metrics.

        Args:
            stream_id: Unique stream session identifier.

        Returns:
            Dictionary containing stream health and diagnostic values (no credentials).

        Raises:
            StreamNotFoundError: If `stream_id` does not exist in SQLite.
        """
        record = await self.metadata_store.get_stream(stream_id)
        if record is None:
            raise StreamNotFoundError(f"Stream '{stream_id}' not found")

        completed_count = await self.metadata_store.count_ready_chunks(stream_id)
        latest_chunk = await self.metadata_store.get_latest_ready_chunk(stream_id)
        process_metrics = (
            get_process_metrics(record.ffmpeg_pid)
            if record.ffmpeg_pid is not None
            else None
        )
        end_ref = record.stopped_at or utc_now()
        uptime_sec = round(max(0.0, (end_ref - record.started_at).total_seconds()), 2)

        return {
            "stream_id": record.stream_id,
            "camera_id": record.camera_id,
            "redacted_rtsp_url": record.redacted_rtsp_url,
            "status": record.status.value,
            "ffmpeg_pid": record.ffmpeg_pid,
            "completed_chunks_count": completed_count,
            "latest_chunk": latest_chunk,
            "reconnect_attempts": record.reconnect_attempts,
            "encoding_speed": record.encoding_speed,
            "encoder_fps": record.encoder_fps,
            "uptime_seconds": uptime_sec,
            "last_error": record.last_error,
            "process_metrics": process_metrics,
        }

    async def list_streams(self, status: StreamStatus | None = None) -> list[StreamRecord]:
        """
        List all known stream records, optionally filtered by status.

        Args:
            status: Optional `StreamStatus` filter.

        Returns:
            List of matching `StreamRecord` objects.
        """
        return await self.metadata_store.list_streams(status=status)
