"""Async FFmpeg recorder that turns one live RTSP stream into ~5s MP4 chunks.

Why this file exists:
    Owns a single FFmpeg subprocess per camera using Approach 2 (`libx264`
    re-encoding with forced closed keyframes). Runs asynchronously with
    `asyncio.create_subprocess_exec()` (never `shell=True`) and drains stdout
    progress and redacted stderr in separate tasks so pipes never deadlock.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from app.config.settings import Settings
from app.models.domain import EncodingConfig
from app.utils.redaction import redact_text

logger = logging.getLogger(__name__)

# Keep the last 50 redacted stderr lines in memory for error diagnostics.
_STDERR_RING_SIZE = 50


@dataclass(frozen=True)
class RecorderProgress:
    """Latest progress metrics parsed from FFmpeg's `-progress pipe:1` output."""

    frame: int = 0
    fps: float = 0.0
    speed: float | None = None
    out_time_ms: int = 0
    drop_frames: int = 0
    updated_at_mono: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class RecorderExitInfo:
    """Summary returned after an FFmpeg subprocess exits or is stopped."""

    return_code: int | None
    classified_error: str | None
    last_stderr_lines: list[str]
    was_stopped_by_caller: bool = False


ProgressCallback = Callable[[RecorderProgress], Awaitable[None] | None]


def classify_ffmpeg_error(stderr_lines: list[str], return_code: int | None) -> str | None:
    """
    Map redacted FFmpeg error output into a simple error category.

    StreamManager uses this category to decide whether to retry (e.g. network
    timeout) or stop permanently (e.g. wrong password or disk full).

    Args:
        stderr_lines: Recent redacted stderr lines from FFmpeg.
        return_code: Subprocess exit code.

    Returns:
        Category string such as 'auth_failed' or 'network_timeout', or `None`
        when FFmpeg exited cleanly (`return_code == 0`).
    """
    if return_code == 0:
        return None

    joined = "\n".join(stderr_lines).lower()

    if any(token in joined for token in ("401 unauthorized", "403 forbidden", "unauthorized")):
        return "auth_failed"
    if any(token in joined for token in ("no space left on device", "enospc", "disk full")):
        return "disk_full"
    if any(token in joined for token in ("404 not found", "stream not found")):
        return "not_found"
    if any(
        token in joined
        for token in (
            "invalid data found",
            "protocol not found",
            "unsupported protocol",
            "invalid argument",
            "option not found",
        )
    ):
        return "invalid_input"
    if any(
        token in joined
        for token in (
            "connection timed out",
            "timed out",
            "connection refused",
            "network is unreachable",
            "name or service not known",
            "end of file",
            "server returned 5",
            "broken pipe",
            "connection reset",
        )
    ):
        return "network_timeout"
    if return_code is not None and return_code != 0:
        return "unknown"
    return None


def _parse_speed(raw_speed: str | None) -> float | None:
    """
    Parse FFmpeg speed strings like '1.02x' into a float.

    Args:
        raw_speed: Speed text from `-progress pipe:1`.

    Returns:
        Float multiplier (e.g. 1.02), or `None` if unavailable.
    """
    if not raw_speed:
        return None
    cleaned = raw_speed.strip().rstrip("x").strip()
    if not cleaned or cleaned.upper() == "N/A":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def build_ffmpeg_command(
    rtsp_url: str,
    staging_pattern: str | Path,
    segment_list_path: str | Path,
    start_sequence: int,
    encoding_config: EncodingConfig,
    settings: Settings,
) -> list[str]:
    """
    Build the FFmpeg argument list for `libx264` re-encoding and segmentation.

    Never builds a shell command string. Input flags (`-rtsp_transport`,
    `-timeout`) are placed strictly before `-i` as required by FFmpeg.

    Args:
        rtsp_url: Verified RTSP/RTSPS camera URL (must never be logged raw).
        staging_pattern: Output pattern such as `.staging/chunk_%06d.part`.
        segment_list_path: Per-run live CSV path for closed segment notifications.
        start_sequence: First chunk sequence number for this FFmpeg run.
        encoding_config: `EncodingConfig` snapshot for H.264 encoding.
        settings: Application `Settings` instance.

    Returns:
        List of command arguments ready for `asyncio.create_subprocess_exec()`.
    """
    keyframe_sec = max(1, int(encoding_config.keyframe_interval_sec))
    segment_sec = max(1, int(encoding_config.target_segment_sec))

    # Keep x264's automatic max GOP at or above 5s even on 60 FPS cameras so
    # it does not insert an unexpected early keyframe before our forced one.
    max_keyint = max(300, keyframe_sec * 60)

    cmd: list[str] = [
        settings.ffmpeg_path,
        "-hide_banner",
        "-loglevel", "warning",
        "-nostats",
        "-progress", "pipe:1",
        # Input options MUST appear before '-i'.
        "-rtsp_transport", settings.rtsp_transport,
        "-timeout", str(settings.rtsp_timeout_us),  # Microseconds (10s default)
    ]

    if settings.use_wallclock_timestamps:
        cmd.extend(["-use_wallclock_as_timestamps", "1"])

    cmd.extend(["-i", rtsp_url])

    # Select primary video stream; drop audio by default to avoid G.711-in-MP4 issues.
    cmd.extend(["-map", "0:v:0"])
    if settings.enable_audio:
        cmd.extend(["-map", "0:a?", "-c:a", "aac"])
    else:
        cmd.append("-an")

    # Video re-encoding settings (Approach 2: libx264).
    cmd.extend(
        [
            "-c:v", encoding_config.video_codec,
            "-preset", encoding_config.preset,
            "-crf", str(encoding_config.crf),
            "-pix_fmt", encoding_config.pix_fmt,
            "-threads", str(encoding_config.threads),
        ]
    )

    if encoding_config.maxrate:
        cmd.extend(["-maxrate", encoding_config.maxrate])
    if encoding_config.bufsize:
        cmd.extend(["-bufsize", encoding_config.bufsize])

    # Force closed IDR keyframes approximately every keyframe_sec; disable scene cuts.
    cmd.extend(
        [
            "-sc_threshold", "0",
            "-force_key_frames", f"expr:gte(t,n_forced*{keyframe_sec})",
            "-x264-params", f"scenecut=0:open-gop=0:keyint={max_keyint}:min-keyint=1",
        ]
    )

    # Explicitly specify MP4 container because staging filenames end in '.part'.
    cmd.extend(
        [
            "-f", "segment",
            "-segment_time", str(segment_sec),
            "-segment_format", "mp4",
        ]
    )
    if settings.enable_faststart:
        cmd.extend(["-segment_format_options", "movflags=+faststart"])

    cmd.extend(
        [
            "-segment_list", str(segment_list_path),
            "-segment_list_type", "csv",
            "-segment_list_flags", "+live",  # Flush each closed chunk to CSV right away
            "-segment_start_number", str(max(0, start_sequence)),
            "-reset_timestamps", "1",        # Each chunk starts cleanly at ~0.0s
            str(staging_pattern),
        ]
    )
    return cmd


class FFmpegRecorder:
    """Manages one long-running FFmpeg subprocess for a single camera.

    Started and supervised by StreamManager. Exposes live progress, PID, stall
    detection, and graceful SIGTERM -> SIGKILL shutdown.
    """

    def __init__(
        self,
        *,
        camera_id: str,
        rtsp_url: str,
        staging_pattern: str | Path,
        segment_list_path: str | Path,
        start_sequence: int,
        encoding_config: EncodingConfig,
        settings: Settings,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        """
        Prepare a recorder instance (does not start FFmpeg until `start()` is called).

        Args:
            camera_id: Camera identifier used in logs and task names.
            rtsp_url: Verified RTSP/RTSPS camera URL (never logged raw).
            staging_pattern: Staging output filename pattern.
            segment_list_path: Per-run segment CSV file path.
            start_sequence: First chunk sequence number for this run.
            encoding_config: Encoding profile snapshot.
            settings: Application settings.
            on_progress: Optional async/sync callback invoked on progress updates.
        """
        self.camera_id = camera_id
        self._rtsp_url = rtsp_url
        self.staging_pattern = Path(staging_pattern)
        self.segment_list_path = Path(segment_list_path)
        self.start_sequence = start_sequence
        self.encoding_config = encoding_config
        self.settings = settings
        self._on_progress = on_progress

        self._proc: asyncio.subprocess.Process | None = None
        self._progress_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_buffer: deque[str] = deque(maxlen=_STDERR_RING_SIZE)
        self._latest_progress: RecorderProgress | None = None
        self._started_at_mono: float | None = None
        self._stopped_by_caller = False
        self._exit_info: RecorderExitInfo | None = None

    @property
    def pid(self) -> int | None:
        """Return the active FFmpeg process ID, or `None` before start."""
        return self._proc.pid if self._proc is not None else None

    @property
    def is_running(self) -> bool:
        """Return True while the FFmpeg subprocess is alive."""
        return self._proc is not None and self._proc.returncode is None

    @property
    def latest_progress(self) -> RecorderProgress | None:
        """Return the latest parsed progress update from FFmpeg, if any."""
        return self._latest_progress

    @property
    def last_progress_at(self) -> float | None:
        """Return monotonic timestamp of latest frame progress (or process start)."""
        if self._latest_progress is not None:
            return self._latest_progress.updated_at_mono
        return self._started_at_mono

    @property
    def last_stderr_lines(self) -> list[str]:
        """Return a copy of recent redacted FFmpeg stderr lines."""
        return list(self._stderr_buffer)

    async def start(self) -> int:
        """
        Launch FFmpeg asynchronously and start non-blocking pipe readers.

        Returns:
            Operating-system PID of the launched FFmpeg subprocess.

        Raises:
            RuntimeError: If this recorder already has a running FFmpeg process.
            OSError: If FFmpeg cannot be started.
        """
        if self.is_running:
            raise RuntimeError(f"FFmpegRecorder for '{self.camera_id}' is already running")

        self.segment_list_path.parent.mkdir(parents=True, exist_ok=True)
        self.staging_pattern.parent.mkdir(parents=True, exist_ok=True)

        logger.debug(
            "Preparing FFmpeg command. camera_id=%s chunk_sequence=%d codec=%s "
            "preset=%s crf=%d threads=%d segment_sec=%d",
            self.camera_id,
            self.start_sequence,
            self.encoding_config.video_codec,
            self.encoding_config.preset,
            self.encoding_config.crf,
            self.encoding_config.threads,
            self.encoding_config.target_segment_sec,
        )
        cmd = build_ffmpeg_command(
            rtsp_url=self._rtsp_url,
            staging_pattern=self.staging_pattern,
            segment_list_path=self.segment_list_path,
            start_sequence=self.start_sequence,
            encoding_config=self.encoding_config,
            settings=self.settings,
        )

        # Never log `cmd` itself because it contains the raw RTSP URL.
        logger.info("Starting FFmpeg process. camera_id=%s", self.camera_id)

        # start_new_session=True places FFmpeg in its own process group so SIGTERM
        # shuts down only FFmpeg without affecting FastAPI.
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._started_at_mono = time.monotonic()
        self._stopped_by_caller = False
        self._exit_info = None

        self._progress_task = asyncio.create_task(
            self._consume_progress(),
            name=f"ffmpeg-progress-{self.camera_id}",
        )
        self._stderr_task = asyncio.create_task(
            self._consume_stderr(),
            name=f"ffmpeg-stderr-{self.camera_id}",
        )

        logger.info(
            "FFmpeg process started successfully. camera_id=%s pid=%s chunk_sequence=%d",
            self.camera_id,
            self._proc.pid,
            self.start_sequence,
        )
        return self._proc.pid

    async def _consume_progress(self) -> None:
        """Read structured `key=value` progress updates from stdout without blocking."""
        if self._proc is None or self._proc.stdout is None:
            return

        current_block: dict[str, str] = {}
        try:
            while True:
                raw_line = await self._proc.stdout.readline()
                if not raw_line:
                    break

                line = raw_line.decode("utf-8", errors="replace").strip()
                if "=" not in line:
                    continue

                key, value = line.split("=", 1)
                clean_key = key.strip()
                current_block[clean_key] = value.strip()

                if clean_key == "progress":
                    progress = self._build_progress(current_block)
                    self._latest_progress = progress
                    current_block.clear()

                    logger.debug(
                        "FFmpeg progress. camera_id=%s frame=%d fps=%.1f speed=%s drops=%d",
                        self.camera_id,
                        progress.frame,
                        progress.fps,
                        progress.speed,
                        progress.drop_frames,
                    )

                    if self._on_progress is not None:
                        callback_result = self._on_progress(progress)
                        if asyncio.iscoroutine(callback_result):
                            await callback_result
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive pipe guard
            logger.warning(
                "Progress reader failed. camera_id=%s error_type=%s error=%s",
                self.camera_id,
                type(exc).__name__,
                redact_text(str(exc)),
            )

    def _build_progress(self, block: dict[str, str]) -> RecorderProgress:
        """
        Convert one completed progress block into a `RecorderProgress` object.

        Args:
            block: Key-value lines accumulated between `progress=` markers.

        Returns:
            Updated `RecorderProgress`.
        """
        previous = self._latest_progress
        try:
            frame = int(block.get("frame", previous.frame if previous else 0))
        except ValueError:
            frame = previous.frame if previous else 0

        try:
            fps = float(block.get("fps", previous.fps if previous else 0.0))
        except ValueError:
            fps = previous.fps if previous else 0.0

        try:
            out_time_ms = int(block.get("out_time_ms", previous.out_time_ms if previous else 0))
        except ValueError:
            out_time_ms = previous.out_time_ms if previous else 0

        try:
            drop_frames = int(block.get("drop_frames", previous.drop_frames if previous else 0))
        except ValueError:
            drop_frames = previous.drop_frames if previous else 0

        speed = _parse_speed(block.get("speed"))
        if speed is None and previous is not None:
            speed = previous.speed

        # Only advance the stall timer when frames or output time actually progress.
        frame_advanced = (
            previous is None
            or frame > previous.frame
            or out_time_ms > previous.out_time_ms
        )
        updated_at = time.monotonic() if frame_advanced else previous.updated_at_mono

        return RecorderProgress(
            frame=frame,
            fps=round(fps, 2),
            speed=speed,
            out_time_ms=out_time_ms,
            drop_frames=drop_frames,
            updated_at_mono=updated_at,
        )

    async def _consume_stderr(self) -> None:
        """Drain FFmpeg stderr continuously and redact credentials before storing."""
        if self._proc is None or self._proc.stderr is None:
            return

        try:
            while True:
                raw_line = await self._proc.stderr.readline()
                if not raw_line:
                    break

                line = redact_text(raw_line.decode("utf-8", errors="replace").strip())
                if not line:
                    continue

                self._stderr_buffer.append(line)
                logger.warning("FFmpeg stderr. camera_id=%s message=%s", self.camera_id, line)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive pipe guard
            logger.warning(
                "Stderr reader failed. camera_id=%s error_type=%s error=%s",
                self.camera_id,
                type(exc).__name__,
                redact_text(str(exc)),
            )

    def is_stalled(self, now_mono: float, stall_timeout_sec: float) -> bool:
        """
        Check whether FFmpeg is alive but stopped receiving/encoding new frames.

        Args:
            now_mono: Current monotonic timestamp (`time.monotonic()`).
            stall_timeout_sec: Seconds without progress before declaring a stall.

        Returns:
            True if FFmpeg is running and has stalled past `stall_timeout_sec`.
        """
        if not self.is_running:
            return False
        anchor = self.last_progress_at
        if anchor is None:
            return False
        return (now_mono - anchor) > stall_timeout_sec

    async def _drain_readers(self) -> None:
        """Wait briefly for stdout and stderr tasks to finish draining buffered output."""
        tasks = [task for task in (self._progress_task, self._stderr_task) if task is not None]
        if not tasks:
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=3.0,
            )
        except asyncio.TimeoutError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def wait(self) -> RecorderExitInfo:
        """
        Wait for FFmpeg to terminate, drain its pipes, and classify exit status.

        Returns:
            `RecorderExitInfo` containing return code, error type, and redacted stderr.
        """
        if self._exit_info is not None:
            return self._exit_info
        if self._proc is None:
            self._exit_info = RecorderExitInfo(
                return_code=None,
                classified_error="unknown",
                last_stderr_lines=[],
                was_stopped_by_caller=self._stopped_by_caller,
            )
            return self._exit_info

        return_code = await self._proc.wait()
        await self._drain_readers()

        stderr_lines = list(self._stderr_buffer)
        classified_error = (
            None
            if self._stopped_by_caller
            else classify_ffmpeg_error(stderr_lines, return_code)
        )
        self._exit_info = RecorderExitInfo(
            return_code=return_code,
            classified_error=classified_error,
            last_stderr_lines=stderr_lines,
            was_stopped_by_caller=self._stopped_by_caller,
        )

        if self._stopped_by_caller or return_code == 0:
            logger.info(
                "FFmpeg process exited. camera_id=%s pid=%s return_code=%s",
                self.camera_id,
                self._proc.pid,
                return_code,
            )
        else:
            logger.error(
                "FFmpeg process failed. camera_id=%s pid=%s return_code=%s error_type=%s",
                self.camera_id,
                self._proc.pid,
                return_code,
                classified_error,
            )
        return self._exit_info

    async def stop(self, timeout_sec: float | None = None) -> RecorderExitInfo:
        """
        Stop FFmpeg gracefully with SIGTERM so it closes the current MP4 cleanly.

        Falls back to SIGKILL only if FFmpeg does not exit within `timeout_sec`.

        Args:
            timeout_sec: Seconds to wait for graceful exit (defaults to settings value).

        Returns:
            `RecorderExitInfo` describing how FFmpeg exited.
        """
        wait_sec = self.settings.stop_timeout_sec if timeout_sec is None else timeout_sec
        self._stopped_by_caller = True

        if self._proc is None or self._proc.returncode is not None:
            return await self.wait()

        pid = self._proc.pid
        logger.info(
            "Requesting graceful FFmpeg shutdown (SIGTERM). camera_id=%s pid=%s timeout_sec=%s",
            self.camera_id,
            pid,
            wait_sec,
        )

        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            return await self.wait()

        try:
            # Wait for FFmpeg to flush remaining frames and write the MP4 trailer.
            await asyncio.wait_for(self._proc.wait(), timeout=wait_sec)
        except asyncio.TimeoutError:
            logger.warning(
                "FFmpeg did not exit in time; forcing termination (SIGKILL). "
                "camera_id=%s pid=%s timeout_sec=%s",
                self.camera_id,
                pid,
                wait_sec,
            )
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await self._proc.wait()

        return await self.wait()
