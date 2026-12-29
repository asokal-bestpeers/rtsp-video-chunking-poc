"""Application configuration loaded from environment variables and `.env`.

Why this file exists:
    Centralizes all runtime settings (storage folders, FFmpeg options,
    `libx264` encoding defaults, reconnection timings, resource limits, and
    temporary frame retention) so nothing sensitive or tunable is hardcoded
    in the application code.
"""

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings for the RTSP Video Chunking POC.

    Manages values read from environment variables and the local `.env` file.
    Used across FastAPI startup, StreamManager, FFmpegRecorder, FFprobe,
    ChunkFinalizer, and storage services.
    """

    # Read values from `.env` (case-insensitive) and ignore any extra keys.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Basic application info ---
    app_name: str = "RTSP Video Chunking POC"
    app_env: str = "development"
    debug: bool = True
    host: str = "127.0.0.1"
    port: int = 8000

    # --- Permanent storage (MP4 chunks & SQLite database) ---
    recording_root: str = "recordings"
    database_path: str = "data/metadata.db"
    min_free_disk_mb: int = 1024  # Refuse new recordings below 1 GB free

    # --- Temporary extracted frames (auto-deleted after 3 minutes) ---
    # Note: cleanup only touches extracted JPEG images, never MP4 chunks.
    temp_frames_root: str = "temp_frames"
    frame_retention_seconds: int = 180          # Keep extracted frames for 3 min
    frame_cleanup_interval_seconds: int = 15    # Check for expired frames every 15s
    frame_reader_lease_seconds: int = 30        # Protect active downloads up to 30s
    max_frames_per_extraction: int = 20         # Safety cap per API request
    max_concurrent_extractions: int = 2         # Limit simultaneous OpenCV jobs
    opencv_workers: int = 2                     # Background threads for OpenCV

    # --- FFmpeg connection & reconnect settings ---
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    rtsp_transport: str = "tcp"                 # TCP avoids dropped UDP packets
    rtsp_timeout_us: int = 10_000_000           # 10 seconds (FFmpeg uses microseconds)
    ffmpeg_reconnect_base_sec: int = 2          # First wait time before retry
    ffmpeg_reconnect_max_sec: int = 60          # Longest wait time between retries
    ffmpeg_stall_timeout_multiplier: int = 3    # Stalled if no output for 3x chunk time

    # --- Video re-encoding settings (Approach 2: libx264) ---
    video_codec: str = "libx264"
    x264_preset: str = "veryfast"               # Balanced CPU vs video quality
    x264_crf: int = 23                          # Lower = sharper video, bigger files
    x264_pix_fmt: str = "yuv420p"               # Compatible with OpenCV, VLC, browsers
    x264_threads_per_camera: int = 2            # Cap threads per camera for multi-cam

    # Optional bitrate cap (leave blank in .env to let CRF control size).
    x264_maxrate: str | None = None
    x264_bufsize: str | None = None

    # --- Chunking rules ---
    keyframe_interval_sec: int = 5              # Force a new keyframe every ~5 seconds
    segment_duration_sec: int = 5               # Aim for ~5-second MP4 chunks
    enable_audio: bool = False                  # Video-only avoids MP4 audio errors
    use_wallclock_timestamps: bool = False      # Only enable for cameras with bad PTS
    enable_faststart: bool = False              # Optional MP4 flag for web playback

    # --- Recording lifecycle ---
    keep_partial_last_chunk: bool = True        # Keep valid short chunk on clean stop
    max_active_streams: int = 4                 # Starter cap on simultaneous cameras
    stop_timeout_sec: int = 8                   # Wait for FFmpeg flush before SIGKILL

    # --- Step 3 validation, resource guard & polling thresholds ---
    min_chunk_duration_sec: float = 0.5         # Short-chunk partial threshold
    max_host_cpu_percent: float = 85.0          # Refuse new cameras above this CPU %
    min_available_ram_mb: int = 512             # Refuse new cameras below this free RAM
    ffprobe_timeout_sec: float = 10.0           # Max wait time for ffprobe check
    segment_poll_interval_sec: float = 0.5      # How often finalizer checks CSV

    # --- Logging ---
    log_level: str = "INFO"

    @field_validator("x264_maxrate", "x264_bufsize", mode="before")
    @classmethod
    def _empty_string_to_none(cls, value: str | None) -> str | None:
        """
        Convert empty `.env` strings like `X264_MAXRATE=` to `None`.

        Args:
            value: Raw environment value before validation.

        Returns:
            None if the string is blank, otherwise the original value.
        """
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("rtsp_transport")
    @classmethod
    def _validate_rtsp_transport(cls, value: str) -> str:
        """
        Validate that RTSP transport is either TCP or UDP.

        Args:
            value: Transport protocol name from config.

        Returns:
            Lowercase transport name ('tcp' or 'udp').

        Raises:
            ValueError: If any other protocol is supplied.
        """
        normalized = value.strip().lower()
        if normalized not in {"tcp", "udp"}:
            raise ValueError("rtsp_transport must be 'tcp' or 'udp'")
        return normalized

    @field_validator("x264_crf")
    @classmethod
    def _validate_crf(cls, value: int) -> int:
        """
        Validate that H.264 CRF quality stays within 0..51.

        Args:
            value: Constant Rate Factor integer.

        Returns:
            Validated CRF value.

        Raises:
            ValueError: If CRF is outside 0..51.
        """
        if not 0 <= value <= 51:
            raise ValueError("x264_crf must be between 0 and 51")
        return value

    @field_validator(
        "min_free_disk_mb",
        "frame_retention_seconds",
        "frame_cleanup_interval_seconds",
        "frame_reader_lease_seconds",
        "max_frames_per_extraction",
        "max_concurrent_extractions",
        "opencv_workers",
        "rtsp_timeout_us",
        "ffmpeg_reconnect_base_sec",
        "ffmpeg_reconnect_max_sec",
        "ffmpeg_stall_timeout_multiplier",
        "x264_threads_per_camera",
        "keyframe_interval_sec",
        "segment_duration_sec",
        "max_active_streams",
        "stop_timeout_sec",
        "min_available_ram_mb",
    )
    @classmethod
    def _validate_positive_int(cls, value: int) -> int:
        """
        Ensure integer counts, timeouts, and intervals are at least 1.

        Args:
            value: Integer setting value.

        Returns:
            Validated positive integer.

        Raises:
            ValueError: If value is less than 1.
        """
        if value < 1:
            raise ValueError("value must be >= 1")
        return value

    @field_validator(
        "min_chunk_duration_sec",
        "ffprobe_timeout_sec",
        "segment_poll_interval_sec",
    )
    @classmethod
    def _validate_positive_float(cls, value: float) -> float:
        """
        Ensure float durations and timeouts are strictly greater than 0.

        Args:
            value: Floating-point setting value.

        Returns:
            Validated positive float.

        Raises:
            ValueError: If value is 0 or negative.
        """
        if value <= 0:
            raise ValueError("value must be > 0")
        return value

    @field_validator("max_host_cpu_percent")
    @classmethod
    def _validate_cpu_percent(cls, value: float) -> float:
        """
        Ensure CPU threshold is between 1% and 100%.

        Args:
            value: Maximum allowed host CPU percentage.

        Returns:
            Validated CPU percentage threshold.

        Raises:
            ValueError: If value is outside 1..100.
        """
        if not 1.0 <= value <= 100.0:
            raise ValueError("max_host_cpu_percent must be between 1 and 100")
        return value


@lru_cache
def get_settings() -> Settings:
    """
    Load application settings once and return the cached object.

    Returns:
        Cached `Settings` instance populated from environment variables and `.env`.
    """
    return Settings()
