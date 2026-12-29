"""Tests for Pydantic Settings configuration loading and validation."""

import pytest
from pydantic import ValidationError

from app.config.settings import Settings, get_settings


def test_default_settings_load_expected_values() -> None:
    """Verify default configuration values match the Approach 2 profile."""
    settings = Settings(_env_file=None)

    assert settings.app_name == "RTSP Video Chunking POC"
    assert settings.video_codec == "libx264"
    assert settings.x264_preset == "veryfast"
    assert settings.x264_crf == 23
    assert settings.x264_pix_fmt == "yuv420p"
    assert settings.x264_threads_per_camera == 2
    assert settings.keyframe_interval_sec == 5
    assert settings.segment_duration_sec == 5
    assert settings.keep_partial_last_chunk is True
    assert settings.max_active_streams == 4
    assert settings.stop_timeout_sec == 8
    assert settings.x264_maxrate is None
    assert settings.x264_bufsize is None

    # Step 1 temporary frame defaults
    assert settings.temp_frames_root == "temp_frames"
    assert settings.frame_retention_seconds == 180
    assert settings.frame_cleanup_interval_seconds == 15
    assert settings.frame_reader_lease_seconds == 30
    assert settings.max_frames_per_extraction == 20
    assert settings.max_concurrent_extractions == 2
    assert settings.opencv_workers == 2


def test_empty_bitrate_strings_convert_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty optional bitrate limits in env are treated as None."""
    monkeypatch.setenv("X264_MAXRATE", "")
    monkeypatch.setenv("X264_BUFSIZE", "   ")

    settings = Settings(_env_file=None)
    assert settings.x264_maxrate is None
    assert settings.x264_bufsize is None


def test_env_overrides_are_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify environment variables override default settings."""
    monkeypatch.setenv("X264_PRESET", "superfast")
    monkeypatch.setenv("X264_CRF", "25")
    monkeypatch.setenv("MAX_ACTIVE_STREAMS", "2")
    monkeypatch.setenv("X264_MAXRATE", "4M")
    monkeypatch.setenv("FRAME_RETENTION_SECONDS", "60")
    monkeypatch.setenv("RTSP_TRANSPORT", "UDP")

    settings = Settings(_env_file=None)
    assert settings.x264_preset == "superfast"
    assert settings.x264_crf == 25
    assert settings.max_active_streams == 2
    assert settings.x264_maxrate == "4M"
    assert settings.frame_retention_seconds == 60
    assert settings.rtsp_transport == "udp"


def test_invalid_settings_raise_validation_error() -> None:
    """Verify invalid transport, CRF, and non-positive intervals are rejected."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rtsp_transport="http")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, x264_crf=60)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, frame_retention_seconds=0)


def test_cached_get_settings_returns_settings_instance() -> None:
    """Verify get_settings returns a valid cached Settings object."""
    get_settings.cache_clear()
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.ffmpeg_path == "ffmpeg"
    assert settings.ffprobe_path == "ffprobe"
