"""Unit tests for Step 1 models, redaction, logging, locking, and metrics."""

import logging
import os
from pathlib import Path

import pytest

from app.models.domain import format_utc, parse_utc, utc_now
from app.models.enums import ACTIVE_STREAM_STATUSES, StreamStatus
from app.utils.locking import CameraFileLock, FileLockError
from app.utils.logging import RedactingFilter
from app.utils.redaction import redact_rtsp_url, redact_text
from app.utils.system_metrics import get_host_metrics, get_process_metrics


def test_redact_rtsp_url_variants() -> None:
    """Verify credentials and sensitive query tokens are masked in all variants."""
    assert (
        redact_rtsp_url("rtsp://admin:secret123@192.168.1.10:554/stream1")
        == "rtsp://***:***@192.168.1.10:554/stream1"
    )
    assert (
        redact_rtsp_url("rtsps://user:p@ss:word@cam.local:322/live/ch0")
        == "rtsps://***:***@cam.local:322/live/ch0"
    )
    assert (
        redact_rtsp_url("rtsp://admin:p%40ss%231@10.0.0.5:554/h264?token=abc&ch=1")
        == "rtsp://***:***@10.0.0.5:554/h264?token=%2A%2A%2A&ch=1"
    )
    assert (
        redact_rtsp_url("rtsp://192.168.1.10:554/stream1")
        == "rtsp://192.168.1.10:554/stream1"
    )


def test_redact_text_masks_embedded_urls() -> None:
    """Verify embedded RTSP credentials are redacted from arbitrary error text."""
    raw = "Failed opening rtsp://admin:SuperSecret@10.0.0.2:554/main (401 Unauthorized)"
    sanitized = redact_text(raw)
    assert "SuperSecret" not in sanitized
    assert "admin" not in sanitized
    assert "rtsp://***:***@10.0.0.2:554/main" in sanitized


def test_logging_redacting_filter() -> None:
    """Verify RedactingFilter strips credentials from msg and args."""
    flt = RedactingFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Error on %s",
        args=("rtsp://camuser:campass@192.168.1.2:554/live",),
        exc_info=None,
    )
    assert flt.filter(record) is True
    rendered = record.getMessage()
    assert "campass" not in rendered
    assert "rtsp://***:***@192.168.1.2:554/live" in rendered


def test_utc_format_and_parse_roundtrip() -> None:
    """Verify fixed-width UTC ISO formatting round-trips accurately."""
    now = utc_now()
    formatted = format_utc(now)
    assert formatted.endswith("Z")
    parsed = parse_utc(formatted)
    assert parsed == now


def test_active_stream_statuses() -> None:
    """Verify terminal statuses are excluded from ACTIVE_STREAM_STATUSES."""
    assert StreamStatus.RUNNING in ACTIVE_STREAM_STATUSES
    assert StreamStatus.STOPPED not in ACTIVE_STREAM_STATUSES
    assert StreamStatus.ERROR not in ACTIVE_STREAM_STATUSES


def test_camera_file_lock_prevents_double_acquire(tmp_path: Path) -> None:
    """Verify a held flock blocks a second acquire until released."""
    lock_path = tmp_path / "camera.lock"
    lock1 = CameraFileLock(lock_path)
    lock2 = CameraFileLock(lock_path)

    with lock1:
        assert lock1.is_locked is True
        with pytest.raises(FileLockError):
            lock2.acquire()

    assert lock1.is_locked is False
    with lock2:
        assert lock2.is_locked is True


def test_system_metrics_return_valid_snapshots() -> None:
    """Verify psutil host and current-process metrics return sensible values."""
    host = get_host_metrics()
    assert host.cpu_count >= 1
    assert host.ram_total_mb > 0
    assert host.ram_available_mb > 0

    proc = get_process_metrics(os.getpid())
    assert proc is not None
    assert proc.rss_mb > 0
    assert get_process_metrics(999_999_999) is None
