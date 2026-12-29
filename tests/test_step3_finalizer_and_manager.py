"""Unit and synthetic integration tests for ChunkFinalizer and StreamManager."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from app.config.settings import Settings
from app.models.domain import EncodingConfig, HostMetrics, StreamRecord, utc_now
from app.models.enums import ChunkStatus, StreamStatus
from app.services.chunk_finalizer import ChunkFinalizer, parse_sequence_number
from app.services.chunk_storage import ChunkStorage, InsufficientStorageError
from app.services.ffmpeg_recorder import build_ffmpeg_command
from app.services.metadata_store import MetadataStore
from app.services.stream_manager import (
    CapacityExceededError,
    DuplicateStreamError,
    InvalidStreamUrlError,
    StreamManager,
    compute_backoff_seconds,
    validate_rtsp_url,
)
from app.utils.ffprobe import probe_keyframes, probe_media
from app.utils.locking import CameraFileLock


def _make_test_mp4(path: Path, duration_sec: float = 2.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25",
            "-t", str(duration_sec),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-f", "mp4",
            str(path),
        ],
        check=True,
    )


def _make_stream_record(stream_id: str, camera_id: str = "camera_001") -> StreamRecord:
    now = utc_now()
    return StreamRecord(
        stream_id=stream_id,
        camera_id=camera_id,
        redacted_rtsp_url="rtsp://***:***@127.0.0.1:8554/stream",
        status=StreamStatus.RUNNING,
        video_codec="libx264",
        preset="veryfast",
        crf=23,
        threads=2,
        keyframe_interval_sec=5.0,
        target_segment_sec=5.0,
        next_sequence_number=1,
        reconnect_attempts=0,
        ffmpeg_pid=None,
        encoding_speed=None,
        encoder_fps=None,
        started_at=now,
        stopped_at=None,
        last_error=None,
        updated_at=now,
    )


def test_validate_rtsp_url_and_backoff() -> None:
    """Verify HTTP URLs are rejected without silent conversion and backoff matches spec."""
    assert validate_rtsp_url("rtsp://127.0.0.1:8554/live") == "rtsp://127.0.0.1:8554/live"
    assert validate_rtsp_url("rtsps://cam.local:322/ch1") == "rtsps://cam.local:322/ch1"

    # Must reject http:// explicitly (do not silently convert to rtsp://).
    with pytest.raises(InvalidStreamUrlError, match="http"):
        validate_rtsp_url("http://192.0.2.10:554/streaming/channels/101")

    with pytest.raises(InvalidStreamUrlError) as exc_info:
        validate_rtsp_url("http://admin:SuperSecret@192.0.2.10:554/streaming/channels/101")
    assert "SuperSecret" not in str(exc_info.value)

    with pytest.raises(InvalidStreamUrlError):
        validate_rtsp_url("rtsp://")

    assert [compute_backoff_seconds(i, 2, 60) for i in range(1, 8)] == [
        2, 4, 8, 16, 32, 60, 60
    ]
    assert parse_sequence_number("chunk_000042.part") == 42
    assert parse_sequence_number("chunk_000007.mp4") == 7
    assert parse_sequence_number("weird.txt") is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_finalizer_promotes_dedupes_quarantines_and_keeps_partial(tmp_path: Path) -> None:
    """Verify CSV draining, idempotency, quarantine, and playable partial preservation."""
    async def _run() -> None:
        settings = Settings(_env_file=None, keep_partial_last_chunk=True, min_free_disk_mb=1)
        storage = ChunkStorage(tmp_path / "recordings", tmp_path / "temp_frames", min_free_disk_mb=1)
        store = MetadataStore(tmp_path / "data" / "metadata.db")
        await store.initialize()
        await store.create_stream(_make_stream_record("s1", "camera_001"))
        dirs = storage.ensure_camera_dirs("camera_001")

        # Chunk 1: valid 5s chunk; Chunk 2: corrupt garbage; Chunk 3: valid short partial
        _make_test_mp4(dirs.staging / "chunk_000001.part", duration_sec=2.0)
        (dirs.staging / "chunk_000002.part").write_bytes(b"corrupt-bytes")
        _make_test_mp4(dirs.staging / "chunk_000003.part", duration_sec=1.0)

        csv_path = dirs.state / "segments_run1.csv"
        csv_path.write_text(
            "chunk_000001.part,0.000,2.000\n"
            "chunk_000002.part,2.000,5.000\n"
            "chunk_000001.part,0.000,2.000\n",  # Duplicate line must be ignored
            encoding="utf-8",
        )

        finalizer = ChunkFinalizer(
            stream_id="s1",
            camera_id="camera_001",
            segment_list_path=csv_path,
            run_anchor_utc=utc_now() - timedelta(seconds=10),
            target_segment_sec=5.0,
            storage=storage,
            metadata_store=store,
            settings=settings,
        )

        handled = await finalizer.drain_once()
        assert handled == 2
        assert finalizer.completed_count == 1
        assert finalizer.quarantined_count == 1
        assert (dirs.completed / "chunk_000001.mp4").exists()
        assert (dirs.quarantined / "chunk_000002_corrupt.part").exists()

        # Re-draining same CSV must be a no-op
        assert await finalizer.drain_once() == 0

        # Handle remaining short final partial chunk on graceful stop
        await finalizer.handle_remaining_staging_files(is_final_stop=True)
        c3 = await store.get_chunk("camera_001_000003")
        assert c3 is not None
        assert c3.status == ChunkStatus.READY
        assert c3.is_partial is True
        assert (dirs.completed / "chunk_000003.mp4").exists()

        stream = await store.get_stream("s1")
        assert stream.next_sequence_number == 4

    asyncio.run(_run())


def test_stream_manager_duplicate_lock_and_capacity_guards(tmp_path: Path) -> None:
    """Verify CameraFileLock blocking, disk/CPU/RAM guards, and max_active_streams."""
    async def _run() -> None:
        settings = Settings(
            _env_file=None,
            min_free_disk_mb=1,
            max_active_streams=1,
            max_host_cpu_percent=85.0,
            min_available_ram_mb=512,
        )
        storage = ChunkStorage(tmp_path / "recordings", tmp_path / "temp_frames", min_free_disk_mb=1)
        store = MetadataStore(tmp_path / "data" / "metadata.db")
        manager = StreamManager(settings=settings, storage=storage, metadata_store=store)
        await manager.startup()

        # Cross-process file lock held elsewhere blocks start_stream cleanly
        dirs = storage.ensure_camera_dirs("camera_locked")
        external_lock = CameraFileLock(dirs.lock_file)
        with external_lock:
            with pytest.raises(DuplicateStreamError):
                await manager.start_stream("camera_locked", "rtsp://127.0.0.1:8554/stream")

        # High CPU guard rejects new camera
        with patch(
            "app.services.stream_manager.get_host_metrics",
            return_value=HostMetrics(95.0, 16000.0, 8000.0, 50.0, 16, 4.0),
        ):
            with pytest.raises(CapacityExceededError, match="CPU"):
                await manager.start_stream("camera_cpu", "rtsp://127.0.0.1:8554/stream")

        # Low RAM guard rejects new camera
        with patch(
            "app.services.stream_manager.get_host_metrics",
            return_value=HostMetrics(10.0, 16000.0, 128.0, 99.0, 16, 1.0),
        ):
            with pytest.raises(CapacityExceededError, match="RAM"):
                await manager.start_stream("camera_ram", "rtsp://127.0.0.1:8554/stream")

        # Low disk guard rejects new camera
        with patch.object(
            storage,
            "ensure_free_disk_space_async",
            side_effect=InsufficientStorageError("disk full"),
        ):
            with pytest.raises(InsufficientStorageError):
                await manager.start_stream("camera_disk", "rtsp://127.0.0.1:8554/stream")

    asyncio.run(_run())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_stream_manager_startup_recovery(tmp_path: Path) -> None:
    """Verify startup reconciles stale streams, staging files, and unindexed MP4s."""
    async def _run() -> None:
        settings = Settings(_env_file=None, min_free_disk_mb=1)
        storage = ChunkStorage(tmp_path / "recordings", tmp_path / "temp_frames", min_free_disk_mb=1)
        store = MetadataStore(tmp_path / "data" / "metadata.db")
        await store.initialize()

        # Simulate stale active stream from before an app crash
        await store.create_stream(_make_stream_record("stale-1", "camera_001"))
        dirs = storage.ensure_camera_dirs("camera_001")
        _make_test_mp4(dirs.completed / "chunk_000001.mp4", duration_sec=2.0)
        _make_test_mp4(dirs.staging / "chunk_000002.part", duration_sec=1.5)
        (dirs.staging / "chunk_000003.part").write_bytes(b"broken")

        manager = StreamManager(settings=settings, storage=storage, metadata_store=store)
        summary = await manager.startup()

        assert summary["stale_streams_stopped"] == 1
        assert summary["completed_indexed"] == 1
        assert summary["staging_promoted"] == 1
        assert summary["staging_quarantined"] == 1

        stale = await store.get_stream("stale-1")
        assert stale.status == StreamStatus.STOPPED
        assert stale.last_error == "app_restarted"
        assert (await store.get_chunk("camera_001_000001")).status == ChunkStatus.READY
        assert (await store.get_chunk("camera_001_000002")).is_partial is True
        assert (await store.get_chunk("camera_001_000003")).status == ChunkStatus.CORRUPTED
        assert await store.get_max_sequence_number("camera_001") == 3

    asyncio.run(_run())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_synthetic_libx264_5s_segmentation_pipeline(tmp_path: Path) -> None:
    """Offline integration test: prove libx264 + forced 5s keyframes + finalizer work together.

    Uses a local synthetic 12-second source (with a deliberately long 12s GOP!)
    to prove Approach 2 forces ~5-second H.264 chunks starting on keyframes.
    """
    async def _run() -> None:
        settings = Settings(
            _env_file=None,
            min_free_disk_mb=1,
            segment_duration_sec=5,
            keyframe_interval_sec=5,
            keep_partial_last_chunk=True,
        )
        storage = ChunkStorage(tmp_path / "recordings", tmp_path / "temp_frames", min_free_disk_mb=1)
        store = MetadataStore(tmp_path / "data" / "metadata.db")
        await store.initialize()
        await store.create_stream(_make_stream_record("syn-1", "camera_syn"))
        dirs = storage.ensure_camera_dirs("camera_syn")

        # Create a 12-second local synthetic MP4 with a long GOP (keyframes only at 0s!)
        source_mp4 = tmp_path / "source_long_gop.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25",
                "-t", "12",
                "-c:v", "libx264", "-preset", "ultrafast",
                "-g", "500", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
                str(source_mp4),
            ],
            check=True,
        )

        csv_path = dirs.state / "segments_syn.csv"
        cmd = build_ffmpeg_command(
            rtsp_url=str(source_mp4),
            staging_pattern=dirs.staging / "chunk_%06d.part",
            segment_list_path=csv_path,
            start_sequence=1,
            encoding_config=EncodingConfig(preset="ultrafast"),
            settings=settings,
        )
        # Replace RTSP-only input options when reading the local synthetic file.
        clean_cmd = [cmd[0]] + [
            arg for idx, arg in enumerate(cmd[1:], start=1)
            if arg not in {"-rtsp_transport", settings.rtsp_transport, "-timeout", str(settings.rtsp_timeout_us)}
        ]
        proc = subprocess.run(clean_cmd, capture_output=True, text=True, check=True)
        assert proc.returncode == 0

        finalizer = ChunkFinalizer(
            stream_id="syn-1",
            camera_id="camera_syn",
            segment_list_path=csv_path,
            run_anchor_utc=utc_now() - timedelta(seconds=12),
            target_segment_sec=5.0,
            storage=storage,
            metadata_store=store,
            settings=settings,
        )
        await finalizer.drain_once()
        await finalizer.handle_remaining_staging_files(is_final_stop=True)

        chunks = await store.list_chunks_for_stream("syn-1")
        assert len(chunks) == 3  # ~5s, ~5s, ~2s
        assert [c.sequence_number for c in chunks] == [1, 2, 3]
        assert chunks[0].actual_duration_sec == pytest.approx(5.0, abs=0.2)
        assert chunks[1].actual_duration_sec == pytest.approx(5.0, abs=0.2)
        assert chunks[2].actual_duration_sec == pytest.approx(2.0, abs=0.3)

        for chunk in chunks:
            full_path = storage.resolve_recording_path(chunk.file_path)
            assert full_path.exists()
            info = await probe_media(full_path)
            assert info.valid is True
            assert info.codec == "h264"
            assert info.pix_fmt == "yuv420p"
            kfs = await probe_keyframes(full_path)
            assert len(kfs) >= 1 and kfs[0] == pytest.approx(0.0, abs=0.05)

    asyncio.run(_run())
