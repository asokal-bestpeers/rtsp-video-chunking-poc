"""Unit tests for Step 2 ChunkStorage and SQLite WAL MetadataStore."""

import asyncio
from datetime import timedelta
from pathlib import Path

import pytest

from app.models.domain import (
    ChunkRecord,
    ExtractedFrameRecord,
    StreamRecord,
    utc_now,
)
from app.models.enums import ChunkStatus, FrameStatus, ProcessingStatus, StreamStatus
from app.services.chunk_storage import (
    ChunkStorage,
    InvalidIdentifierError,
    UnsafePathError,
    validate_camera_id,
)
from app.services.metadata_store import (
    DuplicateActiveStreamError,
    DuplicateChunkError,
    MetadataStore,
)


def _make_stream(stream_id: str, camera_id: str = "camera_001") -> StreamRecord:
    now = utc_now()
    return StreamRecord(
        stream_id=stream_id,
        camera_id=camera_id,
        redacted_rtsp_url="rtsp://***:***@192.168.1.10:554/stream",
        status=StreamStatus.RUNNING,
        video_codec="libx264",
        preset="veryfast",
        crf=23,
        threads=2,
        keyframe_interval_sec=5.0,
        target_segment_sec=5.0,
        next_sequence_number=1,
        reconnect_attempts=0,
        ffmpeg_pid=12345,
        encoding_speed=1.0,
        encoder_fps=25.0,
        started_at=now,
        stopped_at=None,
        last_error=None,
        updated_at=now,
    )


def _make_chunk(stream_id: str, seq: int, camera_id: str = "camera_001") -> ChunkRecord:
    now = utc_now()
    return ChunkRecord(
        chunk_id=f"{camera_id}_{seq:06d}",
        stream_id=stream_id,
        camera_id=camera_id,
        sequence_number=seq,
        file_path=f"{camera_id}/completed/chunk_{seq:06d}.mp4",
        start_timestamp=now,
        end_timestamp=now + timedelta(seconds=5),
        actual_duration_sec=5.0,
        duration_delta_sec=0.0,
        file_size_bytes=100_000,
        width=1280,
        height=720,
        fps=25.0,
        output_codec="h264",
        pix_fmt="yuv420p",
        is_partial=False,
        status=ChunkStatus.READY,
        processing_status=ProcessingStatus.UNPROCESSED,
        created_at=now,
    )


def test_storage_validation_and_root_separation(tmp_path: Path) -> None:
    """Verify path traversal rejection and non-overlapping roots check."""
    assert validate_camera_id("camera_001") == "camera_001"
    with pytest.raises(InvalidIdentifierError):
        validate_camera_id("../evil")
    with pytest.raises(InvalidIdentifierError):
        validate_camera_id("cam/01")

    with pytest.raises(UnsafePathError):
        ChunkStorage(tmp_path / "recordings", tmp_path / "recordings" / "frames")


def test_storage_promote_quarantine_and_safe_temp_delete(tmp_path: Path) -> None:
    """Verify atomic promotion, quarantine, and strict temp_frames deletion guard."""
    storage = ChunkStorage(tmp_path / "recordings", tmp_path / "temp_frames")
    dirs = storage.ensure_camera_dirs("camera_001")

    part_file = dirs.staging / "chunk_000001.part"
    part_file.write_bytes(b"mp4-data")
    promoted = storage.atomic_promote(part_file, "camera_001", 1)
    assert promoted == dirs.completed / "chunk_000001.mp4"
    assert promoted.exists()
    assert not part_file.exists()

    bad_part = dirs.staging / "chunk_000002.part"
    bad_part.write_bytes(b"bad")
    quarantined = storage.quarantine_file(bad_part, "camera_001", suffix="_corrupt")
    assert quarantined == dirs.quarantined / "chunk_000002_corrupt.part"
    assert quarantined.exists()

    # Safety rule: safe_delete_temp_file MUST refuse MP4 files in recordings/
    with pytest.raises(UnsafePathError):
        storage.safe_delete_temp_file(promoted)
    assert promoted.exists()

    # Valid temp frame deletion removes file and empty parent directories
    ext_dir = storage.ensure_extraction_dir("camera_001", "camera_001_000001", "ext1")
    frame_file = ext_dir / "frame_000000.jpg"
    frame_file.write_bytes(b"jpeg")
    assert storage.safe_delete_temp_file(frame_file) is True
    assert not frame_file.exists()
    assert not ext_dir.exists()
    # Idempotent when file is already gone
    assert storage.safe_delete_temp_file(frame_file) is True


def test_metadata_store_streams_chunks_and_constraints(tmp_path: Path) -> None:
    """Verify WAL DB creation, unique active stream rule, and chunk ordering."""
    async def _run() -> None:
        store = MetadataStore(tmp_path / "data" / "metadata.db")
        await store.initialize()

        s1 = await store.create_stream(_make_stream("stream-1", "camera_001"))
        assert (await store.get_active_stream_for_camera("camera_001")).stream_id == s1.stream_id

        # Second active stream for same camera must fail
        with pytest.raises(DuplicateActiveStreamError):
            await store.create_stream(_make_stream("stream-2", "camera_001"))

        # Insert chunks out of order and verify ascending sequence query
        await store.create_chunk(_make_chunk("stream-1", 2))
        await store.create_chunk(_make_chunk("stream-1", 1))
        with pytest.raises(DuplicateChunkError):
            await store.create_chunk(_make_chunk("stream-1", 1))

        chunks = await store.list_chunks_for_stream("stream-1")
        assert [c.sequence_number for c in chunks] == [1, 2]
        assert await store.count_ready_chunks("stream-1") == 2
        assert (await store.get_latest_ready_chunk("stream-1")).sequence_number == 2
        assert await store.get_max_sequence_number("camera_001") == 2

        # Stopping frees camera for a new stream session
        await store.update_stream_status(
            "stream-1", StreamStatus.STOPPED, stopped_at=utc_now()
        )
        s2 = await store.create_stream(_make_stream("stream-2", "camera_001"))
        assert s2.stream_id == "stream-2"

    asyncio.run(_run())


def test_metadata_store_frame_ttl_leases_and_cleanup_claims(tmp_path: Path) -> None:
    """Verify TTL filtering, reader lease protection, atomic delete claim, and reset."""
    async def _run() -> None:
        store = MetadataStore(tmp_path / "data" / "metadata.db")
        await store.initialize()
        await store.create_stream(_make_stream("stream-1", "camera_001"))
        await store.create_chunk(_make_chunk("stream-1", 1))

        now = utc_now()
        active_frame = ExtractedFrameRecord(
            frame_id="frame-active",
            extraction_id="ext-1",
            chunk_id="camera_001_000001",
            camera_id="camera_001",
            frame_index=0,
            pts_ms=0.0,
            frame_timestamp=now,
            file_path="camera_001/camera_001_000001/ext-1/frame_000000.jpg",
            file_size_bytes=5000,
            width=640,
            height=360,
            created_at=now,
            expires_at=now + timedelta(seconds=180),
            status=FrameStatus.READY,
        )
        expired_frame = ExtractedFrameRecord(
            frame_id="frame-expired",
            extraction_id="ext-1",
            chunk_id="camera_001_000001",
            camera_id="camera_001",
            frame_index=10,
            pts_ms=400.0,
            frame_timestamp=now,
            file_path="camera_001/camera_001_000001/ext-1/frame_000010.jpg",
            file_size_bytes=5000,
            width=640,
            height=360,
            created_at=now - timedelta(seconds=200),
            expires_at=now - timedelta(seconds=20),
            status=FrameStatus.READY,
        )
        await store.create_extracted_frames([active_frame, expired_frame])

        # Only unexpired frame is returned to API
        visible = await store.list_active_frames_for_chunk("camera_001_000001", now=now)
        assert [f.frame_id for f in visible] == ["frame-active"]

        # Lease cannot be acquired on expired frame
        assert (
            await store.acquire_frame_reader_lease("frame-expired", now=now)
        ) is None

        # Lease on active frame pauses deletion even after expiry until released
        leased = await store.acquire_frame_reader_lease(
            "frame-active", lease_seconds=30, now=now
        )
        assert leased is not None and leased.active_readers == 1
        assert (
            await store.claim_frame_for_deletion(
                "frame-active", now=now + timedelta(seconds=10)
            )
        ) is False

        # Expired frame without lease can only be claimed once atomically
        assert await store.claim_frame_for_deletion("frame-expired", now=now) is True
        assert await store.claim_frame_for_deletion("frame-expired", now=now) is False

        # Failure retry + reset stuck claims after restart
        await store.mark_frame_delete_failed("frame-expired", "permission denied")
        failed = await store.get_frame("frame-expired")
        assert failed.status == FrameStatus.DELETE_FAILED
        assert failed.delete_attempts == 1

        assert await store.claim_frame_for_deletion("frame-expired", now=now) is True
        reset_count = await store.reset_stuck_leases_and_claims(now=now)
        assert reset_count >= 1
        recovered = await store.get_frame("frame-expired")
        assert recovered.status == FrameStatus.EXPIRED

        await store.mark_frame_deleted("frame-expired", now=now)
        assert (await store.get_frame("frame-expired")).status == FrameStatus.DELETED

    asyncio.run(_run())
