"""Converts finished FFmpeg staging files into validated, completed MP4 chunks.

Why this file exists:
    FFmpeg writes temporary `.part` files inside `.staging/`. This service
    watches the live segment CSV produced by one FFmpeg run, validates each
    closed file with FFprobe, moves valid chunks atomically into `completed/`,
    quarantines broken files, and saves UTC metadata in SQLite.
"""

from __future__ import annotations

import asyncio
import csv
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

from app.config.settings import Settings
from app.models.domain import ChunkRecord, utc_now
from app.models.enums import ChunkStatus, ProcessingStatus
from app.services.chunk_storage import ChunkStorage
from app.services.metadata_store import DuplicateChunkError, MetadataStore
from app.utils.ffprobe import probe_media

logger = logging.getLogger(__name__)

# Extract the integer sequence number from names like "chunk_000001.part" or ".mp4".
_SEQUENCE_RE = re.compile(r"chunk_(\d+)\.(?:part|mp4)$", re.IGNORECASE)

# Log a warning when a normal (non-partial) chunk differs by more than 1.5 seconds.
_DURATION_DRIFT_WARN_SEC = 1.5


def parse_sequence_number(filename: str) -> int | None:
    """
    Extract the chunk sequence number from a chunk filename.

    Args:
        filename: File name or path like 'chunk_000042.part' or 'chunk_000042.mp4'.

    Returns:
        Integer sequence number (e.g. 42), or `None` if pattern does not match.
    """
    match = _SEQUENCE_RE.search(Path(filename).name)
    if match is None:
        return None
    return int(match.group(1))


def make_chunk_id(camera_id: str, sequence_number: int) -> str:
    """
    Build the canonical chunk ID stored in SQLite.

    Args:
        camera_id: Camera identifier.
        sequence_number: Monotonic chunk sequence number.

    Returns:
        Chunk ID string such as 'camera_001_000001'.
    """
    return f"{camera_id}_{sequence_number:06d}"


def _read_csv_entries(csv_path: Path) -> list[tuple[str, float, float]]:
    """
    Read completed rows from FFmpeg's segment CSV (`filename,start_sec,end_sec`).

    Args:
        csv_path: Path to the per-run segment CSV file.

    Returns:
        List of `(filename, start_offset_sec, end_offset_sec)` tuples.
    """
    if not csv_path.exists():
        return []

    rows: list[tuple[str, float, float]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        for parts in reader:
            if len(parts) < 3:
                continue
            raw_name = parts[0].strip()
            if not raw_name:
                continue
            try:
                start_sec = float(parts[1].strip())
                end_sec = float(parts[2].strip())
            except ValueError:
                continue
            rows.append((raw_name, start_sec, end_sec))
    return rows


class ChunkFinalizer:
    """Watches one FFmpeg run's segment CSV and safely finalizes closed chunks.

    Guarantees each chunk is validated once, never exposed while unfinished,
    and persisted consistently with its actual location on disk.
    """

    def __init__(
        self,
        *,
        stream_id: str,
        camera_id: str,
        segment_list_path: str | Path,
        run_anchor_utc: datetime,
        target_segment_sec: float,
        storage: ChunkStorage,
        metadata_store: MetadataStore,
        settings: Settings,
    ) -> None:
        """
        Initialize a finalizer bound to one FFmpeg run.

        Args:
            stream_id: Active stream session ID.
            camera_id: Camera identifier.
            segment_list_path: Fresh CSV file written by this FFmpeg run.
            run_anchor_utc: UTC timestamp when this FFmpeg run started.
            target_segment_sec: Desired chunk duration in seconds.
            storage: Shared `ChunkStorage` instance.
            metadata_store: Shared `MetadataStore` instance.
            settings: Application settings.
        """
        self.stream_id = stream_id
        self.camera_id = camera_id
        self.segment_list_path = Path(segment_list_path)
        self.run_anchor_utc = run_anchor_utc
        self.target_segment_sec = float(target_segment_sec)
        self.storage = storage
        self.metadata_store = metadata_store
        self.settings = settings

        self._dirs = self.storage.get_camera_dirs(camera_id)
        self._processed_names: set[str] = set()
        self._highest_sequence: int = 0
        self._last_finalized_at: datetime | None = None
        self._completed_count: int = 0
        self._quarantined_count: int = 0

    @property
    def highest_sequence(self) -> int:
        """Highest chunk sequence number seen during this run."""
        return self._highest_sequence

    @property
    def last_finalized_at(self) -> datetime | None:
        """UTC timestamp of the most recently promoted chunk."""
        return self._last_finalized_at

    @property
    def completed_count(self) -> int:
        """Number of valid chunks promoted during this run."""
        return self._completed_count

    @property
    def quarantined_count(self) -> int:
        """Number of invalid chunks quarantined during this run."""
        return self._quarantined_count

    def _resolve_staging_entry(self, raw_name: str) -> Path:
        """
        Resolve a filename from `segments.csv` to its full path inside `.staging/`.

        Args:
            raw_name: Filename or path written by FFmpeg into the CSV.

        Returns:
            Resolved absolute path verified to sit inside `recording_root`.
        """
        candidate = Path(raw_name)
        if candidate.is_absolute():
            return self.storage.resolve_recording_path(candidate)
        return self.storage.resolve_recording_path(self._dirs.staging / candidate.name)

    async def run_loop(self, stop_event: asyncio.Event) -> None:
        """
        Poll the segment CSV periodically until `stop_event` is set.

        Args:
            stop_event: Event signaled when FFmpeg has exited and draining should stop.
        """
        interval = self.settings.segment_poll_interval_sec
        logger.debug(
            "ChunkFinalizer loop started. camera_id=%s stream_id=%s poll_interval_sec=%.2f",
            self.camera_id,
            self.stream_id,
            interval,
        )
        try:
            while not stop_event.is_set():
                await self.drain_once()
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "ChunkFinalizer loop failed unexpectedly. camera_id=%s stream_id=%s",
                self.camera_id,
                self.stream_id,
            )
            raise

    async def drain_once(self) -> int:
        """
        Process any newly closed segments currently listed in `segments.csv`.

        Returns:
            Number of new CSV entries handled in this pass.
        """
        entries = await asyncio.to_thread(_read_csv_entries, self.segment_list_path)
        handled = 0

        for raw_name, start_sec, end_sec in entries:
            part_path = self._resolve_staging_entry(raw_name)
            filename = part_path.name

            # Avoid processing the same chunk more than once.
            if filename in self._processed_names:
                continue

            if not await asyncio.to_thread(part_path.exists):
                logger.debug(
                    "CSV entry file already moved or missing. camera_id=%s file_path=%s",
                    self.camera_id,
                    part_path,
                )
                self._processed_names.add(filename)
                continue

            sequence_number = parse_sequence_number(filename)
            if sequence_number is None:
                logger.warning(
                    "Ignoring unexpected segment filename. camera_id=%s file_path=%s",
                    self.camera_id,
                    part_path,
                )
                self._processed_names.add(filename)
                continue

            logger.debug(
                "Detected newly closed chunk in CSV. camera_id=%s chunk_sequence=%d file_path=%s",
                self.camera_id,
                sequence_number,
                part_path,
            )
            await self.finalize_file(
                part_path=part_path,
                sequence_number=sequence_number,
                start_offset_sec=start_sec,
                end_offset_sec=end_sec,
                is_partial=False,
            )
            self._processed_names.add(filename)
            handled += 1

        return handled

    async def handle_remaining_staging_files(self, *, is_final_stop: bool) -> int:
        """
        Inspect leftover `.part` files in `.staging/` after FFmpeg exits.

        On a graceful user stop with `keep_partial_last_chunk=True`, a playable
        short final chunk is kept as `READY` with `is_partial=True`. Otherwise,
        incomplete leftovers are moved to `quarantined/`.

        Args:
            is_final_stop: True if the user/app requested shutdown; False on crash/disconnect.

        Returns:
            Number of leftover staging files processed.
        """
        leftovers = await asyncio.to_thread(self.storage.list_staging_files, self.camera_id)
        handled = 0

        for part_path in leftovers:
            if part_path.name in self._processed_names:
                continue
            if part_path.suffix.lower() != ".part":
                continue

            sequence_number = parse_sequence_number(part_path.name)
            if sequence_number is None:
                continue

            if is_final_stop and self.settings.keep_partial_last_chunk:
                logger.info(
                    "Checking final partial chunk after graceful stop. "
                    "camera_id=%s chunk_sequence=%d",
                    self.camera_id,
                    sequence_number,
                )
                await self.finalize_file(
                    part_path=part_path,
                    sequence_number=sequence_number,
                    start_offset_sec=None,
                    end_offset_sec=None,
                    is_partial=True,
                )
            else:
                await self._quarantine_and_record(
                    part_path=part_path,
                    sequence_number=sequence_number,
                    start_offset_sec=None,
                    error="Incomplete staging file left after disconnect or stop",
                    is_partial=True,
                )

            self._processed_names.add(part_path.name)
            handled += 1

        return handled

    async def finalize_file(
        self,
        *,
        part_path: Path,
        sequence_number: int,
        start_offset_sec: float | None,
        end_offset_sec: float | None,
        is_partial: bool = False,
    ) -> ChunkRecord | None:
        """
        Validate one staging file, then atomically promote it or quarantine it.

        Args:
            part_path: Path to the closed `.part` file inside `.staging/`.
            sequence_number: Chunk sequence number parsed from filename.
            start_offset_sec: Optional FFmpeg CSV start offset in seconds.
            end_offset_sec: Optional FFmpeg CSV end offset in seconds.
            is_partial: True when handling a closing or recovered partial chunk.

        Returns:
            Saved `ChunkRecord`, existing record if duplicate, or `None` if file vanished.
        """
        self._highest_sequence = max(self._highest_sequence, sequence_number)
        chunk_id = make_chunk_id(self.camera_id, sequence_number)

        # Idempotency guard: skip if this chunk is already saved in SQLite.
        existing = await self.metadata_store.get_chunk(chunk_id)
        if existing is not None:
            logger.info(
                "Chunk already processed; skipping duplicate. camera_id=%s chunk_id=%s",
                self.camera_id,
                chunk_id,
            )
            return existing

        logger.debug(
            "Validating chunk with FFprobe. camera_id=%s chunk_id=%s file_path=%s",
            self.camera_id,
            chunk_id,
            part_path,
        )
        probe = await probe_media(
            part_path,
            ffprobe_path=self.settings.ffprobe_path,
            timeout_sec=self.settings.ffprobe_timeout_sec,
            expected_codec="h264",
            expected_pix_fmt=self.settings.x264_pix_fmt,
        )

        if not probe.valid:
            return await self._quarantine_and_record(
                part_path=part_path,
                sequence_number=sequence_number,
                start_offset_sec=start_offset_sec,
                error=probe.error or "ffprobe validation failed",
                is_partial=is_partial,
            )

        actual_duration = probe.duration_sec
        mark_partial = is_partial or (actual_duration < self.settings.min_chunk_duration_sec)
        drift = abs(actual_duration - self.target_segment_sec)
        if not mark_partial and drift > _DURATION_DRIFT_WARN_SEC:
            logger.warning(
                "Chunk duration drifted from target. camera_id=%s chunk_id=%s "
                "actual_sec=%.3f target_sec=%.3f",
                self.camera_id,
                chunk_id,
                actual_duration,
                self.target_segment_sec,
            )

        # Move atomically from .staging/*.part into completed/chunk_XXXXXX.mp4.
        try:
            promoted_path = await self.storage.atomic_promote_async(
                part_path,
                self.camera_id,
                sequence_number,
            )
        except FileNotFoundError:
            logger.warning(
                "Staging chunk vanished before promotion. camera_id=%s chunk_id=%s file_path=%s",
                self.camera_id,
                chunk_id,
                part_path,
            )
            return None

        file_size = await asyncio.to_thread(lambda: promoted_path.stat().st_size)
        now = utc_now()
        if start_offset_sec is not None:
            start_ts = self.run_anchor_utc + timedelta(seconds=start_offset_sec)
        else:
            # For closing partials without a CSV offset, estimate start from end - duration.
            start_ts = now - timedelta(seconds=actual_duration)

        end_ts = (
            self.run_anchor_utc + timedelta(seconds=end_offset_sec)
            if end_offset_sec is not None and end_offset_sec > (start_offset_sec or 0.0)
            else start_ts + timedelta(seconds=actual_duration)
        )

        record = ChunkRecord(
            chunk_id=chunk_id,
            stream_id=self.stream_id,
            camera_id=self.camera_id,
            sequence_number=sequence_number,
            file_path=self.storage.relative_recording_path(promoted_path),
            start_timestamp=start_ts,
            end_timestamp=end_ts,
            actual_duration_sec=actual_duration,
            duration_delta_sec=round(actual_duration - self.target_segment_sec, 3),
            file_size_bytes=file_size,
            width=probe.width,
            height=probe.height,
            fps=probe.fps,
            output_codec=probe.codec,
            pix_fmt=probe.pix_fmt,
            is_partial=mark_partial,
            status=ChunkStatus.READY,  # Keep playable partials visible to normal readers
            processing_status=ProcessingStatus.UNPROCESSED,
            created_at=now,
        )

        try:
            await self.metadata_store.create_chunk(record)
        except DuplicateChunkError:
            logger.info(
                "Duplicate chunk database insert skipped. camera_id=%s chunk_id=%s",
                self.camera_id,
                chunk_id,
            )
            return await self.metadata_store.get_chunk(chunk_id)

        await self.metadata_store.set_next_sequence_number(
            self.stream_id,
            sequence_number + 1,
        )
        self._completed_count += 1
        self._last_finalized_at = now
        logger.info(
            "Chunk finalized successfully. camera_id=%s stream_id=%s chunk_id=%s "
            "chunk_sequence=%d duration_sec=%.3f partial=%s size_bytes=%d",
            self.camera_id,
            self.stream_id,
            chunk_id,
            sequence_number,
            actual_duration,
            mark_partial,
            file_size,
        )
        return record

    async def _quarantine_and_record(
        self,
        *,
        part_path: Path,
        sequence_number: int,
        start_offset_sec: float | None,
        error: str,
        is_partial: bool,
    ) -> ChunkRecord | None:
        """Move an invalid file into `quarantined/` and save a `CORRUPTED` audit row."""
        chunk_id = make_chunk_id(self.camera_id, sequence_number)
        logger.warning(
            "Quarantining invalid chunk. camera_id=%s chunk_id=%s chunk_sequence=%d reason=%s",
            self.camera_id,
            chunk_id,
            sequence_number,
            error,
        )

        try:
            quarantined_path = await self.storage.quarantine_file_async(
                part_path,
                self.camera_id,
                suffix="_corrupt",
            )
            file_size = await asyncio.to_thread(lambda: quarantined_path.stat().st_size)
            relative_path = self.storage.relative_recording_path(quarantined_path)
        except FileNotFoundError:
            return None

        now = utc_now()
        start_ts = (
            self.run_anchor_utc + timedelta(seconds=start_offset_sec)
            if start_offset_sec is not None
            else now
        )

        record = ChunkRecord(
            chunk_id=chunk_id,
            stream_id=self.stream_id,
            camera_id=self.camera_id,
            sequence_number=sequence_number,
            file_path=relative_path,
            start_timestamp=start_ts,
            end_timestamp=start_ts,
            actual_duration_sec=0.0,
            duration_delta_sec=round(-self.target_segment_sec, 3),
            file_size_bytes=file_size,
            width=None,
            height=None,
            fps=None,
            output_codec=None,
            pix_fmt=None,
            is_partial=is_partial,
            status=ChunkStatus.CORRUPTED,
            processing_status=ProcessingStatus.FAILED,
            created_at=now,
        )

        try:
            await self.metadata_store.create_chunk(record)
        except DuplicateChunkError:
            return await self.metadata_store.get_chunk(chunk_id)

        await self.metadata_store.set_next_sequence_number(
            self.stream_id,
            sequence_number + 1,
        )
        self._quarantined_count += 1
        return record
