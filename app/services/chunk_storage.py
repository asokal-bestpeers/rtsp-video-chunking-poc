"""Isolated filesystem storage manager for MP4 chunks and temporary frames.

Why this file exists:
    Centralizes all directory creation, safe ID validation, atomic file moves,
    quarantine operations, disk-space checks, and safe temporary-frame deletion.

Key safety rule:
    - Permanent MP4 chunks live under `recordings/`.
    - Temporary extracted JPEG frames live under `temp_frames/`.
    These two roots must never overlap, and `safe_delete_temp_file()` refuses
    to delete any file outside `temp_frames/` so MP4 chunks stay safe.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Only allow simple letters, numbers, dashes, and underscores in folder names.
# This prevents path-traversal attacks like "../secret".
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_BYTES_PER_MB = 1024 * 1024


# ---------------------------------------------------------------------------
# Custom storage errors
# ---------------------------------------------------------------------------

class StorageError(RuntimeError):
    """Base error raised for filesystem or disk-capacity failures."""


class InvalidIdentifierError(StorageError, ValueError):
    """Raised when a camera, chunk, or extraction ID contains unsafe characters."""


class UnsafePathError(StorageError, ValueError):
    """Raised when a resolved path escapes its allowed storage root folder."""


class InsufficientStorageError(StorageError):
    """Raised when free disk space drops below the configured safety limit."""


# ---------------------------------------------------------------------------
# Validation helpers & result dataclasses
# ---------------------------------------------------------------------------

def validate_safe_id(value: str, label: str = "identifier") -> str:
    """
    Validate that an identifier is safe to use as a folder name on disk.

    Args:
        value: Identifier string to check.
        label: Friendly field name used in error messages.

    Returns:
        The validated identifier string.

    Raises:
        InvalidIdentifierError: If the identifier contains unsafe characters
            or exceeds 64 characters.
    """
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value):
        raise InvalidIdentifierError(
            f"Invalid {label}: must match ^[a-zA-Z0-9_-]{{1,64}}$"
        )
    return value


def validate_camera_id(camera_id: str) -> str:
    """
    Validate a camera ID for safe directory naming.

    Args:
        camera_id: Camera identifier supplied by the caller.

    Returns:
        The validated camera ID.

    Raises:
        InvalidIdentifierError: If the camera ID is unsafe.
    """
    return validate_safe_id(camera_id, label="camera_id")


@dataclass(frozen=True)
class CameraDirs:
    """Directory paths belonging to one camera inside `recordings/`."""

    root: Path
    staging: Path       # FFmpeg writes unfinished .part files here
    completed: Path     # Only verified .mp4 chunks live here
    quarantined: Path   # Broken or incomplete chunks moved here for review
    state: Path         # Holds per-run segments CSV files and camera.lock
    segments_csv: Path
    lock_file: Path


@dataclass(frozen=True)
class DiskSpaceInfo:
    """Total, used, and free disk space measured in megabytes."""

    path: Path
    total_mb: float
    used_mb: float
    free_mb: float


# ---------------------------------------------------------------------------
# Main storage service
# ---------------------------------------------------------------------------

class ChunkStorage:
    """Manages isolated storage folders, file moves, disk checks, and cleanup.

    Used by StreamManager, ChunkFinalizer, and (in future steps) ChunkReader
    and FrameCleanupWorker.
    """

    def __init__(
        self,
        recording_root: str | Path,
        temp_frames_root: str | Path,
        min_free_disk_mb: int = 1024,
    ) -> None:
        """
        Initialize storage roots and verify they do not overlap.

        Args:
            recording_root: Root directory for permanent MP4 video chunks.
            temp_frames_root: Separate root directory for expiring JPEG frames.
            min_free_disk_mb: Minimum required free disk space in megabytes.

        Raises:
            UnsafePathError: If the two root directories overlap or nest.
        """
        self.recording_root = Path(recording_root).resolve()
        self.temp_frames_root = Path(temp_frames_root).resolve()
        self.min_free_disk_mb = min_free_disk_mb

        # Keep permanent recordings and expiring frames strictly separated.
        if (
            self.recording_root == self.temp_frames_root
            or self.temp_frames_root.is_relative_to(self.recording_root)
            or self.recording_root.is_relative_to(self.temp_frames_root)
        ):
            raise UnsafePathError(
                "recording_root and temp_frames_root must be separate, non-overlapping directories"
            )

    def ensure_roots(self) -> None:
        """Create the top-level `recordings/` and `temp_frames/` folders if missing."""
        self.recording_root.mkdir(parents=True, exist_ok=True)
        self.temp_frames_root.mkdir(parents=True, exist_ok=True)
        logger.debug(
            "Ensured storage roots exist. recording_root=%s temp_frames_root=%s",
            self.recording_root,
            self.temp_frames_root,
        )

    def _ensure_within(self, target: Path, root: Path) -> Path:
        """
        Verify a resolved path stays inside the expected root directory.

        Args:
            target: Path to check.
            root: Allowed parent root directory.

        Returns:
            Resolved absolute path.

        Raises:
            UnsafePathError: If the resolved path escapes `root`.
        """
        resolved = target.resolve()
        if not resolved.is_relative_to(root):
            raise UnsafePathError(f"Path escapes allowed root {root}: {resolved}")
        return resolved

    # --- Camera recording folders (permanent MP4 chunks) ---

    def get_camera_dirs(self, camera_id: str) -> CameraDirs:
        """
        Build the directory paths for one camera without creating them.

        Args:
            camera_id: Valid camera identifier.

        Returns:
            `CameraDirs` containing paths for staging, completed, quarantine, and state.
        """
        safe_camera = validate_camera_id(camera_id)
        camera_root = self._ensure_within(
            self.recording_root / safe_camera,
            self.recording_root,
        )
        state_dir = camera_root / "state"
        return CameraDirs(
            root=camera_root,
            staging=camera_root / ".staging",
            completed=camera_root / "completed",
            quarantined=camera_root / "quarantined",
            state=state_dir,
            segments_csv=state_dir / "segments.csv",
            lock_file=state_dir / "camera.lock",
        )

    def ensure_camera_dirs(self, camera_id: str) -> CameraDirs:
        """
        Create all subfolders required for a camera and return their paths.

        Args:
            camera_id: Valid camera identifier.

        Returns:
            `CameraDirs` pointing to the created folders.
        """
        dirs = self.get_camera_dirs(camera_id)
        for directory in (dirs.staging, dirs.completed, dirs.quarantined, dirs.state):
            directory.mkdir(parents=True, exist_ok=True)
        logger.debug("Ensured camera directories exist. camera_id=%s root=%s", camera_id, dirs.root)
        return dirs

    async def ensure_camera_dirs_async(self, camera_id: str) -> CameraDirs:
        """
        Async wrapper that creates camera directories in a worker thread.

        Args:
            camera_id: Valid camera identifier.

        Returns:
            `CameraDirs` pointing to the created folders.
        """
        return await asyncio.to_thread(self.ensure_camera_dirs, camera_id)

    def completed_chunk_path(self, camera_id: str, sequence_number: int) -> Path:
        """
        Build the canonical path for a finalized MP4 chunk.

        Args:
            camera_id: Valid camera identifier.
            sequence_number: Non-negative chunk sequence number.

        Returns:
            Path such as `recordings/camera_001/completed/chunk_000001.mp4`.

        Raises:
            ValueError: If `sequence_number` is negative.
        """
        if sequence_number < 0:
            raise ValueError("sequence_number must be >= 0")
        dirs = self.get_camera_dirs(camera_id)
        return self._ensure_within(
            dirs.completed / f"chunk_{sequence_number:06d}.mp4",
            self.recording_root,
        )

    def relative_recording_path(self, path: Path) -> str:
        """
        Convert an absolute recording path into a POSIX path relative to `recordings/`.

        Args:
            path: Path inside `recording_root`.

        Returns:
            Relative POSIX path string suitable for SQLite storage.
        """
        resolved = self._ensure_within(path, self.recording_root)
        return resolved.relative_to(self.recording_root).as_posix()

    def resolve_recording_path(self, relative_or_abs_path: str | Path) -> Path:
        """
        Resolve a stored recording path safely within `recording_root`.

        Args:
            relative_or_abs_path: Relative or absolute path inside `recordings/`.

        Returns:
            Resolved absolute path verified to be inside `recording_root`.
        """
        candidate = Path(relative_or_abs_path)
        if not candidate.is_absolute():
            candidate = self.recording_root / candidate
        return self._ensure_within(candidate, self.recording_root)

    def atomic_promote(
        self,
        part_path: str | Path,
        camera_id: str,
        sequence_number: int,
    ) -> Path:
        """
        Move a validated `.part` file from `.staging/` to `completed/` atomically.

        Because both folders sit on the same filesystem, `os.replace()` swaps
        the path in a single atomic operation so readers never see a half-written file.

        Args:
            part_path: Staging `.part` file path.
            camera_id: Camera identifier owning this chunk.
            sequence_number: Monotonic chunk sequence number.

        Returns:
            Final path inside `completed/`.

        Raises:
            FileNotFoundError: If the staging file does not exist.
            UnsafePathError: If the source file is not inside the camera's `.staging/` folder.
        """
        source = self.resolve_recording_path(part_path)
        dirs = self.ensure_camera_dirs(camera_id)
        destination = self.completed_chunk_path(camera_id, sequence_number)

        if not source.exists():
            raise FileNotFoundError(f"Staging chunk not found: {source}")
        if source.parent != dirs.staging.resolve():
            raise UnsafePathError(f"Source chunk is not in camera staging dir: {source}")

        os.replace(source, destination)
        logger.debug(
            "Promoted chunk atomically. camera_id=%s chunk_sequence=%d file_path=%s",
            camera_id,
            sequence_number,
            destination,
        )
        return destination

    async def atomic_promote_async(
        self,
        part_path: str | Path,
        camera_id: str,
        sequence_number: int,
    ) -> Path:
        """
        Async wrapper around `atomic_promote()`.

        Args:
            part_path: Staging `.part` file path.
            camera_id: Camera identifier owning this chunk.
            sequence_number: Monotonic chunk sequence number.

        Returns:
            Final path inside `completed/`.
        """
        return await asyncio.to_thread(
            self.atomic_promote, part_path, camera_id, sequence_number
        )

    def quarantine_file(
        self,
        file_path: str | Path,
        camera_id: str,
        suffix: str = "",
    ) -> Path:
        """
        Move an invalid or incomplete chunk into the camera's `quarantined/` folder.

        Args:
            file_path: File inside `recording_root` to move out of active folders.
            camera_id: Camera identifier owning this file.
            suffix: Optional suffix appended before the extension (e.g. '_corrupt').

        Returns:
            New file path inside `quarantined/`.

        Raises:
            FileNotFoundError: If the source file does not exist.
        """
        source = self.resolve_recording_path(file_path)
        dirs = self.ensure_camera_dirs(camera_id)

        if not source.exists():
            raise FileNotFoundError(f"File to quarantine not found: {source}")

        target_name = f"{source.stem}{suffix}{source.suffix}" if suffix else source.name
        destination = self._ensure_within(dirs.quarantined / target_name, self.recording_root)

        os.replace(source, destination)
        logger.warning(
            "Moved invalid chunk to quarantine. camera_id=%s source=%s destination=%s",
            camera_id,
            source.name,
            destination,
        )
        return destination

    async def quarantine_file_async(
        self,
        file_path: str | Path,
        camera_id: str,
        suffix: str = "",
    ) -> Path:
        """
        Async wrapper around `quarantine_file()`.

        Args:
            file_path: File inside `recording_root` to quarantine.
            camera_id: Camera identifier owning this file.
            suffix: Optional suffix appended before the extension.

        Returns:
            New file path inside `quarantined/`.
        """
        return await asyncio.to_thread(self.quarantine_file, file_path, camera_id, suffix)

    def list_completed_chunk_files(self, camera_id: str) -> list[Path]:
        """
        List all `.mp4` files in a camera's `completed/` folder, sorted by name.

        Args:
            camera_id: Camera identifier.

        Returns:
            Sorted list of completed MP4 file paths.
        """
        dirs = self.get_camera_dirs(camera_id)
        if not dirs.completed.is_dir():
            return []
        return sorted(
            entry for entry in dirs.completed.iterdir()
            if entry.is_file() and entry.suffix.lower() == ".mp4"
        )

    def list_staging_files(self, camera_id: str) -> list[Path]:
        """
        List all files currently inside a camera's `.staging/` folder.

        Args:
            camera_id: Camera identifier.

        Returns:
            Sorted list of staging file paths.
        """
        dirs = self.get_camera_dirs(camera_id)
        if not dirs.staging.is_dir():
            return []
        return sorted(entry for entry in dirs.staging.iterdir() if entry.is_file())

    # --- Temporary extracted frame folders (3-minute retention only) ---

    @property
    def cleanup_lock_path(self) -> Path:
        """Return the advisory lock path used to serialize temp-frame cleanup."""
        return self.temp_frames_root / ".cleanup.lock"

    def get_extraction_dir(
        self,
        camera_id: str,
        chunk_id: str,
        extraction_id: str,
    ) -> Path:
        """
        Build the temp directory path for one frame extraction batch.

        Args:
            camera_id: Valid camera identifier.
            chunk_id: Valid chunk identifier.
            extraction_id: Valid extraction batch identifier.

        Returns:
            Path `temp_frames/<camera_id>/<chunk_id>/<extraction_id>/`.
        """
        safe_camera = validate_safe_id(camera_id, "camera_id")
        safe_chunk = validate_safe_id(chunk_id, "chunk_id")
        safe_extraction = validate_safe_id(extraction_id, "extraction_id")
        return self._ensure_within(
            self.temp_frames_root / safe_camera / safe_chunk / safe_extraction,
            self.temp_frames_root,
        )

    def ensure_extraction_dir(
        self,
        camera_id: str,
        chunk_id: str,
        extraction_id: str,
    ) -> Path:
        """
        Create the temporary folder for one frame extraction batch.

        Args:
            camera_id: Valid camera identifier.
            chunk_id: Valid chunk identifier.
            extraction_id: Valid extraction batch identifier.

        Returns:
            Created extraction directory path.
        """
        target = self.get_extraction_dir(camera_id, chunk_id, extraction_id)
        target.mkdir(parents=True, exist_ok=True)
        return target

    async def ensure_extraction_dir_async(
        self,
        camera_id: str,
        chunk_id: str,
        extraction_id: str,
    ) -> Path:
        """
        Async wrapper around `ensure_extraction_dir()`.

        Args:
            camera_id: Valid camera identifier.
            chunk_id: Valid chunk identifier.
            extraction_id: Valid extraction batch identifier.

        Returns:
            Created extraction directory path.
        """
        return await asyncio.to_thread(
            self.ensure_extraction_dir, camera_id, chunk_id, extraction_id
        )

    def relative_temp_path(self, path: Path) -> str:
        """
        Convert a temp-frame path into a POSIX path relative to `temp_frames/`.

        Args:
            path: Path inside `temp_frames_root`.

        Returns:
            Relative POSIX path string suitable for SQLite storage.
        """
        resolved = self._ensure_within(path, self.temp_frames_root)
        return resolved.relative_to(self.temp_frames_root).as_posix()

    def resolve_temp_path(self, relative_or_abs_path: str | Path) -> Path:
        """
        Resolve a temp-frame path and block anything outside `temp_frames/`.

        Args:
            relative_or_abs_path: Relative or absolute path inside `temp_frames/`.

        Returns:
            Resolved absolute path strictly below `temp_frames_root`.

        Raises:
            UnsafePathError: If the path escapes `temp_frames_root` or equals it.
        """
        candidate = Path(relative_or_abs_path)
        if not candidate.is_absolute():
            candidate = self.temp_frames_root / candidate
        resolved = self._ensure_within(candidate, self.temp_frames_root)
        if resolved == self.temp_frames_root:
            raise UnsafePathError("Refusing to operate directly on temp_frames_root")
        return resolved

    def safe_delete_temp_file(self, relative_or_abs_path: str | Path) -> bool:
        """
        Delete one temporary extracted frame image safely.

        Refuses any path outside `temp_frames/` (so completed MP4 chunks are
        never touched), treats already-missing files as success, and removes
        parent folders that become empty afterward.

        Args:
            relative_or_abs_path: File path inside `temp_frames/`.

        Returns:
            True once the file is gone (or was already absent).

        Raises:
            UnsafePathError: If the path is outside `temp_frames/` or is a directory.
        """
        target = self.resolve_temp_path(relative_or_abs_path)
        if target.is_dir():
            raise UnsafePathError(f"Expected file path, got directory: {target}")

        try:
            target.unlink()
            logger.debug("Deleted temporary frame file. file_path=%s", target)
        except FileNotFoundError:
            # Already deleted by an earlier run — treat as harmless success.
            logger.debug("Temporary frame file already absent. file_path=%s", target)

        self.cleanup_empty_temp_dirs(target)
        return True

    async def safe_delete_temp_file_async(self, relative_or_abs_path: str | Path) -> bool:
        """
        Async wrapper around `safe_delete_temp_file()`.

        Args:
            relative_or_abs_path: File path inside `temp_frames/`.

        Returns:
            True once the file is gone.
        """
        return await asyncio.to_thread(self.safe_delete_temp_file, relative_or_abs_path)

    def cleanup_empty_temp_dirs(self, file_path: str | Path) -> None:
        """
        Walk upward and remove empty subfolders inside `temp_frames/`.

        Stops before removing `temp_frames_root` itself.

        Args:
            file_path: Deleted file path whose parent folders should be checked.
        """
        current = self.resolve_temp_path(file_path).parent
        while current != self.temp_frames_root and current.is_relative_to(self.temp_frames_root):
            try:
                current.rmdir()  # Only removes a folder when it is completely empty.
            except OSError:
                break
            current = current.parent

    # --- Disk space checks ---

    def check_disk_space(self, path: str | Path | None = None) -> DiskSpaceInfo:
        """
        Inspect total, used, and free disk space for a directory.

        Args:
            path: Directory to measure (defaults to `recording_root`).

        Returns:
            `DiskSpaceInfo` with sizes in megabytes.
        """
        target = Path(path) if path is not None else self.recording_root
        target.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(target)
        info = DiskSpaceInfo(
            path=target.resolve(),
            total_mb=round(usage.total / _BYTES_PER_MB, 2),
            used_mb=round(usage.used / _BYTES_PER_MB, 2),
            free_mb=round(usage.free / _BYTES_PER_MB, 2),
        )
        logger.debug("Checked disk space. file_path=%s free_mb=%.1f", info.path, info.free_mb)
        return info

    def ensure_free_disk_space(
        self,
        path: str | Path | None = None,
        min_free_mb: int | None = None,
    ) -> DiskSpaceInfo:
        """
        Verify free disk space meets the minimum threshold before writing data.

        Args:
            path: Directory to check (defaults to `recording_root`).
            min_free_mb: Optional override threshold in megabytes.

        Returns:
            `DiskSpaceInfo` when space is sufficient.

        Raises:
            InsufficientStorageError: If free space is below the threshold.
        """
        threshold = self.min_free_disk_mb if min_free_mb is None else min_free_mb
        info = self.check_disk_space(path)
        if info.free_mb < threshold:
            logger.warning(
                "Disk space below minimum threshold. file_path=%s free_mb=%.1f min_required_mb=%d",
                info.path,
                info.free_mb,
                threshold,
            )
            raise InsufficientStorageError(
                f"Low disk space at {info.path}: {info.free_mb:.1f} MB free, "
                f"minimum required is {threshold} MB"
            )
        return info

    async def ensure_free_disk_space_async(
        self,
        path: str | Path | None = None,
        min_free_mb: int | None = None,
    ) -> DiskSpaceInfo:
        """
        Async wrapper around `ensure_free_disk_space()`.

        Args:
            path: Directory to check (defaults to `recording_root`).
            min_free_mb: Optional override threshold in megabytes.

        Returns:
            `DiskSpaceInfo` when space is sufficient.
        """
        return await asyncio.to_thread(self.ensure_free_disk_space, path, min_free_mb)
