"""Cross-process advisory file locking utility (`fcntl.flock`).

Why this file exists:
    Prevents two separate application processes from opening duplicate RTSP
    connections to the same camera (and prevents overlapping cleanup runs).
"""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path
from types import TracebackType

logger = logging.getLogger(__name__)


class FileLockError(RuntimeError):
    """Raised when a non-blocking file lock is already held by another owner."""


class CameraFileLock:
    """Non-blocking exclusive advisory lock backed by a lock file on disk.

    Used by StreamManager to enforce one FFmpeg process per camera across
    separate OS processes.
    """

    def __init__(self, lock_path: str | Path) -> None:
        """
        Initialize a lock pointing to the given file path.

        Args:
            lock_path: Path of the `.lock` file to acquire.
        """
        self.lock_path = Path(lock_path)
        self._file_descriptor: int | None = None

    @property
    def is_locked(self) -> bool:
        """Return True while this instance holds the exclusive lock."""
        return self._file_descriptor is not None

    def acquire(self) -> None:
        """
        Acquire the exclusive lock without blocking.

        Raises:
            FileLockError: If another process or handle already owns the lock.
            OSError: If the lock file cannot be created or opened.
        """
        if self._file_descriptor is not None:
            return

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)

        try:
            # LOCK_EX = exclusive lock, LOCK_NB = fail right away instead of waiting.
            fcntl.flock(file_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(file_descriptor)
            logger.warning("File lock already held. file_path=%s", self.lock_path)
            raise FileLockError(f"Lock already held: {self.lock_path}") from exc
        except OSError:
            os.close(file_descriptor)
            raise

        self._file_descriptor = file_descriptor
        logger.debug("Acquired file lock. file_path=%s", self.lock_path)

    def release(self) -> None:
        """
        Release the lock and close its file descriptor if held.

        The lock file is intentionally left on disk so future processes always
        lock the same inode.
        """
        if self._file_descriptor is None:
            return

        file_descriptor = self._file_descriptor
        self._file_descriptor = None
        try:
            fcntl.flock(file_descriptor, fcntl.LOCK_UN)
        finally:
            os.close(file_descriptor)
        logger.debug("Released file lock. file_path=%s", self.lock_path)

    def __enter__(self) -> CameraFileLock:
        """Acquire the lock when entering a `with` block."""
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Always release the lock when leaving a `with` block."""
        self.release()
