"""Application logging configuration with automatic RTSP credential redaction.

Why this file exists:
    Provides one central logging setup for the entire project so every module
    uses consistent log formatting and never prints RTSP passwords to stdout.
"""

from __future__ import annotations

import logging
import sys

from app.utils.redaction import redact_text

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


class RedactingFilter(logging.Filter):
    """Logging filter that scrubs RTSP credentials from messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        """
        Redact sensitive RTSP URLs inside a log record before emission.

        Args:
            record: Standard Python log record.

        Returns:
            Always True (we sanitize the record instead of dropping it).
        """
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)

        # Clean values passed using %-formatting, e.g. logger.info("url=%s", url).
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    key: redact_text(value) if isinstance(value, str) else value
                    for key, value in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_text(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )

        if record.exc_info and record.exc_info[1] is not None:
            # Clear cached traceback text so the formatter rebuilds and redacts it.
            record.exc_text = None

        return True


class RedactingFormatter(logging.Formatter):
    """Log formatter that also redacts final formatted exception tracebacks."""

    def format(self, record: logging.LogRecord) -> str:
        """
        Format a log record and mask any RTSP credentials in the output.

        Args:
            record: Standard Python log record.

        Returns:
            Formatted, credential-safe log string.
        """
        return redact_text(super().format(record))


def configure_logging(level: str = "INFO") -> None:
    """
    Configure root console logging with credential redaction (idempotent).

    Safe to call more than once: if the POC handler is already attached,
    only its log level is updated.

    Args:
        level: Log level name such as 'DEBUG', 'INFO', 'WARNING', or 'ERROR'.
    """
    numeric_level = getattr(logging, level.strip().upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    for handler in root_logger.handlers:
        if getattr(handler, "_poc_configured", False):
            handler.setLevel(numeric_level)
            return

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(numeric_level)
    handler.setFormatter(RedactingFormatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
    handler.addFilter(RedactingFilter())
    handler._poc_configured = True  # type: ignore[attr-defined]
    root_logger.addHandler(handler)
