"""Helpers to hide RTSP usernames, passwords, and secret query tokens.

Why this file exists:
    Camera URLs often contain private passwords. Always run URLs and error
    messages through these helpers before logging, saving to SQLite, or
    returning error responses.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode

# Matches any rtsp:// or rtsps:// URL inside a piece of text.
_RTSP_URL_RE = re.compile(r"(?i)(rtsps?://)([^\s'\"<>]+)")

# Query parameter names that commonly contain secret tokens or passwords.
_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "auth",
        "token",
        "access_token",
        "password",
        "passwd",
        "pass",
        "pwd",
        "secret",
        "key",
        "api_key",
        "apikey",
        "sig",
        "signature",
    }
)


def _redact_authority_and_query(scheme: str, remainder: str) -> str:
    """
    Mask login credentials and secret query parameters in one RTSP URL body.

    Args:
        scheme: URL scheme prefix such as 'rtsp://' or 'rtsps://'.
        remainder: Everything after the scheme.

    Returns:
        Redacted RTSP URL string.
    """
    # Separate '#fragment' first if present.
    fragment = ""
    if "#" in remainder:
        remainder, fragment_part = remainder.split("#", 1)
        fragment = f"#{fragment_part}"

    # Separate '?query' and mask sensitive query values.
    query = ""
    if "?" in remainder:
        remainder, query_part = remainder.split("?", 1)
        pairs = parse_qsl(query_part, keep_blank_values=True)
        masked_pairs = [
            (key, "***" if key.lower() in _SENSITIVE_QUERY_KEYS else value)
            for key, value in pairs
        ]
        query = f"?{urlencode(masked_pairs)}"

    # Split host/login section from the stream path (e.g. /stream1).
    path = ""
    slash_index = remainder.find("/")
    if slash_index != -1:
        authority = remainder[:slash_index]
        path = remainder[slash_index:]
    else:
        authority = remainder

    # Split on the LAST '@' so passwords containing a literal '@' are masked fully.
    # Example: "user:p@ss@192.168.1.10:554" -> "***:***@192.168.1.10:554".
    if "@" in authority:
        _, host_part = authority.rsplit("@", 1)
        authority = f"***:***@{host_part}"

    return f"{scheme}{authority}{path}{query}{fragment}"


def redact_rtsp_url(url: str) -> str:
    """
    Mask username, password, and secret query tokens inside an RTSP URL.

    Args:
        url: Raw camera RTSP URL (or text containing one).

    Returns:
        Sanitized URL safe for logging and database storage.
    """
    if not url:
        return url

    match = _RTSP_URL_RE.fullmatch(url.strip())
    if match is None:
        # Not a standalone RTSP URL — still scan in case one is embedded inside.
        return redact_text(url)

    return _redact_authority_and_query(match.group(1), match.group(2))


def redact_text(text: str) -> str:
    """
    Find and mask any RTSP/RTSPS credentials inside arbitrary text.

    Args:
        text: Log message, FFmpeg stderr line, or error message.

    Returns:
        Text with all detected RTSP credentials replaced by '***:***'.
    """
    if not text or "rtsp" not in text.lower():
        return text

    return _RTSP_URL_RE.sub(
        lambda match: _redact_authority_and_query(match.group(1), match.group(2)),
        text,
    )
