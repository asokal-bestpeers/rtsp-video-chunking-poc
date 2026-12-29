"""Async FFprobe helper used to inspect and validate MP4 video chunks.

Why this file exists:
    Verifies every closed staging file before it is promoted to `completed/`.
    Runs FFprobe asynchronously and reads structured JSON output so FastAPI's
    event loop is never blocked during validation.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from app.models.domain import ProbeResult
from app.utils.redaction import redact_text

logger = logging.getLogger(__name__)

# FFprobe reports MP4 containers as strings like "mov,mp4,m4a,3gp,3g2,mj2".
# Checking container tokens works reliably even while a file ends in ".part".
_ACCEPTED_CONTAINERS = frozenset({"mp4", "mov"})


def _parse_fps(rate_text: str | None) -> float | None:
    """
    Convert an FFprobe frame-rate string into a floating-point FPS value.

    Args:
        rate_text: Fraction or decimal string such as '25/1' or '30000/1001'.

    Returns:
        Positive FPS rounded to 3 decimals, or `None` if unavailable/invalid.
    """
    if not rate_text or rate_text == "N/A":
        return None
    try:
        if "/" in rate_text:
            numerator_str, denominator_str = rate_text.split("/", 1)
            numerator = float(numerator_str)
            denominator = float(denominator_str)
            if denominator <= 0 or numerator <= 0:
                return None
            return round(numerator / denominator, 3)
        value = float(rate_text)
        return round(value, 3) if value > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def _parse_positive_float(value: object) -> float | None:
    """
    Convert a metadata value to a positive float.

    Args:
        value: Raw JSON field value.

    Returns:
        Positive float if valid, otherwise `None`.
    """
    if value is None or value == "N/A":
        return None
    try:
        parsed = float(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_positive_int(value: object) -> int | None:
    """
    Convert a metadata value to a positive integer.

    Args:
        value: Raw JSON field value.

    Returns:
        Positive integer if valid, otherwise `None`.
    """
    if value is None:
        return None
    try:
        parsed = int(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _check_file_ready(path: Path) -> tuple[bool, str | None]:
    """
    Verify that a file exists on disk and is not empty before probing.

    Args:
        path: Local path to check.

    Returns:
        Tuple `(is_ready, error_message)`.
    """
    if not path.exists():
        return False, "File does not exist"
    if not path.is_file():
        return False, "Path is not a regular file"
    try:
        if path.stat().st_size <= 0:
            return False, "File is empty (0 bytes)"
    except OSError as exc:
        return False, f"Cannot stat file: {exc}"
    return True, None


async def _run_ffprobe_json(
    args: list[str],
    timeout_sec: float,
) -> tuple[dict | None, str | None]:
    """
    Run FFprobe asynchronously and parse its JSON stdout payload.

    Args:
        args: Complete FFprobe argument list (`shell=False`).
        timeout_sec: Maximum seconds to wait before killing FFprobe.

    Returns:
        Tuple `(json_dict, error_message)`.
    """
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout_sec,
        )
    except asyncio.TimeoutError:
        logger.warning("FFprobe timed out. timeout_sec=%s file_path=%s", timeout_sec, args[-1])
        if process is not None and process.returncode is None:
            process.kill()
            await process.wait()
        return None, f"ffprobe timed out after {timeout_sec}s"
    except FileNotFoundError:
        logger.error("FFprobe executable not found. executable=%s", args[0])
        return None, f"ffprobe executable not found: {args[0]}"
    except OSError as exc:
        logger.error("Failed to launch FFprobe. error_type=%s", type(exc).__name__)
        return None, f"Failed to run ffprobe: {redact_text(str(exc))}"

    if process.returncode != 0:
        err_text = redact_text(stderr.decode("utf-8", errors="replace").strip())
        return None, err_text or f"ffprobe exited with code {process.returncode}"

    try:
        data = json.loads(stdout.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON from ffprobe: {exc}"

    if not isinstance(data, dict):
        return None, "Unexpected non-object JSON from ffprobe"
    return data, None


def parse_probe_payload(
    data: dict,
    *,
    expected_codec: str | None = "h264",
    expected_pix_fmt: str | None = "yuv420p",
) -> ProbeResult:
    """
    Validate parsed FFprobe JSON metadata and return a `ProbeResult`.

    Checks container format, video stream presence, codec, pixel format,
    resolution, FPS, and positive duration.

    Args:
        data: Decoded JSON object returned by FFprobe.
        expected_codec: Required video codec name (or `None` to skip check).
        expected_pix_fmt: Required pixel format (or `None` to skip check).

    Returns:
        `ProbeResult` describing whether the video is valid and its metadata.
    """
    format_info = data.get("format") or {}
    format_name = str(format_info.get("format_name") or "").lower()
    format_tokens = {token.strip() for token in format_name.split(",") if token.strip()}
    if not (format_tokens & _ACCEPTED_CONTAINERS):
        return ProbeResult(
            valid=False,
            error=f"Unsupported or invalid container format: '{format_name or 'unknown'}'",
        )

    streams = data.get("streams") or []
    if not streams:
        return ProbeResult(valid=False, error="No video stream found in file")

    video_stream = streams[0]
    codec = video_stream.get("codec_name")
    pix_fmt = video_stream.get("pix_fmt")
    width = _parse_positive_int(video_stream.get("width"))
    height = _parse_positive_int(video_stream.get("height"))
    duration = _parse_positive_float(format_info.get("duration")) or _parse_positive_float(
        video_stream.get("duration")
    )
    fps = _parse_fps(video_stream.get("avg_frame_rate")) or _parse_fps(
        video_stream.get("r_frame_rate")
    )

    if not codec:
        return ProbeResult(valid=False, error="Video codec missing from metadata")

    if expected_codec and str(codec).lower() != expected_codec.lower():
        return ProbeResult(
            valid=False,
            duration_sec=duration or 0.0,
            width=width,
            height=height,
            fps=fps,
            codec=str(codec),
            pix_fmt=str(pix_fmt) if pix_fmt else None,
            error=f"Unexpected video codec '{codec}' (expected '{expected_codec}')",
        )

    if expected_pix_fmt and str(pix_fmt or "").lower() != expected_pix_fmt.lower():
        return ProbeResult(
            valid=False,
            duration_sec=duration or 0.0,
            width=width,
            height=height,
            fps=fps,
            codec=str(codec),
            pix_fmt=str(pix_fmt) if pix_fmt else None,
            error=f"Unexpected pixel format '{pix_fmt}' (expected '{expected_pix_fmt}')",
        )

    if width is None or height is None:
        return ProbeResult(
            valid=False,
            duration_sec=duration or 0.0,
            codec=str(codec),
            pix_fmt=str(pix_fmt) if pix_fmt else None,
            error="Invalid or missing video dimensions",
        )

    if duration is None:
        return ProbeResult(
            valid=False,
            width=width,
            height=height,
            fps=fps,
            codec=str(codec),
            pix_fmt=str(pix_fmt) if pix_fmt else None,
            error="Invalid or missing video duration",
        )

    return ProbeResult(
        valid=True,
        duration_sec=round(duration, 3),
        width=width,
        height=height,
        fps=fps,
        codec=str(codec).lower(),
        pix_fmt=str(pix_fmt).lower() if pix_fmt else None,
    )


async def probe_media(
    file_path: str | Path,
    *,
    ffprobe_path: str = "ffprobe",
    timeout_sec: float = 10.0,
    expected_codec: str | None = "h264",
    expected_pix_fmt: str | None = "yuv420p",
) -> ProbeResult:
    """
    Validate an MP4 chunk (even with a `.part` extension) using FFprobe.

    Args:
        file_path: Local path to the video file to inspect.
        ffprobe_path: FFprobe executable name or absolute path.
        timeout_sec: Maximum seconds to wait for FFprobe to finish.
        expected_codec: Required video codec name (default 'h264').
        expected_pix_fmt: Required pixel format (default 'yuv420p').

    Returns:
        `ProbeResult` with validation outcome and extracted metadata.
    """
    path = Path(file_path)
    logger.debug("Starting FFprobe validation. file_path=%s", path)

    is_ready, pre_error = await asyncio.to_thread(_check_file_ready, path)
    if not is_ready:
        logger.warning("Pre-probe file check failed. file_path=%s reason=%s", path, pre_error)
        return ProbeResult(valid=False, error=pre_error)

    # Use -output_format json (current FFprobe 6.x flag; -print_format is deprecated).
    args = [
        ffprobe_path,
        "-v", "error",
        "-output_format", "json",
        "-select_streams", "v:0",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    data, run_error = await _run_ffprobe_json(args, timeout_sec=timeout_sec)
    if data is None:
        logger.warning("FFprobe execution failed. file_path=%s reason=%s", path, run_error)
        return ProbeResult(valid=False, error=run_error)

    result = parse_probe_payload(
        data,
        expected_codec=expected_codec,
        expected_pix_fmt=expected_pix_fmt,
    )
    if result.valid:
        logger.debug(
            "FFprobe validation succeeded. file_path=%s codec=%s pix_fmt=%s "
            "resolution=%sx%s fps=%s duration_sec=%.3f",
            path,
            result.codec,
            result.pix_fmt,
            result.width,
            result.height,
            result.fps,
            result.duration_sec,
        )
    else:
        logger.warning(
            "FFprobe validation failed. file_path=%s reason=%s",
            path,
            result.error,
        )
    return result


async def probe_keyframes(
    file_path: str | Path,
    *,
    ffprobe_path: str = "ffprobe",
    timeout_sec: float = 10.0,
) -> list[float]:
    """
    Return keyframe presentation timestamps (`pts_time` in seconds) for a chunk.

    Helpful for verifying that each chunk starts with a keyframe at ~0.0s.

    Args:
        file_path: Local path to the MP4 file.
        ffprobe_path: FFprobe executable name or path.
        timeout_sec: Maximum seconds to wait for FFprobe.

    Returns:
        List of keyframe timestamps in seconds.

    Raises:
        ValueError: If the file does not exist or is empty.
        RuntimeError: If FFprobe fails or times out.
    """
    path = Path(file_path)
    logger.debug("Checking keyframes with FFprobe. file_path=%s", path)

    is_ready, pre_error = await asyncio.to_thread(_check_file_ready, path)
    if not is_ready:
        raise ValueError(pre_error or f"File not ready: {path}")

    args = [
        ffprobe_path,
        "-v", "error",
        "-output_format", "json",
        "-select_streams", "v:0",
        "-skip_frame", "nokey",
        "-show_entries", "frame=pts_time",
        str(path),
    ]
    data, run_error = await _run_ffprobe_json(args, timeout_sec=timeout_sec)
    if data is None:
        raise RuntimeError(run_error or "ffprobe keyframe check failed")

    timestamps: list[float] = []
    for frame in data.get("frames") or []:
        pts = frame.get("pts_time")
        if pts is None or pts == "N/A":
            continue
        try:
            timestamps.append(round(float(pts), 3))
        except (TypeError, ValueError):
            continue

    logger.debug(
        "Keyframe inspection complete. file_path=%s keyframe_count=%d",
        path,
        len(timestamps),
    )
    return timestamps
