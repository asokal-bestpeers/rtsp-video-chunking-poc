"""Unit tests for Step 3 FFprobe utility and FFmpeg recorder."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.models.domain import EncodingConfig
from app.services.ffmpeg_recorder import (
    FFmpegRecorder,
    RecorderProgress,
    build_ffmpeg_command,
    classify_ffmpeg_error,
)
from app.utils.ffprobe import parse_probe_payload, probe_keyframes, probe_media


def _generate_synthetic_mp4(
    output_path: Path,
    *,
    duration_sec: float = 3.0,
    fps: int = 25,
    codec: str = "libx264",
    pix_fmt: str = "yuv420p",
) -> None:
    """Create a tiny local test video with FFmpeg (no network required)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc=size=320x240:rate={fps}",
        "-t", str(duration_sec),
        "-c:v", codec, "-pix_fmt", pix_fmt,
        "-f", "mp4",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def test_parse_probe_payload_valid_and_fractional_fps() -> None:
    """Verify valid H.264/yuv420p payload parses fractional FPS cleanly."""
    payload = {
        "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "5.005"},
        "streams": [
            {
                "codec_name": "h264",
                "pix_fmt": "yuv420p",
                "width": 1280,
                "height": 720,
                "avg_frame_rate": "30000/1001",
            }
        ],
    }
    res = parse_probe_payload(payload)
    assert res.valid is True
    assert res.codec == "h264"
    assert res.pix_fmt == "yuv420p"
    assert res.width == 1280 and res.height == 720
    assert res.fps == pytest.approx(29.97, abs=0.01)
    assert res.duration_sec == 5.005


def test_parse_probe_payload_rejects_bad_codec_pix_fmt_and_missing_fields() -> None:
    """Verify invalid codec, pixel format, container, or duration are rejected."""
    wrong_codec = {
        "format": {"format_name": "mp4", "duration": "5.0"},
        "streams": [{"codec_name": "hevc", "pix_fmt": "yuv420p", "width": 640, "height": 480}],
    }
    assert parse_probe_payload(wrong_codec).valid is False

    wrong_pix = {
        "format": {"format_name": "mp4", "duration": "5.0"},
        "streams": [{"codec_name": "h264", "pix_fmt": "yuv444p", "width": 640, "height": 480}],
    }
    assert parse_probe_payload(wrong_pix).valid is False

    no_duration = {
        "format": {"format_name": "mp4"},
        "streams": [{"codec_name": "h264", "pix_fmt": "yuv420p", "width": 640, "height": 480}],
    }
    assert parse_probe_payload(no_duration).valid is False

    bad_container = {
        "format": {"format_name": "avi", "duration": "5.0"},
        "streams": [{"codec_name": "h264", "pix_fmt": "yuv420p", "width": 640, "height": 480}],
    }
    assert parse_probe_payload(bad_container).valid is False


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_probe_media_and_keyframes_on_part_and_corrupt_files(tmp_path: Path) -> None:
    """Verify ffprobe validates a real MP4 even with a .part extension."""
    async def _run() -> None:
        valid_part = tmp_path / "chunk_000001.part"
        _generate_synthetic_mp4(valid_part, duration_sec=2.0, fps=25)

        res = await probe_media(valid_part)
        assert res.valid is True
        assert res.codec == "h264"
        assert res.pix_fmt == "yuv420p"
        assert res.width == 320 and res.height == 240
        assert res.duration_sec == pytest.approx(2.0, abs=0.2)

        keyframes = await probe_keyframes(valid_part)
        assert len(keyframes) >= 1
        assert keyframes[0] == pytest.approx(0.0, abs=0.05)

        empty_part = tmp_path / "empty.part"
        empty_part.write_bytes(b"")
        assert (await probe_media(empty_part)).valid is False

        corrupt_part = tmp_path / "corrupt.part"
        corrupt_part.write_bytes(b"not-an-mp4-file-at-all")
        assert (await probe_media(corrupt_part)).valid is False

        missing_part = tmp_path / "missing.part"
        assert (await probe_media(missing_part)).valid is False

    asyncio.run(_run())


def test_build_ffmpeg_command_ordering_and_options(tmp_path: Path) -> None:
    """Verify FFmpeg input/encoding/keyframe/segment flags and ordering."""
    settings = Settings(
        _env_file=None,
        rtsp_transport="tcp",
        rtsp_timeout_us=10_000_000,
        enable_audio=False,
        enable_faststart=True,
        use_wallclock_timestamps=True,
    )
    cfg = EncodingConfig(
        video_codec="libx264",
        preset="veryfast",
        crf=23,
        pix_fmt="yuv420p",
        threads=2,
        keyframe_interval_sec=5,
        target_segment_sec=5,
        maxrate="4M",
        bufsize="8M",
    )
    cmd = build_ffmpeg_command(
        rtsp_url="rtsp://user:pass@127.0.0.1:8554/stream",
        staging_pattern=tmp_path / "chunk_%06d.part",
        segment_list_path=tmp_path / "segments_abc.csv",
        start_sequence=7,
        encoding_config=cfg,
        settings=settings,
    )

    assert isinstance(cmd, list)
    input_idx = cmd.index("-i")
    assert cmd.index("-rtsp_transport") < input_idx
    assert cmd.index("-timeout") < input_idx
    assert cmd.index("-use_wallclock_as_timestamps") < input_idx
    assert cmd[cmd.index("-timeout") + 1] == "10000000"
    assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "libx264"
    assert cmd[cmd.index("-preset") + 1] == "veryfast"
    assert cmd[cmd.index("-crf") + 1] == "23"
    assert cmd[cmd.index("-pix_fmt") + 1] == "yuv420p"
    assert cmd[cmd.index("-threads") + 1] == "2"
    assert cmd[cmd.index("-maxrate") + 1] == "4M"
    assert cmd[cmd.index("-bufsize") + 1] == "8M"
    assert cmd[cmd.index("-sc_threshold") + 1] == "0"
    assert cmd[cmd.index("-force_key_frames") + 1] == "expr:gte(t,n_forced*5)"
    assert "scenecut=0:open-gop=0:keyint=300:min-keyint=1" in cmd
    assert cmd[cmd.index("-f") + 1] == "segment"
    assert cmd[cmd.index("-segment_format") + 1] == "mp4"
    assert cmd[cmd.index("-segment_list_type") + 1] == "csv"
    assert cmd[cmd.index("-segment_list_flags") + 1] == "+live"
    assert cmd[cmd.index("-segment_start_number") + 1] == "7"
    assert cmd[cmd.index("-reset_timestamps") + 1] == "1"
    assert cmd[cmd.index("-segment_format_options") + 1] == "movflags=+faststart"
    assert "-an" in cmd


def test_classify_ffmpeg_error_categories() -> None:
    """Verify FFmpeg stderr lines map to the right retry/permanent categories."""
    assert classify_ffmpeg_error(["Server returned 401 Unauthorized"], 1) == "auth_failed"
    assert classify_ffmpeg_error(["av_interleaved_write_frame(): No space left on device"], 1) == "disk_full"
    assert classify_ffmpeg_error(["Server returned 404 Not Found"], 1) == "not_found"
    assert classify_ffmpeg_error(["Protocol not found"], 1) == "invalid_input"
    assert classify_ffmpeg_error(["Connection timed out"], 1) == "network_timeout"
    assert classify_ffmpeg_error([], 0) is None
    assert classify_ffmpeg_error(["mystery failure"], 1) == "unknown"


def test_recorder_is_stalled_and_graceful_stop(tmp_path: Path) -> None:
    """Verify stall detection and SIGTERM -> exit handling using a dummy subprocess."""
    async def _run() -> None:
        settings = Settings(_env_file=None, stop_timeout_sec=2)
        recorder = FFmpegRecorder(
            camera_id="cam_test",
            rtsp_url="rtsp://127.0.0.1:8554/dummy",
            staging_pattern=tmp_path / "chunk_%06d.part",
            segment_list_path=tmp_path / "segments.csv",
            start_sequence=1,
            encoding_config=EncodingConfig(),
            settings=settings,
        )

        # Spawn a harmless sleeping process to verify SIGTERM teardown without RTSP.
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; time.sleep(30)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        recorder._proc = proc
        recorder._started_at_mono = time.monotonic() - 20
        recorder._latest_progress = RecorderProgress(
            frame=10,
            fps=25.0,
            speed=1.0,
            updated_at_mono=time.monotonic() - 20,
        )
        assert recorder.is_stalled(time.monotonic(), stall_timeout_sec=15) is True

        recorder._latest_progress = RecorderProgress(
            frame=20,
            fps=25.0,
            speed=1.0,
            updated_at_mono=time.monotonic(),
        )
        assert recorder.is_stalled(time.monotonic(), stall_timeout_sec=15) is False

        exit_info = await recorder.stop(timeout_sec=2)
        assert exit_info.was_stopped_by_caller is True
        assert recorder.is_running is False

    asyncio.run(_run())
