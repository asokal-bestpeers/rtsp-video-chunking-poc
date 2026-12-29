"""Unit tests for Swagger stream start, stop, and status API endpoints.

Uses a fake/mocked FFmpegRecorder so no real camera or FFmpeg subprocess is
touched during automated testing.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app
from app.services.ffmpeg_recorder import RecorderExitInfo, RecorderProgress


class _FakeRecorder:
    """Minimal in-memory stand-in for FFmpegRecorder during API tests."""

    def __init__(self, *, fail_on_start: bool = False, **kwargs) -> None:
        self.camera_id = kwargs["camera_id"]
        self._fail_on_start = fail_on_start
        self._running = False
        self._pid = 42424
        self._started_at_mono = time.monotonic()
        self._exit_event = asyncio.Event()

    @property
    def pid(self) -> int | None:
        return self._pid if self._running else None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def latest_progress(self) -> RecorderProgress | None:
        if not self._running:
            return None
        return RecorderProgress(
            frame=25,
            fps=25.0,
            speed=1.05,
            out_time_ms=1000,
            updated_at_mono=time.monotonic(),
        )

    @property
    def last_progress_at(self) -> float | None:
        return time.monotonic()

    @property
    def last_stderr_lines(self) -> list[str]:
        return []

    async def start(self) -> int:
        if self._fail_on_start:
            raise OSError("Simulated ffmpeg binary launch failure")
        self._running = True
        self._started_at_mono = time.monotonic()
        return self._pid

    def is_stalled(self, now_mono: float, stall_timeout_sec: float) -> bool:
        return False

    async def wait(self) -> RecorderExitInfo:
        await self._exit_event.wait()
        return RecorderExitInfo(return_code=0, classified_error=None, last_stderr_lines=[])

    async def stop(self, timeout_sec: float | None = None) -> RecorderExitInfo:
        self._running = False
        self._exit_event.set()
        return RecorderExitInfo(
            return_code=0,
            classified_error=None,
            last_stderr_lines=[],
            was_stopped_by_caller=True,
        )


def _isolated_settings(tmp_path: Path) -> Settings:
    """Return test settings pointing inside pytest's temporary directory."""
    return Settings(
        _env_file=None,
        recording_root=str(tmp_path / "recordings"),
        temp_frames_root=str(tmp_path / "temp_frames"),
        database_path=str(tmp_path / "data" / "metadata.db"),
        min_free_disk_mb=1,
        max_active_streams=4,
        max_host_cpu_percent=99.0,
        min_available_ram_mb=1,
        stop_timeout_sec=2,
        segment_poll_interval_sec=0.1,
    )


def test_start_status_and_stop_camera_flow(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify start, status, duplicate blocking, stop, and credential redaction."""
    secret_pass = "SuperSecret%40Pass123"
    test_url = f"rtsp://admin:{secret_pass}@192.0.2.10:554/streaming/channels/101"
    test_settings = _isolated_settings(tmp_path)
    created_recorders: list[_FakeRecorder] = []

    def _recorder_factory(**kwargs) -> _FakeRecorder:
        rec = _FakeRecorder(**kwargs)
        created_recorders.append(rec)
        return rec

    caplog.set_level(logging.DEBUG)
    with (
        patch("app.main.get_settings", return_value=test_settings),
        patch("app.services.stream_manager.FFmpegRecorder", side_effect=_recorder_factory),
        TestClient(create_app()) as client,
    ):
        # Lifespan initializes one shared StreamManager with zero auto-started cameras.
        manager_ref = client.app.state.stream_manager
        assert manager_ref is not None
        assert len(created_recorders) == 0

        # 1. Start camera
        start_resp = client.post(
            "/api/streams/start",
            json={"camera_id": "camera_001", "rtsp_url": test_url},
        )
        assert start_resp.status_code == 202
        start_data = start_resp.json()
        assert start_data["success"] is True
        assert start_data["camera_id"] == "camera_001"
        assert start_data["stream_id"]
        assert "rtsp_url" not in start_data
        assert secret_pass not in start_resp.text
        assert "SuperSecret" not in start_resp.text

        # Same shared StreamManager stays attached.
        assert client.app.state.stream_manager is manager_ref

        # 2. Starting same camera again returns 409 and does NOT spawn a 2nd recorder.
        dup_resp = client.post(
            "/api/streams/start",
            json={"camera_id": "camera_001", "rtsp_url": test_url},
        )
        assert dup_resp.status_code == 409
        assert secret_pass not in dup_resp.text

        # 3. Status endpoint shows active camera with no credentials.
        status_resp = client.get("/api/streams/camera_001/status")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["camera_id"] == "camera_001"
        assert status_data["is_recording"] is True
        assert status_data["stream_id"] == start_data["stream_id"]
        assert secret_pass not in status_resp.text
        assert len(created_recorders) == 1

        # 4. Stop camera gracefully
        stop_resp = client.post(
            "/api/streams/stop",
            json={"camera_id": "camera_001"},
        )
        assert stop_resp.status_code == 200
        stop_data = stop_resp.json()
        assert stop_data["success"] is True
        assert stop_data["camera_id"] == "camera_001"
        assert stop_data["status"] == "stopped"

        # 5. Stopping again when idle returns 404.
        stop_again = client.post(
            "/api/streams/stop",
            json={"camera_id": "camera_001"},
        )
        assert stop_again.status_code == 404

        # 6. Status remains readable after stop, showing is_recording=False.
        stopped_status = client.get("/api/streams/camera_001/status")
        assert stopped_status.status_code == 200
        assert stopped_status.json()["is_recording"] is False
        assert stopped_status.json()["status"] == "stopped"

    # Secret password must never appear in any captured log line.
    assert secret_pass not in caplog.text
    assert "SuperSecret" not in caplog.text


def test_invalid_inputs_and_unknown_camera(tmp_path: Path) -> None:
    """Verify validation errors for HTTP URL, missing URL, bad camera ID, and 404s."""
    test_settings = _isolated_settings(tmp_path)
    secret_pass = "MyHttpSecret99"

    with (
        patch("app.main.get_settings", return_value=test_settings),
        TestClient(create_app()) as client,
    ):
        # HTTP scheme rejected explicitly (not silently rewritten to rtsp://).
        bad_scheme = client.post(
            "/api/streams/start",
            json={
                "camera_id": "camera_001",
                "rtsp_url": f"http://admin:{secret_pass}@192.0.2.10:554/streaming/channels/101",
            },
        )
        assert bad_scheme.status_code == 400
        assert "http" in bad_scheme.json()["detail"].lower()
        assert secret_pass not in bad_scheme.text

        # Missing rtsp_url returns 422 from Pydantic.
        missing_url = client.post("/api/streams/start", json={"camera_id": "camera_001"})
        assert missing_url.status_code == 422

        # Unsafe camera_id rejected with 400.
        bad_id = client.post(
            "/api/streams/start",
            json={
                "camera_id": "../evil",
                "rtsp_url": "rtsp://127.0.0.1:8554/stream",
            },
        )
        assert bad_id.status_code == 400

        # Unknown camera stop and status return 404.
        assert client.post("/api/streams/stop", json={"camera_id": "unknown_cam"}).status_code == 404
        assert client.get("/api/streams/unknown_cam/status").status_code == 404


def test_ffmpeg_startup_failure_and_graceful_app_shutdown(tmp_path: Path) -> None:
    """Verify recorder failure handling and graceful StreamManager shutdown in lifespan."""
    test_settings = _isolated_settings(tmp_path)
    active_recorder = _FakeRecorder(camera_id="camera_002")

    with (
        patch("app.main.get_settings", return_value=test_settings),
        patch(
            "app.services.stream_manager.FFmpegRecorder",
            return_value=active_recorder,
        ),
    ):
        # Enter and exit lifespan while a camera is recording to verify clean shutdown.
        with TestClient(create_app()) as client:
            resp = client.post(
                "/api/streams/start",
                json={"camera_id": "camera_002", "rtsp_url": "rtsp://127.0.0.1:8554/stream"},
            )
            assert resp.status_code == 202
            stream_id = resp.json()["stream_id"]

            # Give supervisor task a tick to start the fake recorder.
            assert client.get("/api/streams/camera_002/status").status_code == 200

        # Exiting TestClient runs lifespan shutdown -> recorder stopped cleanly.
        assert active_recorder.is_running is False

    # Verify DB recorded the camera as stopped after lifespan shutdown.
    async def _check_stopped() -> str:
        from app.services.metadata_store import MetadataStore

        store = MetadataStore(test_settings.database_path)
        rec = await store.get_stream(stream_id)
        assert rec is not None
        return rec.status.value

    assert asyncio.run(_check_stopped()) == "stopped"

    # Now verify FFmpeg startup error transitions stream cleanly without crashing API.
    failing_recorder = _FakeRecorder(camera_id="camera_fail", fail_on_start=True)
    with (
        patch("app.main.get_settings", return_value=test_settings),
        patch(
            "app.services.stream_manager.FFmpegRecorder",
            return_value=failing_recorder,
        ),
        TestClient(create_app()) as client,
    ):
        resp = client.post(
            "/api/streams/start",
            json={"camera_id": "camera_fail", "rtsp_url": "rtsp://127.0.0.1:8554/stream"},
        )
        assert resp.status_code == 202

        # Stop waits for supervisor cleanup after failed launch.
        client.post("/api/streams/stop", json={"camera_id": "camera_fail"})
        status_resp = client.get("/api/streams/camera_fail/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["is_recording"] is False


def test_start_stream_handles_direct_unexpected_error(tmp_path: Path) -> None:
    """Verify unexpected errors in start_stream return 500 without leaking secrets."""
    test_settings = _isolated_settings(tmp_path)
    secret_pass = "LeakTestSecret77"

    with (
        patch("app.main.get_settings", return_value=test_settings),
        TestClient(create_app()) as client,
    ):
        with patch.object(
            client.app.state.stream_manager,
            "start_stream",
            side_effect=RuntimeError(f"boom rtsp://admin:{secret_pass}@10.0.0.1:554/s"),
        ):
            resp = client.post(
                "/api/streams/start",
                json={
                    "camera_id": "camera_err",
                    "rtsp_url": f"rtsp://admin:{secret_pass}@10.0.0.1:554/s",
                },
            )
            assert resp.status_code == 500
            assert secret_pass not in resp.text
            assert "internal error" in resp.json()["detail"].lower()


def test_swagger_openapi_includes_stream_endpoints(tmp_path: Path) -> None:
    """Verify OpenAPI schema exposes start, stop, status, and health routes for Swagger UI."""
    test_settings = _isolated_settings(tmp_path)

    with (
        patch("app.main.get_settings", return_value=test_settings),
        TestClient(create_app()) as client,
    ):
        schema_resp = client.get("/openapi.json")
        assert schema_resp.status_code == 200
        paths = schema_resp.json()["paths"]
        assert "/api/health" in paths
        assert "/api/streams/start" in paths and "post" in paths["/api/streams/start"]
        assert "/api/streams/stop" in paths and "post" in paths["/api/streams/stop"]
        assert "/api/streams/{camera_id}/status" in paths and "get" in paths["/api/streams/{camera_id}/status"]

        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200
