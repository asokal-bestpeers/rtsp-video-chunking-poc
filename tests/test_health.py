"""Tests for the basic health endpoint."""

from fastapi.testclient import TestClient


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    """Verify GET /api/health returns 200 OK with expected fields."""
    response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "RTSP Video Chunking POC"
    assert payload["video_codec"] == "libx264"
    assert payload["segment_duration_sec"] == 5
    assert payload["keyframe_interval_sec"] == 5
