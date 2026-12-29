"""Shared pytest fixtures for the RTSP Video Chunking POC."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client() -> TestClient:
    """Provide a synchronous TestClient for the FastAPI app."""
    with TestClient(app) as test_client:
        yield test_client
