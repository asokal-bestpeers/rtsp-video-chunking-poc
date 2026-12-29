"""Health check API route.

Why this file exists:
    Provides a quick endpoint (`GET /api/health`) to confirm the FastAPI server
    is running and environment settings loaded correctly.
"""

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings
from app.config.settings import Settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(settings: Settings = Depends(get_app_settings)) -> dict:
    """
    Return basic service health and active encoding configuration summary.

    Args:
        settings: Injected application `Settings` instance.

    Returns:
        Dictionary containing server status and key encoding defaults.
    """
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "environment": settings.app_env,
        "video_codec": settings.video_codec,
        "x264_preset": settings.x264_preset,
        "segment_duration_sec": settings.segment_duration_sec,
        "keyframe_interval_sec": settings.keyframe_interval_sec,
    }
