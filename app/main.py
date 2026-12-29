"""FastAPI application entry point for the RTSP Video Chunking POC.

Why this file exists:
    Builds the FastAPI app, initializes shared services (`ChunkStorage`,
    `MetadataStore`, and one `StreamManager`) through the application lifespan,
    wires the health and stream API routers, and shuts down active FFmpeg
    processes cleanly when the server stops.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api.routes.health import router as health_router
from app.api.routes.streams import router as streams_router
from app.config.settings import Settings, get_settings
from app.services.chunk_storage import ChunkStorage
from app.services.metadata_store import MetadataStore
from app.services.stream_manager import StreamManager
from app.utils.logging import configure_logging

logger = logging.getLogger(__name__)


def _build_services(settings: Settings) -> tuple[ChunkStorage, MetadataStore, StreamManager]:
    """
    Create the shared storage, database, and stream-manager instances.

    Args:
        settings: Active application settings.

    Returns:
        Tuple `(storage, metadata_store, stream_manager)`.
    """
    storage = ChunkStorage(
        recording_root=settings.recording_root,
        temp_frames_root=settings.temp_frames_root,
        min_free_disk_mb=settings.min_free_disk_mb,
    )
    metadata_store = MetadataStore(settings.database_path)
    stream_manager = StreamManager(
        settings=settings,
        storage=storage,
        metadata_store=metadata_store,
    )
    return storage, metadata_store, stream_manager


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """
    Manage shared service startup and graceful shutdown for FastAPI.

    On startup:
        - Loads settings and configures credential-safe logging.
        - Initializes storage, SQLite metadata store, and one shared StreamManager.
        - Runs startup recovery (does NOT auto-start any camera recording).

    On shutdown:
        - Gracefully stops all active camera recordings and releases locks.
    """
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Application startup initiated. app_name=%s", settings.app_name)

    storage, metadata_store, stream_manager = _build_services(settings)
    await stream_manager.startup()

    application.state.settings = settings
    application.state.storage = storage
    application.state.metadata_store = metadata_store
    application.state.stream_manager = stream_manager

    logger.info("Application startup completed. No camera streams auto-started.")
    try:
        yield
    finally:
        logger.info("Application shutdown initiated.")
        await stream_manager.shutdown()
        logger.info("Application shutdown completed.")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application instance.

    Returns:
        Configured `FastAPI` application ready to serve Swagger UI and API routes.
    """
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        description=(
            "Standalone POC for live RTSP ingestion, `libx264` re-encoding into "
            "~5-second MP4 chunks, and stream lifecycle management."
        ),
        debug=settings.debug,
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Catch unexpected errors so stack traces or credentials are never exposed."""
        logger.exception(
            "Unhandled server error. method=%s path=%s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred."},
        )

    # Mount routes under /api so endpoints follow /api/health, /api/streams/*, etc.
    application.include_router(health_router, prefix="/api")
    application.include_router(streams_router, prefix="/api")
    return application


app = create_app()
