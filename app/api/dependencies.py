"""Shared FastAPI dependency providers.

Why this file exists:
    Gives API route handlers clean access to the single shared instances stored
    on `app.state` during FastAPI startup (settings, storage, metadata store,
    and StreamManager) so requests never create duplicate managers.
"""

from fastapi import Request

from app.config.settings import Settings, get_settings
from app.services.chunk_storage import ChunkStorage
from app.services.metadata_store import MetadataStore
from app.services.stream_manager import StreamManager


def get_app_settings() -> Settings:
    """
    Return the cached application settings object.

    Returns:
        Shared `Settings` instance loaded from environment variables and `.env`.
    """
    return get_settings()


def get_stream_manager(request: Request) -> StreamManager:
    """
    Return the single shared `StreamManager` managed by the FastAPI lifespan.

    Args:
        request: Incoming FastAPI request object.

    Returns:
        Shared `StreamManager` instance from `app.state`.
    """
    return request.app.state.stream_manager


def get_metadata_store(request: Request) -> MetadataStore:
    """
    Return the shared `MetadataStore` managed by the FastAPI lifespan.

    Args:
        request: Incoming FastAPI request object.

    Returns:
        Shared `MetadataStore` instance from `app.state`.
    """
    return request.app.state.metadata_store


def get_chunk_storage(request: Request) -> ChunkStorage:
    """
    Return the shared `ChunkStorage` managed by the FastAPI lifespan.

    Args:
        request: Incoming FastAPI request object.

    Returns:
        Shared `ChunkStorage` instance from `app.state`.
    """
    return request.app.state.storage
