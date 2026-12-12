"""Shared pytest fixtures. pytest loads this file automatically."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Iterator[None]:
    """get_settings() is cached; clear it so each test sees its own env vars."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def client() -> Iterator[TestClient]:
    """An in-process HTTP client: calls the app directly, no real server needed."""
    with TestClient(create_app()) as test_client:
        yield test_client
