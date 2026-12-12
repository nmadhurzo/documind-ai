"""Shared pytest fixtures. pytest loads this file automatically, before any test.

Database strategy
-----------------
1. SAFETY: before anything else, point POSTGRES_DB at the *test* database, so no
   test can ever touch your real development data.
2. Once per test run: reset the test database and apply all Alembic migrations
   (this also tests that the migrations themselves work).
3. Per test: run inside a transaction that is rolled back afterwards, so every
   test starts from an empty database and tests can't affect each other.
"""

import os
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.db.session import get_db
from app.main import create_app

# 1. Safety net. Runs at import time, before any fixture or app code reads settings.
os.environ["POSTGRES_DB"] = Settings().postgres_test_db


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Iterator[None]:
    """get_settings() is cached; clear it so each test sees its own env vars."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def test_engine() -> Iterator[Engine]:
    """2. One engine for the whole test run, with a freshly migrated test database."""
    url = Settings().database_url
    if not url.database.endswith("_test"):
        pytest.exit(f"Refusing to run tests against non-test database {url.database!r}")

    engine = create_engine(url)
    alembic_cfg = Config(BACKEND_DIR / "alembic.ini")
    with engine.begin() as connection:
        alembic_cfg.attributes["connection"] = connection
        command.downgrade(alembic_cfg, "base")  # drop everything left from a previous run
        command.upgrade(alembic_cfg, "head")  # recreate from migrations
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(test_engine: Engine) -> Iterator[Session]:
    """3. A session whose changes are always rolled back after the test.

    join_transaction_mode="create_savepoint" means even session.commit() inside
    a test only commits a SAVEPOINT; the outer transaction is still rolled back.
    """
    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def make_client(db_session: Session):
    """Build a TestClient for a fresh app whose routes use the test db_session."""

    def _make_client() -> TestClient:
        app: FastAPI = create_app()
        app.dependency_overrides[get_db] = lambda: db_session
        return TestClient(app)

    return _make_client


@pytest.fixture
def client(make_client) -> Iterator[TestClient]:
    """An in-process HTTP client: calls the app directly, no real server needed."""
    with make_client() as test_client:
        yield test_client
