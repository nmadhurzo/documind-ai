"""Shared pytest fixtures. pytest loads this file automatically, before any test.

Database strategy
-----------------
1. SAFETY: before anything else, point POSTGRES_DB at the *test* database, so no
   test can ever touch your real development data.
2. Once per test run: reset the test database and apply all Alembic migrations
   (this also tests that the migrations themselves work).
3. Per test: run inside a transaction that is rolled back afterwards, so every
   test starts from an empty database and tests can't affect each other.

AI models are replaced by fakes (tests/fakes.py) in API tests. Tests that need
the real models are marked `model` and run with:  pytest -m model
"""

import os
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from app.api.deps import get_storage
from app.core.config import BACKEND_DIR, Settings, get_settings
from app.db.session import get_db, get_session_factory
from app.generation.llm import get_llm
from app.main import create_app
from app.retrieval.embeddings import get_embedder
from app.retrieval.reranker import get_reranker
from app.services.search import bm25_cache
from app.services.storage import FileStorage
from tests.fakes import FakeEmbedder, FakeLLM, FakeReranker

# 1. Safety net. Runs at import time, before any fixture or app code reads settings.
os.environ["POSTGRES_DB"] = Settings().postgres_test_db

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def clear_caches() -> Iterator[None]:
    """get_settings() and the BM25 index are cached; reset them for every test."""
    get_settings.cache_clear()
    bm25_cache.clear()
    yield
    get_settings.cache_clear()
    bm25_cache.clear()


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
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def storage(tmp_path: Path) -> FileStorage:
    return FileStorage(tmp_path / "uploads")


@pytest.fixture
def make_client(
    db_session: Session,
    fake_embedder: FakeEmbedder,
    fake_reranker: FakeReranker,
    fake_llm: FakeLLM,
    storage: FileStorage,
) -> Callable[[], TestClient]:
    """Build a TestClient for a fresh app wired to the test DB, fakes and temp storage."""

    def _make_client() -> TestClient:
        app: FastAPI = create_app()
        app.dependency_overrides.update(
            {
                get_db: lambda: db_session,
                # Background ingestion normally opens its own session; in tests it
                # must reuse the test session to see the uncommitted test data.
                get_session_factory: lambda: (lambda: nullcontext(db_session)),
                get_embedder: lambda: fake_embedder,
                get_reranker: lambda: fake_reranker,
                get_llm: lambda: fake_llm,
                get_storage: lambda: storage,
            }
        )
        return TestClient(app)

    return _make_client


@pytest.fixture
def client(make_client) -> Iterator[TestClient]:
    """An in-process HTTP client: calls the app directly, no real server needed."""
    with make_client() as test_client:
        yield test_client


@pytest.fixture
def register_user(client: TestClient) -> Callable[[str], dict[str, str]]:
    """Create an account and return Authorization headers for it."""

    def _register(email: str = "reader@example.com", password: str = "correct-horse-1") -> dict[str, str]:
        assert client.post("/api/v1/auth/register", json={"email": email, "password": password}).status_code == 201
        token = client.post(
            "/api/v1/auth/login", data={"username": email, "password": password}
        ).json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    return _register


@pytest.fixture
def upload(client: TestClient):
    """Upload a file (path in tests/fixtures, or raw bytes) and return the response."""

    def _upload(headers: dict[str, str], name: str, data: bytes | None = None):
        content = data if data is not None else (FIXTURES / name).read_bytes()
        return client.post("/api/v1/documents", headers=headers, files={"file": (name, content)})

    return _upload
