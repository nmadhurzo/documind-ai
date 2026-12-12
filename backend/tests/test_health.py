from collections.abc import Iterator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.main import create_app


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["app_name"] == "DocuMind AI"
    assert body["version"] == "0.1.0"


def test_health_reports_503_when_database_is_down() -> None:
    # Point the app at a port where no database is listening.
    dead_engine = create_engine(
        "postgresql+psycopg://nobody:nothing@127.0.0.1:1/none",
        connect_args={"connect_timeout": 1},
    )

    def broken_db() -> Iterator[Session]:
        with Session(dead_engine) as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_db] = broken_db
    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["database"] == "unavailable"


def test_unknown_route_returns_404(client: TestClient) -> None:
    response = client.get("/api/v1/does-not-exist")

    assert response.status_code == 404


def test_docs_available_in_development(make_client, monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "development")

    with make_client() as dev_client:
        assert dev_client.get("/docs").status_code == 200


def test_docs_hidden_in_production(make_client, monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")

    with make_client() as prod_client:
        assert prod_client.get("/docs").status_code == 404
        # The health check must still work in production.
        assert prod_client.get("/api/v1/health").json()["environment"] == "production"
