from fastapi.testclient import TestClient

from app.main import create_app


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "DocuMind AI"
    assert body["version"] == "0.1.0"


def test_unknown_route_returns_404(client: TestClient) -> None:
    response = client.get("/api/v1/does-not-exist")

    assert response.status_code == 404


def test_docs_available_in_development(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "development")

    with TestClient(create_app()) as dev_client:
        assert dev_client.get("/docs").status_code == 200


def test_docs_hidden_in_production(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "production")

    with TestClient(create_app()) as prod_client:
        assert prod_client.get("/docs").status_code == 404
        # The health check must still work in production.
        assert prod_client.get("/api/v1/health").json()["environment"] == "production"
