import uuid

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.security import create_access_token, hash_password, verify_password

REGISTER = "/api/v1/auth/register"
LOGIN = "/api/v1/auth/login"
ME = "/api/v1/auth/me"


def test_password_hashing_is_one_way_and_salted() -> None:
    first, second = hash_password("secret-123"), hash_password("secret-123")

    assert first != second  # random salt
    assert "secret-123" not in first
    assert verify_password("secret-123", first)
    assert not verify_password("wrong", first)


def test_register_login_and_me(client: TestClient) -> None:
    created = client.post(REGISTER, json={"email": "Ana@Example.com", "password": "long-password"})
    assert created.status_code == 201
    assert created.json()["email"] == "ana@example.com"  # normalized
    assert "password" not in created.text and "hashed" not in created.text

    token = client.post(LOGIN, data={"username": "ANA@example.com", "password": "long-password"})
    assert token.status_code == 200
    headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
    assert client.get(ME, headers=headers).json()["email"] == "ana@example.com"


def test_duplicate_email_is_rejected(client: TestClient) -> None:
    client.post(REGISTER, json={"email": "a@example.com", "password": "long-password"})
    response = client.post(REGISTER, json={"email": "A@example.com", "password": "other-password"})

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_concurrent_registration_with_same_email_is_409(client: TestClient, db_session, monkeypatch) -> None:
    """If two sign-ups race past the "email taken?" check, the unique
    constraint must produce a clean 409, not a 500."""
    assert client.post(REGISTER, json={"email": "race@example.com", "password": "long-password"}).status_code == 201
    monkeypatch.setattr(db_session, "scalar", lambda *args, **kwargs: None)  # check sees nothing
    response = client.post(REGISTER, json={"email": "race@example.com", "password": "long-password"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


def test_invalid_registration_input(client: TestClient) -> None:
    bad_email = client.post(REGISTER, json={"email": "not-an-email", "password": "long-password"})
    short_password = client.post(REGISTER, json={"email": "b@example.com", "password": "short"})

    assert bad_email.status_code == 422
    assert short_password.status_code == 422
    assert short_password.json()["error"]["code"] == "validation_error"


def test_wrong_password_and_unknown_email_look_identical(client: TestClient) -> None:
    client.post(REGISTER, json={"email": "c@example.com", "password": "long-password"})
    wrong = client.post(LOGIN, data={"username": "c@example.com", "password": "nope-nope"})
    unknown = client.post(LOGIN, data={"username": "nobody@example.com", "password": "nope-nope"})

    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()  # don't reveal which emails exist


def test_protected_routes_require_a_valid_token(client: TestClient) -> None:
    settings = get_settings()
    secret = settings.jwt_secret_key.get_secret_value()
    expired = create_access_token(uuid.uuid4(), secret, "HS256", expires_minutes=-1)
    forged = create_access_token(uuid.uuid4(), "attacker-secret-" * 4, "HS256", expires_minutes=60)

    for headers in [{}, {"Authorization": "Bearer garbage"}, {"Authorization": f"Bearer {expired}"},
                    {"Authorization": f"Bearer {forged}"}]:
        for method, path in [("GET", ME), ("GET", "/api/v1/documents"), ("POST", "/api/v1/chat"),
                             ("GET", "/api/v1/conversations"), ("POST", "/api/v1/search")]:
            response = client.request(method, path, headers=headers, json={"question": "x", "query": "x"})
            assert response.status_code == 401, (method, path, headers)


def test_token_of_deleted_user_is_rejected(client: TestClient, register_user, db_session) -> None:
    from app.models import User

    headers = register_user("gone@example.com")
    db_session.query(User).filter_by(email="gone@example.com").delete()
    db_session.commit()

    assert client.get(ME, headers=headers).status_code == 401
