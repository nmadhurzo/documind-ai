from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import make_url

from app.core.config import Settings


@pytest.fixture
def isolated_env(monkeypatch) -> pytest.MonkeyPatch:
    """Minimal environment for building Settings without reading the real .env."""
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret")
    monkeypatch.delenv("POSTGRES_DB", raising=False)  # conftest sets it for DB tests
    return monkeypatch


def test_environment_variable_overrides_default(isolated_env) -> None:
    isolated_env.setenv("APP_NAME", "Test App")

    # _env_file=None: ignore the real .env so the test only depends on what it sets.
    settings = Settings(_env_file=None)

    assert settings.app_name == "Test App"


def test_invalid_log_level_is_rejected(isolated_env) -> None:
    isolated_env.setenv("LOG_LEVEL", "LOUD")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_invalid_app_env_is_rejected(isolated_env) -> None:
    isolated_env.setenv("APP_ENV", "staging-ish")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_missing_database_password_is_rejected(isolated_env) -> None:
    isolated_env.delenv("POSTGRES_PASSWORD")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_missing_jwt_secret_is_rejected(isolated_env) -> None:
    isolated_env.delenv("JWT_SECRET_KEY")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_password_is_hidden_when_printed(isolated_env) -> None:
    settings = Settings(_env_file=None)

    assert "test-password" not in repr(settings)
    assert "test-password" not in str(settings.database_url)


def test_database_url_escapes_special_characters(isolated_env) -> None:
    tricky_password = "p@ss/w:rd#1"
    isolated_env.setenv("POSTGRES_PASSWORD", tricky_password)

    url = Settings(_env_file=None).database_url
    # Render to a string and parse it back: the password must survive intact.
    round_trip = make_url(url.render_as_string(hide_password=False))

    assert round_trip.password == tricky_password
    assert round_trip.database == "documind"
    assert round_trip.drivername == "postgresql+psycopg"


def test_relative_tessdata_dir_is_resolved_against_backend_folder(isolated_env) -> None:
    from app.core.config import BACKEND_DIR, Settings

    assert Settings(ocr_tessdata_dir="tessdata").ocr_tessdata_dir == BACKEND_DIR / "tessdata"
    assert Settings(ocr_tessdata_dir="/opt/tess").ocr_tessdata_dir == Path("/opt/tess")
    assert Settings(ocr_tessdata_dir="").ocr_tessdata_dir is None
