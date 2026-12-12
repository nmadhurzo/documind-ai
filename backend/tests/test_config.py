import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_environment_variable_overrides_default(monkeypatch) -> None:
    monkeypatch.setenv("APP_NAME", "Test App")

    # _env_file=None: ignore the real .env so the test only depends on what it sets.
    settings = Settings(_env_file=None)

    assert settings.app_name == "Test App"


def test_invalid_log_level_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "LOUD")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_invalid_app_env_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("APP_ENV", "staging-ish")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
