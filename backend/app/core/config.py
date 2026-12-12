"""Application settings, loaded from environment variables and the .env file.

Why pydantic-settings?
- Every setting has a type, so bad values (e.g. LOG_LEVEL=LOUD) fail loudly at startup.
- Priority order: real environment variables  >  .env file  >  defaults below.
  That lets Docker/production override anything without editing files.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ directory (this file is backend/app/core/config.py).
# Using an absolute path means .env is found no matter where you start the server from.
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated variables in .env instead of crashing
    )

    app_name: str = "DocuMind AI"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_prefix: str = "/api/v1"


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings object (created on first call, then cached)."""
    return Settings()
