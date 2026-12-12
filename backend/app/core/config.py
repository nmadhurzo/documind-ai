"""Application settings, loaded from environment variables and the .env file.

Why pydantic-settings?
- Every setting has a type, so bad values (e.g. LOG_LEVEL=LOUD) fail loudly at startup.
- Priority order: real environment variables  >  .env file  >  defaults below.
  That lets Docker/production override anything without editing files.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

# backend/ directory (this file is backend/app/core/config.py).
# Using an absolute path means .env is found no matter where you start the server from.
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated variables in .env instead of crashing
    )

    # --- Application ---
    app_name: str = "DocuMind AI"
    app_version: str = "0.1.0"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_prefix: str = "/api/v1"

    # --- Database (PostgreSQL) ---
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "documind"
    # SecretStr hides the value when printed/logged. No default: it MUST come from .env.
    postgres_password: SecretStr
    postgres_db: str = "documind"
    # Used by the test suite, which swaps it in for postgres_db (see tests/conftest.py).
    postgres_test_db: str = "documind_test"
    # Set DB_ECHO=true to log every SQL statement SQLAlchemy sends (great for learning).
    db_echo: bool = False

    # --- Document ingestion ---
    max_upload_mb: int = 20
    upload_dir: Path = BACKEND_DIR / "storage" / "uploads"
    # OCR (Tesseract) for scanned pages and legacy (non-Unicode) Bangla fonts.
    ocr_enabled: bool = True
    ocr_languages: str = "ben+eng"
    ocr_dpi: int = 300
    # Pages with fewer extracted characters than this are treated as scanned images.
    ocr_min_chars: int = 25

    # --- Chunking (characters) ---
    chunk_size: int = 1000
    chunk_overlap: int = 150

    @property
    def database_url(self) -> URL:
        # URL.create escapes special characters in the password safely,
        # unlike building "postgresql://user:pass@host/db" with an f-string.
        return URL.create(
            drivername="postgresql+psycopg",  # SQLAlchemy dialect + psycopg 3 driver
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings object (created on first call, then cached)."""
    return Settings()
