"""Application settings, loaded from environment variables and the .env file.

Why pydantic-settings?
- Every setting has a type, so bad values (e.g. LOG_LEVEL=LOUD) fail loudly at startup.
- Priority order: real environment variables  >  .env file  >  defaults below.
  That lets Docker/production override anything without editing files.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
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
    # Browser origins allowed to call the API (the React dev server by default).
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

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

    # --- Authentication (JWT) ---
    # Required. Generate with: python3 -c "import secrets; print(secrets.token_urlsafe(48))"
    jwt_secret_key: SecretStr
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 8
    # Brute-force protection: failed logins allowed per (IP, email) per window.
    login_max_failures: int = 10
    login_window_seconds: int = 15 * 60
    # Failed logins allowed per IP across all emails (stops password spraying).
    # Generous because users behind one proxy/NAT share an IP.
    login_max_failures_per_ip: int = 100

    # --- Document ingestion ---
    max_upload_mb: int = 20
    # Scanned pages need seconds of OCR each, so cap how many a PDF may have.
    max_pdf_pages: int = 500
    upload_dir: Path = BACKEND_DIR / "storage" / "uploads"
    # OCR (Tesseract) for scanned pages and legacy (non-Unicode) Bangla fonts.
    ocr_enabled: bool = True
    ocr_languages: str = "ben+eng"
    ocr_dpi: int = 300
    # Pages with fewer extracted characters than this are treated as scanned images.
    ocr_min_chars: int = 25
    # Folder holding Tesseract's *.traineddata files. Empty = Tesseract's own
    # default. A relative path is relative to the backend/ folder.
    ocr_tessdata_dir: Path | None = None

    # --- Chunking (characters) ---
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Embeddings ---
    # After the first download, set true: models then load only from the local
    # cache, with no network calls to Hugging Face at startup.
    models_local_files_only: bool = False
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024  # must match the model AND the vector(...) column
    embedding_device: Literal["auto", "mps", "cpu", "cuda"] = "auto"
    embedding_batch_size: int = 8
    embedding_max_seq_length: int = 512  # tokens; bge-m3 supports 8192 but RAM is limited

    # --- Retrieval ---
    retrieval_candidates: int = 30  # how many results vector and BM25 each contribute
    retrieval_top_k: int = 5  # how many chunks go to the LLM
    rrf_k: int = 60  # Reciprocal Rank Fusion constant (60 is the standard value)
    # Cross-encoder reranker. Set RERANKER_MODEL= (empty) to disable reranking.
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_max_length: int = 512
    # Chunks whose rerank score (0..1) is below this are not used as evidence.
    rerank_min_score: float = 0.05

    # --- LLM (Ollama) ---
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "gemma3:4b"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096  # context window in tokens (more = more RAM)
    llm_timeout_seconds: int = 180
    llm_keep_alive: str = "10m"  # how long Ollama keeps the model in memory after use

    # --- Conversations ---
    query_rewrite: bool = True  # rewrite follow-up questions into standalone ones
    history_turns: int = 3  # previous question/answer pairs used for follow-ups

    @field_validator("ocr_tessdata_dir", mode="before")
    @classmethod
    def _resolve_tessdata_dir(cls, value: object) -> object:
        if value in (None, ""):
            return None
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else BACKEND_DIR / path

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

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings object (created on first call, then cached)."""
    return Settings()
