"""Application entry point.

Run the server (from the backend/ folder, with the venv active):
    uvicorn app.main:app --reload
"""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api.routes import auth, chat, documents, health
from app.core.config import get_settings
from app.core.errors import register_error_handlers
from app.core.logging import setup_logging
from app.core.rate_limit import LoginRateLimiter
from app.db.session import get_session_factory
from app.ingestion.extractors import OcrConfig, missing_ocr_languages
from app.services.ingestion import fail_interrupted_ingestions

logger = logging.getLogger(__name__)

# Multipart encoding adds some bytes around the file itself.
UPLOAD_OVERHEAD_BYTES = 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs once at startup, after it once at shutdown.

    AI models are NOT loaded here: they load lazily on first use, so the API
    (and the test suite) starts in about a second.
    """
    settings = get_settings()
    logger.info("%s v%s starting (env=%s)", settings.app_name, settings.app_version, settings.app_env)
    try:
        with get_session_factory()() as db:
            interrupted = fail_interrupted_ingestions(db)
        if interrupted:
            logger.warning("Marked %d document(s) interrupted by the last shutdown as failed", interrupted)
    except SQLAlchemyError:
        # Don't refuse to start: /health will report the database problem.
        logger.exception("Could not check for interrupted documents at startup")
    missing = missing_ocr_languages(OcrConfig.from_settings(settings))
    if missing:
        logger.warning(
            "Tesseract has no data for OCR language(s) %s (OCR_TESSDATA_DIR=%s); "
            "scanned pages in those languages will fail to process",
            "+".join(missing),
            settings.ocr_tessdata_dir or "default",
        )
    yield
    logger.info("%s shutting down", settings.app_name)


async def log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Middleware: wraps every request to log method, path, status and duration."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("%s %s -> unhandled error", request.method, request.url.path)
        raise
    duration_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s -> %d (%.1f ms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",  # browsers must not guess content types
    "X-Frame-Options": "DENY",  # no embedding in other sites' frames (clickjacking)
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",  # API responses contain private data
}


async def add_security_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    return response


def create_app() -> FastAPI:
    """App factory: builds a fresh, fully configured FastAPI app.

    A factory (instead of one global app) lets tests build an app with
    different settings, e.g. APP_ENV=production.
    """
    settings = get_settings()
    setup_logging(settings.log_level)

    is_production = settings.app_env == "production"
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Bilingual (Bangla + English) document question answering with citations.",
        lifespan=lifespan,
        # Interactive API docs are great in development, but hide them in production.
        docs_url=None if is_production else "/docs",
        redoc_url=None,
        openapi_url=None if is_production else "/openapi.json",
    )

    async def limit_request_size(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Reject oversized bodies from the Content-Length header, before reading them."""
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes + UPLOAD_OVERHEAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "code": "payload_too_large",
                        "message": f"Request too large. Maximum upload size is {settings.max_upload_mb} MB.",
                    }
                },
            )
        return await call_next(request)

    app.state.login_limiter = LoginRateLimiter(
        settings.login_max_failures,
        settings.login_window_seconds,
        ip_max_failures=settings.login_max_failures_per_ip,
    )
    register_error_handlers(app)
    # Each middleware added wraps the ones before it, so the last added runs
    # first. Security headers wrap the size limit and logging, so every
    # response gets them, including the early 413. Only CORS (added last) sits
    # outside: browser preflight (OPTIONS) replies don't carry them.
    app.middleware("http")(limit_request_size)
    app.middleware("http")(log_requests)
    app.middleware("http")(add_security_headers)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    for router in (health.router, auth.router, documents.router, chat.router):
        app.include_router(router, prefix=settings.api_prefix)
    return app


app = create_app()
