"""Application entry point.

Run the server (from the backend/ folder, with the venv active):
    uvicorn app.main:app --reload
"""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from app.api.routes import health
from app.core.config import get_settings
from app.core.logging import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs once at startup, after it once at shutdown.

    Later phases will use this to open the DB pool and (lazily) load AI models.
    """
    settings = get_settings()
    logger.info("%s v%s starting (env=%s)", settings.app_name, settings.app_version, settings.app_env)
    yield
    logger.info("%s shutting down", settings.app_name)


async def log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Middleware: wraps every request to log method, path, status and duration."""
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s -> %d (%.1f ms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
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
        lifespan=lifespan,
        # Interactive API docs are great in development, but hide them in production.
        docs_url=None if is_production else "/docs",
        redoc_url=None,
        openapi_url=None if is_production else "/openapi.json",
    )

    app.middleware("http")(log_requests)
    app.include_router(health.router, prefix=settings.api_prefix)
    return app


app = create_app()
