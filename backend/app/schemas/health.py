from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Shape of the GET /health response. FastAPI validates and documents it."""

    status: Literal["ok", "degraded"]
    database: Literal["ok", "unavailable"]
    app_name: str
    version: str
    environment: str
