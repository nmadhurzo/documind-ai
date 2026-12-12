from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Shape of the GET /health response. FastAPI validates and documents it."""

    status: str
    app_name: str
    version: str
    environment: str
