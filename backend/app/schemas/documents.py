import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models import DocumentStatus


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    status: DocumentStatus
    page_count: int | None
    page_numbering: str | None
    language: str | None
    chunk_count: int = 0
    warnings: list[str]
    error_message: str | None
    created_at: datetime
    updated_at: datetime
