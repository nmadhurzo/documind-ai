"""Import every model here so `Base.metadata` knows about all tables.

Alembic imports this package to autogenerate migrations; a model missing from
this list would be invisible to it.
"""

from app.models.chunk import Chunk
from app.models.document import Document, DocumentStatus
from app.models.user import User

__all__ = ["Chunk", "Document", "DocumentStatus", "User"]
