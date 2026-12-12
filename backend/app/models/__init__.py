"""Import every model here so `Base.metadata` knows about all tables.

Alembic imports this package to autogenerate migrations; a model missing from
this list would be invisible to it.
"""

from app.models.chunk import EMBEDDING_DIM, Chunk
from app.models.conversation import Conversation, Message
from app.models.document import Document, DocumentStatus
from app.models.user import User

__all__ = [
    "EMBEDDING_DIM",
    "Chunk",
    "Conversation",
    "Document",
    "DocumentStatus",
    "Message",
    "User",
]
