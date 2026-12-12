import uuid
from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, CreatedAtMixin

if TYPE_CHECKING:
    from app.models.document import Document

# Dimension of BAAI/bge-m3 dense vectors. Changing the embedding model to one
# with a different size requires a new migration (and re-embedding everything).
EMBEDDING_DIM = 1024


class Chunk(CreatedAtMixin, Base):
    """A small piece of a document's text: the unit we search and cite."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        CheckConstraint("page_start >= 1", name="page_start_positive"),
        CheckConstraint("page_end >= page_start", name="page_range_valid"),
        # HNSW = approximate nearest-neighbour graph index. Without it, every search
        # compares the question against every chunk (fine for 1,000 chunks, slow
        # for 1,000,000). vector_cosine_ops makes it serve the <=> cosine operator.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)  # 0, 1, 2... order within the document
    text: Mapped[str] = mapped_column(Text)
    # A chunk can span a page break, so we keep a range. Used for citations.
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    char_count: Mapped[int] = mapped_column(Integer)
    # Normalized embedding vector; NULL until the embedding step has run.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))

    document: Mapped["Document"] = relationship(back_populates="chunks")

    def __repr__(self) -> str:
        return f"<Chunk doc={self.document_id} #{self.chunk_index} pages={self.page_start}-{self.page_end}>"
