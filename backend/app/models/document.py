import enum
import uuid
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, Enum, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin

if TYPE_CHECKING:
    from app.models.chunk import Chunk
    from app.models.user import User


class DocumentStatus(str, enum.Enum):
    """Lifecycle of an uploaded file through the ingestion pipeline."""

    PENDING = "pending"  # uploaded, waiting to be processed
    PROCESSING = "processing"  # text extraction / chunking / embedding in progress
    READY = "ready"  # searchable
    FAILED = "failed"  # see error_message


class Document(TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (
        # The same user can't upload the exact same file twice.
        # (Two different users uploading the same file is fine.)
        UniqueConstraint("owner_id", "sha256"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )

    filename: Mapped[str] = mapped_column(String(255))  # original name, shown to the user
    content_type: Mapped[str] = mapped_column(String(100))  # e.g. "application/pdf"
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))  # content fingerprint (hex)

    status: Mapped[DocumentStatus] = mapped_column(
        # Stored as VARCHAR + CHECK constraint rather than a native Postgres ENUM:
        # native enums are awkward to change in migrations.
        Enum(
            DocumentStatus,
            name="document_status",
            native_enum=False,
            create_constraint=True,
            length=20,
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
        ),
        default=DocumentStatus.PENDING,
        server_default=DocumentStatus.PENDING.value,
    )
    page_count: Mapped[int | None] = mapped_column(Integer)  # filled during ingestion
    language: Mapped[str | None] = mapped_column(String(10))  # e.g. "bn", "en", "mixed"
    error_message: Mapped[str | None] = mapped_column(Text)  # set when status = failed
    # Where the original file is stored, relative to UPLOAD_DIR. Built from UUIDs only,
    # never from the user's filename (prevents path-traversal attacks).
    storage_path: Mapped[str | None] = mapped_column(String(500))
    # "exact" (PDF), "approximate" (DOCX page breaks) or "none" (plain text).
    page_numbering: Mapped[str | None] = mapped_column(String(20))
    # Non-fatal problems found during ingestion (e.g. "OCR unavailable for page 3").
    warnings: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default="[]")

    owner: Mapped["User"] = relationship(back_populates="documents")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Chunk.chunk_index",
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id} filename={self.filename!r} status={self.status.value}>"
