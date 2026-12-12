"""Document upload and management. Every query is filtered by owner_id."""

import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Response, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import AppSettings, CurrentUser, DbSession, EmbedderDep, Storage
from app.core.errors import ConflictError, NotFoundError, PayloadTooLargeError, UnsupportedFileError
from app.db.session import get_session_factory
from app.ingestion.validation import FileValidationError, validate_upload
from app.models import Chunk, Document
from app.schemas.documents import DocumentOut
from app.services.ingestion import run_ingestion_in_background

router = APIRouter(prefix="/documents", tags=["documents"])
SessionFactory = Annotated[sessionmaker[Session], Depends(get_session_factory)]


def _owned_document(db: Session, owner_id: uuid.UUID, document_id: uuid.UUID) -> Document:
    """404 whether the document doesn't exist or belongs to someone else."""
    document = db.get(Document, document_id)
    if document is None or document.owner_id != owner_id:
        raise NotFoundError("Document not found.")
    return document


def _to_out(document: Document, chunk_count: int) -> DocumentOut:
    out = DocumentOut.model_validate(document)
    out.chunk_count = chunk_count
    return out


@router.post("", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def upload_document(
    file: Annotated[UploadFile, File(description="PDF, DOCX or TXT")],
    background: BackgroundTasks,
    user: CurrentUser,
    db: DbSession,
    settings: AppSettings,
    storage: Storage,
    embedder: EmbedderDep,
    session_factory: SessionFactory,
) -> DocumentOut:
    """Upload a file. Returns immediately (202); processing continues in the background."""
    data = file.file.read(settings.max_upload_bytes + 1)  # never read more than limit + 1
    try:
        info = validate_upload(
            file.filename or "", data, settings.max_upload_bytes, settings.max_pdf_pages
        )
    except FileValidationError as exc:
        if len(data) > settings.max_upload_bytes:
            raise PayloadTooLargeError(str(exc)) from exc
        raise UnsupportedFileError(str(exc)) from exc

    existing = db.scalar(
        select(Document).where(Document.owner_id == user.id, Document.sha256 == info.sha256)
    )
    if existing is not None:
        raise ConflictError(f"You already uploaded this file as '{existing.filename}'.")

    document = Document(
        id=uuid.uuid4(),
        owner_id=user.id,
        filename=info.filename,
        content_type=info.content_type,
        size_bytes=info.size_bytes,
        sha256=info.sha256,
    )
    document.storage_path = storage.relative_path(user.id, document.id, info.extension)
    storage.save(document.storage_path, data)
    db.add(document)
    try:
        db.commit()
    except Exception as exc:
        # Never leave a file on disk without its database row.
        db.rollback()
        storage.delete(document.storage_path)
        if isinstance(exc, IntegrityError):
            # Another request stored the same file between our check and commit.
            raise ConflictError("You already uploaded this file.") from exc
        raise

    background.add_task(
        run_ingestion_in_background, session_factory, document.id, settings, storage, embedder
    )
    return _to_out(document, 0)


@router.get("", response_model=list[DocumentOut])
def list_documents(user: CurrentUser, db: DbSession) -> list[DocumentOut]:
    chunk_counts = (
        select(Chunk.document_id, func.count(Chunk.id).label("n"))
        .group_by(Chunk.document_id)
        .subquery()
    )
    rows = db.execute(
        select(Document, func.coalesce(chunk_counts.c.n, 0))
        .outerjoin(chunk_counts, chunk_counts.c.document_id == Document.id)
        .where(Document.owner_id == user.id)
        .order_by(Document.created_at.desc())
    ).all()
    return [_to_out(document, count) for document, count in rows]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: uuid.UUID, user: CurrentUser, db: DbSession) -> DocumentOut:
    document = _owned_document(db, user.id, document_id)
    count = db.scalar(select(func.count(Chunk.id)).where(Chunk.document_id == document.id))
    return _to_out(document, count or 0)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: uuid.UUID, user: CurrentUser, db: DbSession, storage: Storage
) -> Response:
    document = _owned_document(db, user.id, document_id)
    storage_path = document.storage_path
    db.delete(document)  # chunks are removed by ON DELETE CASCADE
    db.commit()
    if storage_path:
        storage.delete(storage_path)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
