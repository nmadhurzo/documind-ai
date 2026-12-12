"""Ingestion pipeline: stored file -> text -> chunks -> embeddings -> database.

Runs in the background after an upload (see api/routes/documents.py), so the
upload request returns immediately with status "pending". The document's
status moves pending -> processing -> ready (or failed + error_message), and
the frontend polls it.
"""

import logging
import time
import uuid
from pathlib import PurePosixPath

from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.chunking import chunk_pages
from app.ingestion.extractors import OcrConfig, extract_document
from app.models import Chunk, Document, DocumentStatus
from app.retrieval.embeddings import Embedder
from app.services.storage import FileStorage
from app.utils.language import detect_language

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """A problem with the document itself; the message is shown to the user."""


def ingest_document(
    db: Session,
    document_id: uuid.UUID,
    *,
    settings: Settings,
    storage: FileStorage,
    embedder: Embedder,
) -> None:
    document = db.get(Document, document_id)
    if document is None:  # deleted before processing started
        return
    started = time.perf_counter()
    document.status = DocumentStatus.PROCESSING
    db.commit()

    try:
        data = storage.read(document.storage_path)
        extension = PurePosixPath(document.storage_path).suffix
        ocr = OcrConfig(
            settings.ocr_enabled, settings.ocr_languages, settings.ocr_dpi, settings.ocr_min_chars
        )
        extracted = extract_document(data, extension, ocr)
        pieces = chunk_pages(extracted.pages, settings.chunk_size, settings.chunk_overlap)
        if not pieces:
            raise IngestionError(
                "No readable text was found in this document "
                "(it may be a scan and OCR is unavailable)."
            )

        vectors = embedder.embed_documents([piece.text for piece in pieces])
        db.add_all(
            Chunk(
                document_id=document.id,
                chunk_index=piece.index,
                text=piece.text,
                page_start=piece.page_start,
                page_end=piece.page_end,
                char_count=piece.char_count,
                embedding=vector,
            )
            for piece, vector in zip(pieces, vectors, strict=True)
        )
        document.page_count = extracted.page_count
        document.page_numbering = extracted.page_numbering
        document.language = detect_language(extracted.full_text)
        document.warnings = extracted.warnings
        document.status = DocumentStatus.READY
        document.error_message = None
        db.commit()
        logger.info(
            "Ingested %s: %d pages, %d chunks in %.1fs",
            document.id,
            extracted.page_count,
            len(pieces),
            time.perf_counter() - started,
        )
    except Exception as exc:
        db.rollback()
        user_message = str(exc) if isinstance(exc, IngestionError) else (
            "Processing failed due to an internal error."
        )
        logger.exception("Ingestion failed for document %s", document_id)
        document = db.get(Document, document_id)
        if document is not None:
            document.status = DocumentStatus.FAILED
            document.error_message = user_message
            db.commit()


INTERRUPTED_MESSAGE = (
    "Processing was interrupted because the server restarted. "
    "Please delete this document and upload it again."
)


def fail_interrupted_ingestions(db: Session) -> int:
    """Mark documents left 'pending'/'processing' by a previous server run as failed.

    Background processing lives in the server process, so a restart (or a
    code reload in development) silently kills it. Called once at startup.
    Assumes a single server process: with several, a restarting process would
    also mark documents another process is still working on.
    """
    result = db.execute(
        update(Document)
        .where(Document.status.in_([DocumentStatus.PENDING, DocumentStatus.PROCESSING]))
        .values(status=DocumentStatus.FAILED, error_message=INTERRUPTED_MESSAGE)
    )
    db.commit()
    return result.rowcount


def run_ingestion_in_background(
    session_factory: sessionmaker[Session],
    document_id: uuid.UUID,
    settings: Settings,
    storage: FileStorage,
    embedder: Embedder,
) -> None:
    """Entry point for FastAPI BackgroundTasks: opens its own DB session.

    (The request's session is already closed by the time this runs.)
    """
    with session_factory() as db:
        ingest_document(db, document_id, settings=settings, storage=storage, embedder=embedder)
