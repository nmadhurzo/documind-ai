"""Database tests: connectivity, pgvector, migrations, and the rules our schema enforces.

Every test runs inside a transaction that is rolled back afterwards (see conftest.py).
"""

import uuid

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models import Chunk, Document, DocumentStatus, User


# ---------- helpers ----------


def make_user(session: Session, email: str = "reader@example.com") -> User:
    user = User(email=email, hashed_password="not-a-real-hash")
    session.add(user)
    session.flush()  # send the INSERT now (still inside the transaction)
    return user


def make_document(session: Session, owner: User, sha256: str = "a" * 64) -> Document:
    document = Document(
        owner=owner,
        filename="report.pdf",
        content_type="application/pdf",
        size_bytes=1024,
        sha256=sha256,
    )
    session.add(document)
    session.flush()
    return document


# ---------- connectivity & extensions ----------


def test_database_connection(db_session: Session) -> None:
    assert db_session.execute(text("SELECT 1")).scalar_one() == 1


def test_connected_to_test_database(db_session: Session) -> None:
    assert db_session.execute(text("SELECT current_database()")).scalar_one().endswith("_test")


def test_pgvector_is_enabled_and_computes_distances(db_session: Session) -> None:
    version = db_session.execute(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).scalar_one_or_none()
    assert version is not None, "pgvector extension is not installed in the test database"

    # <=> is cosine distance: 0 = same direction, 1 = unrelated (90°), 2 = opposite.
    same = db_session.execute(text("SELECT '[1,2,3]'::vector <=> '[2,4,6]'::vector")).scalar_one()
    orthogonal = db_session.execute(text("SELECT '[1,0]'::vector <=> '[0,1]'::vector")).scalar_one()
    assert same == pytest.approx(0.0, abs=1e-6)
    assert orthogonal == pytest.approx(1.0, abs=1e-6)


def test_migrations_match_models(db_session: Session) -> None:
    """Fails if someone changes a model but forgets to write a migration."""
    context = MigrationContext.configure(db_session.connection())
    differences = compare_metadata(context, Base.metadata)
    assert differences == []


# ---------- creating rows ----------


def test_create_user_document_and_chunk(db_session: Session) -> None:
    user = make_user(db_session)
    document = make_document(db_session, owner=user)
    chunk = Chunk(
        document=document, chunk_index=0, text="Hello", page_start=1, page_end=1, char_count=5
    )
    db_session.add(chunk)
    db_session.flush()
    db_session.refresh(document)  # reload to see database-side defaults

    assert isinstance(user.id, uuid.UUID)
    assert document.status == DocumentStatus.PENDING  # server default
    assert document.created_at is not None
    assert document.owner.email == "reader@example.com"
    assert [c.text for c in document.chunks] == ["Hello"]


# ---------- rules the database enforces ----------


def test_deleting_user_deletes_their_documents_and_chunks(db_session: Session) -> None:
    user = make_user(db_session)
    document = make_document(db_session, owner=user)
    db_session.add(
        Chunk(document=document, chunk_index=0, text="x", page_start=1, page_end=1, char_count=1)
    )
    db_session.flush()

    db_session.delete(user)
    db_session.flush()

    assert db_session.scalar(select(func.count()).select_from(Document)) == 0
    assert db_session.scalar(select(func.count()).select_from(Chunk)) == 0


def test_duplicate_email_is_rejected(db_session: Session) -> None:
    make_user(db_session, email="same@example.com")

    with pytest.raises(IntegrityError):
        make_user(db_session, email="same@example.com")


def test_uppercase_email_is_rejected(db_session: Session) -> None:
    with pytest.raises(IntegrityError, match="ck_users_email_lowercase"):
        make_user(db_session, email="Reader@Example.com")


def test_same_user_cannot_upload_same_file_twice(db_session: Session) -> None:
    user = make_user(db_session)
    make_document(db_session, owner=user, sha256="b" * 64)

    with pytest.raises(IntegrityError, match="uq_documents_owner_id_sha256"):
        make_document(db_session, owner=user, sha256="b" * 64)


def test_different_users_can_upload_same_file(db_session: Session) -> None:
    alice = make_user(db_session, email="alice@example.com")
    bob = make_user(db_session, email="bob@example.com")

    make_document(db_session, owner=alice, sha256="c" * 64)
    make_document(db_session, owner=bob, sha256="c" * 64)  # no error

    assert db_session.scalar(select(func.count()).select_from(Document)) == 2


def test_invalid_document_status_is_rejected(db_session: Session) -> None:
    user = make_user(db_session)
    document = make_document(db_session, owner=user)

    with pytest.raises(IntegrityError, match="ck_documents_document_status"):
        db_session.execute(
            text("UPDATE documents SET status = 'banana' WHERE id = :id"), {"id": document.id}
        )


def test_invalid_page_range_is_rejected(db_session: Session) -> None:
    document = make_document(db_session, owner=make_user(db_session))
    db_session.add(
        Chunk(document=document, chunk_index=0, text="x", page_start=5, page_end=3, char_count=1)
    )

    with pytest.raises(IntegrityError, match="ck_chunks_page_range_valid"):
        db_session.flush()
