"""Upload, background ingestion, listing, deletion, and per-user isolation."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import get_settings

DOCS = "/api/v1/documents"


def test_upload_is_processed_into_searchable_chunks(client: TestClient, register_user, upload) -> None:
    headers = register_user()
    response = upload(headers, "english_report.pdf")

    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    # TestClient runs background tasks before returning, so processing is done now.
    document = client.get(f"{DOCS}/{response.json()['id']}", headers=headers).json()
    assert document["status"] == "ready"
    assert document["page_count"] == 3
    assert document["page_numbering"] == "exact"
    assert document["language"] == "en"
    assert document["chunk_count"] >= 1


def test_bangla_text_document_detects_language(client: TestClient, register_user, upload) -> None:
    headers = register_user()
    text = "ঢাকা বাংলাদেশের রাজধানী। পদ্মা সেতু দেশের দীর্ঘতম সেতু।".encode()
    document_id = upload(headers, "bangla.txt", text).json()["id"]

    assert client.get(f"{DOCS}/{document_id}", headers=headers).json()["language"] == "bn"


def test_rejects_unsupported_and_fake_files(register_user, upload) -> None:
    headers = register_user()

    exe = upload(headers, "tool.exe", b"MZ\x90\x00")
    fake_pdf = upload(headers, "report.pdf", b"this is not a pdf at all")

    assert exe.status_code == fake_pdf.status_code == 415
    assert exe.json()["error"]["code"] == "unsupported_file"


def test_rejects_oversized_upload(register_user, upload, monkeypatch) -> None:
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()
    headers = register_user()

    response = upload(headers, "big.txt", b"a" * (1024 * 1024 + 10))

    assert response.status_code == 413


def test_duplicate_upload_is_rejected(register_user, upload) -> None:
    headers = register_user()
    upload(headers, "sample.txt")

    same_bytes = (Path(__file__).parent / "fixtures" / "sample.txt").read_bytes()
    response = upload(headers, "renamed.txt", same_bytes)

    assert response.status_code == 409
    assert "sample.txt" in response.json()["error"]["message"]


def test_concurrent_duplicate_upload_is_409_and_leaves_no_file(
    register_user, upload, db_session, storage, monkeypatch
) -> None:
    """Two simultaneous uploads of one file can both pass the duplicate check;
    the database's unique constraint must then give a clean 409, not a 500,
    and the second copy must not stay on disk."""
    headers = register_user()
    data = (Path(__file__).parent / "fixtures" / "sample.txt").read_bytes()
    assert upload(headers, "first.txt", data).status_code == 202

    # Simulate the race: the second request's duplicate check sees nothing.
    monkeypatch.setattr(db_session, "scalar", lambda *args, **kwargs: None)
    response = upload(headers, "second.txt", data)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"
    stored = [p for p in storage.root.rglob("*") if p.is_file()]
    assert len(stored) == 1  # only the first upload's file


def test_document_without_text_is_marked_failed(client: TestClient, register_user, upload, monkeypatch) -> None:
    monkeypatch.setenv("OCR_ENABLED", "false")  # a scan can't be read without OCR
    get_settings.cache_clear()
    headers = register_user()

    document_id = upload(headers, "scanned.pdf").json()["id"]
    document = client.get(f"{DOCS}/{document_id}", headers=headers).json()

    assert document["status"] == "failed"
    assert "No readable text" in document["error_message"]


def test_users_only_see_their_own_documents(client: TestClient, register_user, upload) -> None:
    alice = register_user("alice@example.com")
    bob = register_user("bob@example.com")
    alice_doc = upload(alice, "sample.txt").json()["id"]

    assert [d["id"] for d in client.get(DOCS, headers=alice).json()] == [alice_doc]
    assert client.get(DOCS, headers=bob).json() == []
    # Bob gets 404 (not 403): he can't even learn that the document exists.
    assert client.get(f"{DOCS}/{alice_doc}", headers=bob).status_code == 404
    assert client.delete(f"{DOCS}/{alice_doc}", headers=bob).status_code == 404
    assert client.get(f"{DOCS}/{alice_doc}", headers=alice).status_code == 200


def test_same_file_can_be_uploaded_by_two_users(register_user, upload) -> None:
    assert upload(register_user("a@example.com"), "sample.txt").status_code == 202
    assert upload(register_user("b@example.com"), "sample.txt").status_code == 202


def test_delete_removes_document_chunks_and_file(client: TestClient, register_user, upload, storage) -> None:
    headers = register_user()
    document_id = upload(headers, "sample.txt").json()["id"]
    stored_files = list(storage.root.rglob("*.txt"))
    assert len(stored_files) == 1

    assert client.delete(f"{DOCS}/{document_id}", headers=headers).status_code == 204
    assert client.get(f"{DOCS}/{document_id}", headers=headers).status_code == 404
    assert not stored_files[0].exists()


def test_stored_file_path_ignores_user_filename(register_user, upload, storage) -> None:
    headers = register_user()
    upload(headers, "../../../etc/evil.txt", b"harmless text content here.")

    stored = list(storage.root.rglob("*"))
    assert all(storage.root in path.parents for path in stored)
    assert not any("evil" in path.name for path in stored)


def test_documents_interrupted_by_a_restart_are_marked_failed(client: TestClient, register_user, upload, db_session) -> None:
    """A server restart kills background processing; those documents must not
    stay 'processing' forever (the UI would poll them endlessly)."""
    from app.models import Document, DocumentStatus
    from app.services.ingestion import fail_interrupted_ingestions

    headers = register_user()
    upload(headers, "sample.txt")
    document = db_session.query(Document).one()
    document.status = DocumentStatus.PROCESSING  # as if the server died mid-way
    db_session.commit()

    assert fail_interrupted_ingestions(db_session) == 1
    body = client.get(f"/api/v1/documents/{document.id}", headers=headers).json()
    assert body["status"] == "failed"
    assert "interrupted" in body["error_message"]
    assert fail_interrupted_ingestions(db_session) == 0  # ready/failed documents are untouched
