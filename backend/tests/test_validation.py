import io
import zipfile
from pathlib import Path

import pytest

from app.ingestion.validation import FileValidationError, sanitize_filename, validate_upload

FIXTURES = Path(__file__).parent / "fixtures"
MB = 1024 * 1024


def test_accepts_real_pdf_docx_and_txt() -> None:
    for name, content_type in [
        ("english_report.pdf", "application/pdf"),
        ("sample.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("sample.txt", "text/plain"),
    ]:
        result = validate_upload(name, (FIXTURES / name).read_bytes(), max_bytes=20 * MB)
        assert result.content_type == content_type
        assert len(result.sha256) == 64


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(FileValidationError, match="Unsupported file type"):
        validate_upload("virus.exe", b"MZ...", max_bytes=MB)


def test_rejects_empty_file() -> None:
    with pytest.raises(FileValidationError, match="empty"):
        validate_upload("empty.txt", b"", max_bytes=MB)


def test_rejects_file_over_size_limit() -> None:
    with pytest.raises(FileValidationError, match="too large"):
        validate_upload("big.txt", b"a" * (MB + 1), max_bytes=MB)


def test_rejects_fake_pdf_with_wrong_content() -> None:
    """A renamed executable must not pass just because it ends in .pdf."""
    with pytest.raises(FileValidationError, match="does not look like a PDF"):
        validate_upload("report.pdf", b"MZ\x90\x00 this is really an exe", max_bytes=MB)


def test_rejects_corrupt_pdf() -> None:
    with pytest.raises(FileValidationError, match="damaged"):
        validate_upload("broken.pdf", b"%PDF-1.7\n garbage garbage", max_bytes=MB)


def test_rejects_zip_that_is_not_a_word_document() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("hello.txt", "not word")
    with pytest.raises(FileValidationError, match="Word"):
        validate_upload("fake.docx", buffer.getvalue(), max_bytes=MB)


def test_rejects_docx_zip_bomb() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "<x/>")
        archive.writestr("word/bomb.xml", b"0" * (210 * MB))  # compresses to ~200 KB
    with pytest.raises(FileValidationError, match="too large once decompressed"):
        validate_upload("bomb.docx", buffer.getvalue(), max_bytes=20 * MB)


def test_rejects_binary_disguised_as_txt() -> None:
    with pytest.raises(FileValidationError, match="binary"):
        validate_upload("notes.txt", b"abc\x00\x01\x02", max_bytes=MB)


def test_rejects_non_utf8_txt() -> None:
    with pytest.raises(FileValidationError, match="UTF-8"):
        validate_upload("latin1.txt", "café".encode("latin-1"), max_bytes=MB)


def test_accepts_utf16_txt_with_bom() -> None:
    data = "ঢাকা".encode("utf-16")  # includes a byte-order mark
    assert validate_upload("bn.txt", data, max_bytes=MB).extension == ".txt"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\report.pdf", "report.pdf"),
        ("প্রতিবেদন.pdf", "প্রতিবেদন.pdf"),  # Bangla names are kept
        ("bad\x00name\x07.txt", "badname.txt"),
        (".hidden.txt", "hidden.txt"),
        ("", "document"),
    ],
)
def test_sanitize_filename(raw: str, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_pdf_with_too_many_pages_is_rejected() -> None:
    """Each scanned page may need seconds of OCR; cap the page count."""
    data = (FIXTURES / "english_report.pdf").read_bytes()  # 3 pages
    assert validate_upload("report.pdf", data, max_bytes=20 * MB, max_pdf_pages=3).extension == ".pdf"
    with pytest.raises(FileValidationError, match="at most 2 pages"):
        validate_upload("report.pdf", data, max_bytes=20 * MB, max_pdf_pages=2)
