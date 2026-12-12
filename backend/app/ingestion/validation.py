"""Upload validation: never trust the filename or the browser's content type.

Checks, in order:
1. Extension is one we support (.pdf, .docx, .txt).
2. File is not empty and not larger than the configured limit.
3. The *content* really is that type ("magic bytes" + a real parse), so a
   renamed .exe can't sneak in as report.pdf.
4. Format-specific safety: encrypted PDFs, zip bombs disguised as DOCX,
   binary data disguised as TXT.
"""

import hashlib
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

import pymupdf

ALLOWED_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}

# A DOCX is a zip archive. Refuse archives that would expand to more than this
# (a "zip bomb" is a tiny file that decompresses to gigabytes).
MAX_DOCX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024


class FileValidationError(ValueError):
    """Raised when an uploaded file is rejected. The message is safe to show users."""


@dataclass(frozen=True)
class ValidatedFile:
    filename: str  # sanitized, for display only (never used as a storage path)
    extension: str
    content_type: str
    size_bytes: int
    sha256: str


def sanitize_filename(raw_name: str) -> str:
    """Keep a human-readable display name; strip paths and control characters.

    Bangla and other non-Latin names are kept: they are valid and users expect them.
    """
    # Strip any directory part, whether written with / or \ ("../../etc/passwd").
    name = PureWindowsPath(PurePosixPath(raw_name).name).name
    name = unicodedata.normalize("NFC", name)
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C")  # control chars
    name = re.sub(r"\s+", " ", name).strip().lstrip(".")
    if len(name) > 255:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: 255 - len(ext) - 1] + dot + ext) if dot else name[:255]
    return name or "document"


def detect_text_encoding(data: bytes) -> str:
    """Return the codec for a TXT upload, or raise if it isn't text we can read."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        codec = "utf-16"
    else:
        codec = "utf-8-sig"  # utf-8, ignoring an optional BOM
        if b"\x00" in data:
            raise FileValidationError("This .txt file contains binary data, not text.")
    try:
        data.decode(codec)
    except UnicodeDecodeError as exc:
        raise FileValidationError(
            "This .txt file is not valid UTF-8 text. Please save it as UTF-8 and try again."
        ) from exc
    return codec


def _validate_pdf(data: bytes, max_pages: int) -> None:
    # The PDF spec allows a little junk before the header, so look in the first 1 KB.
    if b"%PDF-" not in data[:1024]:
        raise FileValidationError("This file does not look like a PDF.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise FileValidationError("Password-protected PDFs are not supported.")
            if document.page_count == 0:
                raise FileValidationError("This PDF has no pages.")
            if document.page_count > max_pages:
                raise FileValidationError(
                    f"This PDF has {document.page_count} pages; at most {max_pages} pages are supported."
                )
    except FileValidationError:
        raise
    except Exception as exc:  # PyMuPDF raises various errors for corrupt files
        raise FileValidationError("This PDF is damaged and could not be opened.") from exc


def _validate_docx(data: bytes) -> None:
    buffer = io.BytesIO(data)
    if not zipfile.is_zipfile(buffer):
        raise FileValidationError("This file does not look like a Word (.docx) document.")
    try:
        with zipfile.ZipFile(buffer) as archive:
            names = set(archive.namelist())
            if "word/document.xml" not in names:
                raise FileValidationError("This file does not look like a Word (.docx) document.")
            uncompressed = sum(info.file_size for info in archive.infolist())
            if uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise FileValidationError("This Word document is too large once decompressed.")
    except zipfile.BadZipFile as exc:
        raise FileValidationError("This Word document is damaged.") from exc


def validate_upload(
    raw_filename: str, data: bytes, max_bytes: int, max_pdf_pages: int = 500
) -> ValidatedFile:
    filename = sanitize_filename(raw_filename or "")
    extension = PurePosixPath(filename).suffix.lower()
    if extension not in ALLOWED_TYPES:
        allowed = ", ".join(sorted(ALLOWED_TYPES))
        raise FileValidationError(f"Unsupported file type. Allowed types: {allowed}.")
    if not data:
        raise FileValidationError("The file is empty.")
    if len(data) > max_bytes:
        raise FileValidationError(
            f"The file is too large. Maximum size is {max_bytes // (1024 * 1024)} MB."
        )

    if extension == ".pdf":
        _validate_pdf(data, max_pdf_pages)
    elif extension == ".docx":
        _validate_docx(data)
    else:
        detect_text_encoding(data)

    return ValidatedFile(
        filename=filename,
        extension=extension,
        content_type=ALLOWED_TYPES[extension],
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )
