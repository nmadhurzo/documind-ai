"""Show what DocuMind extracts from a file, page by page.

Usage (from backend/, venv active):
    python scripts/inspect_document.py path/to/file.pdf
    python scripts/inspect_document.py path/to/file.pdf --full     # print all text
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.ingestion.extractors import OcrConfig, extract_document  # noqa: E402
from app.ingestion.validation import FileValidationError, validate_upload  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--full", action="store_true", help="print the full text of every page")
    args = parser.parse_args()

    settings = get_settings()
    data = args.path.read_bytes()
    try:
        info = validate_upload(args.path.name, data, settings.max_upload_mb * 1024 * 1024)
    except FileValidationError as exc:
        sys.exit(f"Rejected: {exc}")

    ocr = OcrConfig(
        settings.ocr_enabled, settings.ocr_languages, settings.ocr_dpi, settings.ocr_min_chars
    )
    result = extract_document(data, info.extension, ocr)

    print(f"{info.filename}  ({info.content_type}, {info.size_bytes:,} bytes)")
    print(f"pages: {result.page_count}   page numbering: {result.page_numbering}")
    for warning in result.warnings:
        print(f"WARNING: {warning}")
    for page in result.pages:
        preview = page.text if args.full else page.text[:200].replace("\n", " ")
        print(f"\n--- page {page.page_number} [{page.method}, {len(page.text)} chars]\n{preview}")


if __name__ == "__main__":
    main()
