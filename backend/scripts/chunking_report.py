"""Compare chunk size / overlap settings on a real document.

Usage (from backend/):  python scripts/chunking_report.py path/to/file.pdf

Prints, for each setting: number of chunks, average/min/max length, how many
chunks span a page break, and how much text is duplicated by overlap.
Smaller chunks = more precise retrieval but less context per chunk;
larger chunks = more context but a "blurrier" embedding.
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.ingestion.chunking import chunk_pages  # noqa: E402
from app.ingestion.extractors import OcrConfig, extract_document  # noqa: E402

SETTINGS_TO_TRY = [(500, 75), (800, 120), (1000, 150), (1500, 200), (2000, 300)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()

    s = get_settings()
    ocr = OcrConfig(s.ocr_enabled, s.ocr_languages, s.ocr_dpi, s.ocr_min_chars)
    extracted = extract_document(args.path.read_bytes(), args.path.suffix.lower(), ocr)
    source_chars = sum(len(p.text) for p in extracted.pages)
    print(f"{args.path.name}: {extracted.page_count} pages, {source_chars:,} characters\n")
    print(f"{'size':>6} {'overlap':>7} {'chunks':>6} {'avg':>6} {'min':>5} {'max':>5} {'multi-page':>10} {'dup %':>6}")

    for size, overlap in SETTINGS_TO_TRY:
        chunks = chunk_pages(extracted.pages, size, overlap)
        if not chunks:
            print("no text")
            return
        lengths = [c.char_count for c in chunks]
        spanning = sum(c.page_start != c.page_end for c in chunks)
        duplication = 100 * (sum(lengths) - source_chars) / max(source_chars, 1)
        print(
            f"{size:>6} {overlap:>7} {len(chunks):>6} {statistics.mean(lengths):>6.0f} "
            f"{min(lengths):>5} {max(lengths):>5} {spanning:>10} {duplication:>6.1f}"
        )


if __name__ == "__main__":
    main()
