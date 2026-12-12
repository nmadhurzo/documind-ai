"""Generate the small documents used by the test suite (tests/fixtures/).

Run from backend/:  python scripts/make_test_fixtures.py

The generated files are committed, so tests don't depend on fonts installed on
the machine. Re-run only if you want to change the fixtures.

bangla_broken_textlayer.pdf is deliberately "bad": it is rendered with a
macOS Bangla font whose conjunct glyphs have no Unicode mapping, reproducing
the broken text layer found in many real Bangla PDFs. It should trigger OCR.
"""

from pathlib import Path

import docx
import pymupdf
from docx.enum.text import WD_BREAK

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
BANGLA_FONT = Path("/System/Library/Fonts/KohinoorBangla.ttc")

ENGLISH_PAGES = [
    "Annual Water Report. The Riverbend treatment plant processed 4.2 million litres per day.",
    "Section 2. Chlorine levels stayed below 0.5 mg/L in every monthly sample.",
    "Section 3. A new filtration unit is planned for installation in March.",
]
BANGLA_TEXT = (
    "বাংলাদেশের রাজধানী ঢাকা। পদ্মা সেতু দেশের দীর্ঘতম সেতু। "
    "শিক্ষার্থীরা প্রতি বছর পরীক্ষায় অংশ নেয়।"
)


def make_english_pdf() -> None:
    document = pymupdf.open()
    for text in ENGLISH_PAGES:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 400), text, fontsize=12)
    document.save(FIXTURES / "english_report.pdf")


def make_scanned_pdf() -> None:
    """A PDF whose page is only a picture of text (no text layer), like a scan."""
    source = pymupdf.open()
    page = source.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 520, 400),
        "Scanned memo: the library opens at nine in the morning.",
        fontsize=16,
    )
    png = page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY).tobytes("png")
    scanned = pymupdf.open()
    scanned_page = scanned.new_page(width=page.rect.width, height=page.rect.height)
    scanned_page.insert_image(scanned_page.rect, stream=png)  # compressed PNG, not raw pixels
    scanned.save(FIXTURES / "scanned.pdf", deflate=True)


def make_bangla_pdf() -> None:
    document = pymupdf.open()
    page = document.new_page()
    css = (
        f"@font-face {{font-family: bn; src: url('{BANGLA_FONT.name}');}} "
        "body {font-family: bn; font-size: 16px;}"
    )
    page.insert_htmlbox(
        pymupdf.Rect(60, 60, 540, 400),
        f"<p>{BANGLA_TEXT}</p>",
        css=css,
        archive=pymupdf.Archive(str(BANGLA_FONT.parent)),
    )
    document.save(FIXTURES / "bangla_broken_textlayer.pdf")


def make_docx() -> None:
    document = docx.Document()
    document.add_paragraph("Page one: project overview in English.")
    document.add_paragraph("প্রথম পাতা: প্রকল্পের সারসংক্ষেপ।")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Budget"
    table.rows[0].cells[1].text = "500 BDT"
    document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    document.add_paragraph("Page two: timeline and risks.")
    document.save(FIXTURES / "sample.docx")


def make_txt() -> None:
    text = "Plain text notes.\nঢাকা একটি বড় শহর।\fSecond page after a form feed."
    (FIXTURES / "sample.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    make_english_pdf()
    make_scanned_pdf()
    make_bangla_pdf()
    make_docx()
    make_txt()
    for path in sorted(FIXTURES.iterdir()):
        print(f"{path.name:32} {path.stat().st_size:>8,} bytes")
