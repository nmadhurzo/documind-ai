from pathlib import Path

import pytest

from app.ingestion import extractors
from app.core.config import get_settings
from app.ingestion.extractors import OcrConfig, bangla_text_looks_broken, extract_document

FIXTURES = Path(__file__).parent / "fixtures"
# Use the tessdata folder configured in .env (if any), like the app does.
_TESSDATA = get_settings().ocr_tessdata_dir
OCR_ON = OcrConfig(enabled=True, languages="ben+eng", dpi=300, min_chars=25, tessdata_dir=_TESSDATA)
OCR_OFF = OcrConfig(enabled=False, languages="ben+eng", dpi=300, min_chars=25, tessdata_dir=_TESSDATA)
needs_tesseract = pytest.mark.skipif(
    extractors.tesseract_command() is None, reason="Tesseract is not installed"
)


def extract(name: str, ocr: OcrConfig = OCR_ON):
    path = FIXTURES / name
    return extract_document(path.read_bytes(), path.suffix, ocr)


def test_pdf_keeps_text_on_its_own_page() -> None:
    result = extract("english_report.pdf")

    assert result.page_numbering == "exact"
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert "4.2 million litres" in result.pages[0].text
    assert "Chlorine" in result.pages[1].text
    assert "filtration" in result.pages[2].text
    assert all(p.method == "text" for p in result.pages)


@needs_tesseract
def test_scanned_pdf_is_read_with_ocr() -> None:
    page = extract("scanned.pdf").pages[0]

    assert page.method == "ocr"
    assert "library opens at nine" in page.text


@needs_tesseract
def test_broken_bangla_text_layer_is_replaced_by_ocr() -> None:
    page = extract("bangla_broken_textlayer.pdf").pages[0]

    assert page.method == "ocr"
    for word in ["রাজধানী", "ঢাকা", "পদ্মা", "দীর্ঘতম", "পরীক্ষায়"]:  # conjunct-heavy words
        assert word in page.text
    assert "দেশের" in page.text  # vowel signs attached again
    assert not bangla_text_looks_broken(page.text)


def test_without_ocr_broken_bangla_is_dropped_with_a_warning() -> None:
    result = extract("bangla_broken_textlayer.pdf", OCR_OFF)

    assert result.pages[0].text == ""  # no garbage stored
    assert any("OCR is unavailable" in w for w in result.warnings)


def test_broken_bangla_detector() -> None:
    healthy = "বাংলাদেশের রাজধানী ঢাকা। পদ্মা সেতু দেশের দীর্ঘতম সেতু। শিক্ষার্থীরা পরীক্ষা দেয়।"
    broken = "বাংলাদ ে শ ের রাজধানী ঢাকা। পăা স ǳ তǮ দ ǳ শ ের দীjঘতম স ǳ তǮ । শ ি@াী থǺ"
    assert not bangla_text_looks_broken(healthy)
    assert bangla_text_looks_broken(broken)
    assert not bangla_text_looks_broken("Plain English text with no Bangla at all, long enough.")


def test_docx_pages_split_at_page_breaks() -> None:
    result = extract("sample.docx")

    assert result.page_numbering == "approximate"
    assert len(result.pages) == 2
    assert "প্রকল্পের সারসংক্ষেপ" in result.pages[0].text
    assert "Budget" in result.pages[0].text and "500 BDT" in result.pages[0].text  # table
    assert "timeline and risks" in result.pages[1].text


def test_txt_form_feed_creates_pages() -> None:
    result = extract("sample.txt")

    assert [p.text for p in result.pages] == [
        "Plain text notes.\nঢাকা একটি বড় শহর।",
        "Second page after a form feed.",
    ]


def test_empty_text_produces_warning() -> None:
    result = extract_document(b"   \n  ", ".txt", OCR_ON)

    assert "No text could be extracted from this document." in result.warnings


def test_bangla_letter_share() -> None:
    from app.ingestion.extractors import _bangla_letter_share

    assert _bangla_letter_share("শুক্রবার বন্ধ থাকে") == 1.0
    assert _bangla_letter_share("Library closed") == 0.0
    assert 0.3 < _bangla_letter_share("লাইব্রেরি library") < 0.7
    assert _bangla_letter_share("১২৩ 456") == 1.0  # Bangla digits are Bangla script; ASCII digits are ignored


def test_missing_ocr_languages_are_reported(tmp_path) -> None:
    from app.ingestion.extractors import missing_ocr_languages, tesseract_command

    if tesseract_command() is None:
        pytest.skip("tesseract not installed")
    assert missing_ocr_languages(OCR_ON) == []  # the configured setup has ben + eng
    empty = OcrConfig(enabled=True, languages="ben+eng", dpi=300, min_chars=25, tessdata_dir=tmp_path)
    assert missing_ocr_languages(empty) == ["ben", "eng"]
    assert missing_ocr_languages(OCR_OFF) == []  # OCR disabled: nothing to check
