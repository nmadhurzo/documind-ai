"""Text extraction for PDF, DOCX and TXT, preserving page numbers.

PDF  -> one PageText per real page. A page is OCR'd with Tesseract when
        (a) it has almost no extractable text (a scanned image), or
        (b) it uses a legacy Bangla font such as SutonnyMJ. Those fonts map Bangla
            glyphs onto Latin code points, so normal extraction returns gibberish
            like "Avgvi" instead of "আমার", or
        (c) its Bangla text layer is broken: many Unicode Bangla PDFs map conjunct
            glyphs to nothing useful, so extraction returns "দ ে শ" for "দেশ" and
            symbols like "ǳ" for conjuncts (see bangla_text_looks_broken).
        In all cases the page *looks* right, so the only reliable fix is to read
        the rendered page visually (OCR).
DOCX -> Word files have no fixed pages (layout depends on the printer/screen).
        We estimate page numbers from page-break markers Word saves in the file.
TXT  -> a single "page" (or several if the file contains form-feed characters).
"""

import io
import logging
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import pymupdf
from docx import Document as load_docx
from lxml import etree

from app.ingestion.cleaning import clean_text
from app.ingestion.types import ExtractedDocument, PageText
from app.ingestion.validation import detect_text_encoding

if TYPE_CHECKING:
    from app.core.config import Settings

logger = logging.getLogger(__name__)

# Font names of legacy (ANSI/Bijoy-encoded) Bangla fonts. "OMJ" fonts are the
# Unicode-compliant successors, so they are excluded.
_LEGACY_BANGLA_FONT = re.compile(r"(?<!o)mj\b|bijoy|boishakhi", re.IGNORECASE)

# Bangla vowel signs / virama / nukta etc. They must directly follow a consonant.
_BANGLA_SIGNS = "ঁ-ঃ়া-ৄেৈো-্ৗৢৣ"
_BANGLA_CHAR = re.compile(r"[ঀ-৿]")
# A sign at the start of text or after whitespace/punctuation = it lost its consonant.
_ORPHAN_SIGN = re.compile(rf"(?:^|[\s।॥.,;:!?])[{_BANGLA_SIGNS}]")
# Latin-1/Latin-Extended letters, symbols or Private Use chars glued to Bangla letters:
# typical of fonts whose conjunct glyphs have no proper Unicode mapping.
_GARBAGE_NEXT_TO_BANGLA = re.compile(
    r"[ঀ-৿][@À-ɏʰ-˿-]"
    r"|[@À-ɏʰ-˿-][ঀ-৿]"
)


def bangla_text_looks_broken(text: str, threshold: float = 0.02) -> bool:
    """Heuristic: does this Bangla text come from a broken PDF text layer?

    Healthy Unicode Bangla has (almost) no orphaned vowel signs and no foreign
    symbols fused into words. We flag a page when such defects exceed `threshold`
    of its Bangla characters (2% by default, i.e. ~1 defect per 50 letters).
    """
    bangla_chars = len(_BANGLA_CHAR.findall(text))
    if bangla_chars < 20:
        return False
    defects = len(_ORPHAN_SIGN.findall(text)) + len(_GARBAGE_NEXT_TO_BANGLA.findall(text))
    return defects / bangla_chars > threshold

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class OcrConfig:
    def __init__(
        self,
        enabled: bool,
        languages: str,
        dpi: int,
        min_chars: int,
        tessdata_dir: Path | None = None,
    ) -> None:
        self.enabled = enabled
        self.languages = languages
        self.dpi = dpi
        self.min_chars = min_chars
        # Folder with the *.traineddata language files; None = Tesseract's default.
        self.tessdata_dir = tessdata_dir

    @classmethod
    def from_settings(cls, settings: "Settings") -> "OcrConfig":
        return cls(
            settings.ocr_enabled,
            settings.ocr_languages,
            settings.ocr_dpi,
            settings.ocr_min_chars,
            settings.ocr_tessdata_dir,
        )


def missing_ocr_languages(config: OcrConfig) -> list[str]:
    """Languages in config.languages that Tesseract can't find (empty = all fine)."""
    command = tesseract_command()
    if not config.enabled or command is None:
        return []
    args = [command, "--list-langs"]
    if config.tessdata_dir is not None:
        args += ["--tessdata-dir", str(config.tessdata_dir)]
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    available = set(result.stdout.split()[1:]) if result.returncode == 0 else set()  # line 1 is a header
    return [lang for lang in config.languages.split("+") if lang not in available]


@lru_cache
def tesseract_command() -> str | None:
    """Path of the `tesseract` program, or None if it isn't installed."""
    return shutil.which("tesseract")


# ---------------------------------------------------------------- PDF


def page_uses_legacy_bangla_font(page: pymupdf.Page) -> bool:
    for font in page.get_fonts():
        name = font[3].split("+")[-1]  # drop subset prefix like "ABCDEF+SutonnyMJ"
        if _LEGACY_BANGLA_FONT.search(name):
            return True
    return False


def _run_tesseract(image: bytes, languages: str, command: str, tessdata_dir: Path | None) -> str:
    args = [command, "stdin", "stdout", "-l", languages, "--psm", "3"]
    if tessdata_dir is not None:
        args += ["--tessdata-dir", str(tessdata_dir)]
    result = subprocess.run(
        args,
        input=image,
        capture_output=True,
        timeout=120,
        check=True,
    )
    return result.stdout.decode("utf-8", errors="replace")


def _bangla_letter_share(text: str) -> float:
    bangla = sum("\u0980" <= ch <= "\u09ff" for ch in text)
    latin = sum(ch.isascii() and ch.isalpha() for ch in text)
    return bangla / (bangla + latin) if bangla + latin else 0.0


# A page whose first OCR pass is at least this Bangla gets a Bangla-only pass.
BANGLA_PAGE_SHARE = 0.85


def _ocr_page(page: pymupdf.Page, config: OcrConfig, command: str) -> str:
    """Render the page to a grayscale PNG and let the tesseract CLI read it.

    We call the CLI rather than PyMuPDF's built-in OCR text page because the
    latter drops the spaces between Bangla words.

    With "ben+eng", Tesseract sometimes reads a Bangla word or Bangla digits
    with the English model (বন্ধ -> "Is", ১০০ -> "soo"). So when the first pass
    shows the page is almost all Bangla, we OCR it again with Bangla only and
    keep that result. Mixed or English pages keep the combined result.
    """
    image = page.get_pixmap(dpi=config.dpi, colorspace=pymupdf.csGRAY).tobytes("png")
    text = _run_tesseract(image, config.languages, command, config.tessdata_dir)
    languages = config.languages.split("+")
    if "ben" in languages and len(languages) > 1 and _bangla_letter_share(text) >= BANGLA_PAGE_SHARE:
        text = _run_tesseract(image, "ben", command, config.tessdata_dir)
    return text


def extract_pdf(data: bytes, ocr: OcrConfig) -> ExtractedDocument:
    pages: list[PageText] = []
    warnings: list[str] = []
    tesseract = tesseract_command() if ocr.enabled else None
    ocr_unavailable_pages: list[int] = []

    with pymupdf.open(stream=data, filetype="pdf") as document:
        for index, page in enumerate(document, start=1):
            text = clean_text(page.get_text("text", sort=True))
            broken = page_uses_legacy_bangla_font(page) or bangla_text_looks_broken(text)
            looks_scanned = len(text) < ocr.min_chars

            if not (broken or looks_scanned):
                pages.append(PageText(index, text, "text"))
                continue

            if tesseract is None:
                ocr_unavailable_pages.append(index)
                # Broken text is gibberish; better to store nothing than garbage.
                pages.append(PageText(index, "" if broken else text, "text"))
                continue

            reason = "broken Bangla text layer" if broken else "little or no text layer"
            logger.info("OCR on page %d (%s)", index, reason)
            try:
                ocr_text = clean_text(_ocr_page(page, ocr, tesseract))
            except (subprocess.SubprocessError, OSError) as exc:
                logger.warning("OCR failed on page %d: %s", index, exc)
                warnings.append(f"OCR failed on page {index}.")
                ocr_text = "" if broken else text
            pages.append(PageText(index, ocr_text, "ocr"))

    if ocr_unavailable_pages:
        warnings.append(
            "Some pages look scanned or use a legacy Bangla font, but OCR is unavailable: "
            f"pages {ocr_unavailable_pages}."
        )
    return ExtractedDocument(pages=pages, page_numbering="exact", warnings=warnings)


# ---------------------------------------------------------------- DOCX


def extract_docx(data: bytes) -> ExtractedDocument:
    """Walk the Word XML in reading order, splitting pages at page-break markers.

    Word writes <w:br w:type="page"/> for manual page breaks and
    <w:lastRenderedPageBreak/> where pages broke the last time the file was
    displayed. Both can appear at the same spot, so a break only starts a new
    page once the current page already has text (no empty phantom pages).
    """
    body = load_docx(io.BytesIO(data)).element.body
    pages_text: list[list[str]] = [[]]
    break_pending = False

    def write(fragment: str) -> None:
        nonlocal break_pending
        if break_pending and "".join(pages_text[-1]).strip():
            pages_text.append([])
        break_pending = False
        pages_text[-1].append(fragment)

    for event, element in etree.iterwalk(body, events=("start", "end")):
        tag = element.tag
        if event == "start":
            if tag == f"{_W}t" and element.text:
                write(element.text)
            elif tag == f"{_W}tab":
                write("\t")
            elif tag == f"{_W}lastRenderedPageBreak" or (
                tag == f"{_W}br" and element.get(f"{_W}type") == "page"
            ):
                break_pending = True
            elif tag == f"{_W}br":
                write("\n")
        elif tag in (f"{_W}p", f"{_W}tr"):
            pages_text[-1].append("\n")
        elif tag == f"{_W}tc":
            pages_text[-1].append("\t")

    pages = [
        PageText(number, clean_text("".join(parts)), "text")
        for number, parts in enumerate(pages_text, start=1)
    ]
    numbering = "approximate" if len(pages) > 1 else "none"
    return ExtractedDocument(pages=pages, page_numbering=numbering)


# ---------------------------------------------------------------- TXT


def extract_txt(data: bytes) -> ExtractedDocument:
    text = data.decode(detect_text_encoding(data))
    parts = text.split("\f")  # form feed = explicit page break in plain text
    pages = [PageText(i, clean_text(part), "text") for i, part in enumerate(parts, start=1)]
    return ExtractedDocument(
        pages=pages, page_numbering="exact" if len(pages) > 1 else "none"
    )


# ---------------------------------------------------------------- entry point


def extract_document(data: bytes, extension: str, ocr: OcrConfig) -> ExtractedDocument:
    """Extract text from a *validated* upload (see validation.validate_upload)."""
    if extension == ".pdf":
        result = extract_pdf(data, ocr)
    elif extension == ".docx":
        result = extract_docx(data)
    elif extension == ".txt":
        result = extract_txt(data)
    else:
        raise ValueError(f"No extractor for {extension!r}")

    if not result.full_text.strip():
        result.warnings.append("No text could be extracted from this document.")
    return result
