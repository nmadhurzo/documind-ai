"""Plain data containers passed between ingestion steps."""

from dataclasses import dataclass, field
from typing import Literal

ExtractionMethod = Literal["text", "ocr"]
# How trustworthy page numbers are: PDFs have real pages; DOCX pages are
# estimated from page-break markers; TXT has no pages.
PageNumbering = Literal["exact", "approximate", "none"]


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based, as a human would cite it
    text: str
    method: ExtractionMethod = "text"


@dataclass
class ExtractedDocument:
    pages: list[PageText]
    page_numbering: PageNumbering
    warnings: list[str] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text)
