"""Split extracted pages into overlapping, sentence-aligned chunks.

Algorithm
1. Break every page into paragraphs (blank lines) and paragraphs into sentences
   (after . ! ? or the Bangla dari । ). Each sentence remembers its page number.
   Single newlines inside a paragraph are PDF line-wraps, so they become spaces.
2. Greedily pack whole sentences into a chunk until adding the next one would
   exceed `chunk_size` characters.
3. Start the next chunk with the last few sentences of the previous one (up to
   `overlap` characters), so a fact that straddles the boundary is complete in
   at least one chunk.
4. A single sentence longer than `chunk_size` is cut at word boundaries.

Each chunk records page_start/page_end, the range of pages its sentences came from.
Sizes are in characters, not model tokens: simple and model-independent. 1,000
characters is roughly 200-400 tokens for English or Bangla with bge-m3's tokenizer,
comfortably below its 512-token limit we configure.
"""

import re
from dataclasses import dataclass

from app.ingestion.types import PageText

# Split after sentence-ending punctuation followed by whitespace. "4.2" or "e.g.x"
# have no whitespace after the dot, so they don't split.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।॥])\s+")
_PARAGRAPH_BOUNDARY = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    page_start: int
    page_end: int

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(frozen=True)
class _Sentence:
    text: str
    page: int
    new_paragraph: bool


def _split_long(text: str, limit: int) -> list[str]:
    """Cut an over-long sentence into pieces of at most `limit` chars, at spaces."""
    pieces, current = [], ""
    for word in text.split(" "):
        while len(word) > limit:  # a single "word" longer than the limit (rare)
            if current:
                pieces.append(current)
                current = ""
            pieces.append(word[:limit])
            word = word[limit:]
        candidate = f"{current} {word}" if current else word
        if len(candidate) > limit:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _sentences(pages: list[PageText], chunk_size: int) -> list[_Sentence]:
    sentences: list[_Sentence] = []
    for page in pages:
        for paragraph in _PARAGRAPH_BOUNDARY.split(page.text):
            paragraph = " ".join(paragraph.split())  # line wraps -> spaces
            first = True
            for sentence in _SENTENCE_BOUNDARY.split(paragraph):
                if not sentence:
                    continue
                for piece in _split_long(sentence, chunk_size):
                    sentences.append(_Sentence(piece, page.page_number, first))
                    first = False
    return sentences


def _join(sentences: list[_Sentence]) -> str:
    parts = []
    for i, sentence in enumerate(sentences):
        if i > 0:
            parts.append("\n" if sentence.new_paragraph else " ")
        parts.append(sentence.text)
    return "".join(parts)


def _length(sentences: list[_Sentence]) -> int:
    return len(_join(sentences))


def chunk_pages(pages: list[PageText], chunk_size: int = 1000, overlap: int = 150) -> list[TextChunk]:
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Need chunk_size > 0 and 0 <= overlap < chunk_size")

    chunks: list[TextChunk] = []
    current: list[_Sentence] = []
    # How many sentences at the start of `current` were copied from the previous chunk.
    carried = 0

    def emit() -> None:
        if len(current) > carried:  # don't emit a chunk that is only overlap
            chunks.append(
                TextChunk(
                    index=len(chunks),
                    text=_join(current),
                    page_start=min(s.page for s in current),
                    page_end=max(s.page for s in current),
                )
            )

    for sentence in _sentences(pages, chunk_size):
        if current and _length([*current, sentence]) > chunk_size:
            emit()
            # Carry trailing sentences (as many as fit in `overlap`) into the next chunk.
            tail: list[_Sentence] = []
            for previous in reversed(current):
                if _length([previous, *tail, sentence]) > chunk_size or _length(
                    [previous, *tail]
                ) > overlap:
                    break
                tail.insert(0, previous)
            current, carried = tail, len(tail)
        current.append(sentence)

    emit()
    return chunks
