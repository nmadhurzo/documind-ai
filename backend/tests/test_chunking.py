import pytest

from app.ingestion.chunking import chunk_pages
from app.ingestion.types import PageText


def sentences(prefix: str, count: int) -> str:
    return " ".join(f"{prefix} sentence number {i} has some words." for i in range(count))


def test_short_document_is_one_chunk() -> None:
    chunks = chunk_pages([PageText(1, "One sentence. Two sentences.")], chunk_size=1000)

    assert len(chunks) == 1
    assert chunks[0].text == "One sentence. Two sentences."
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 1)


def test_chunks_respect_size_limit_and_are_numbered() -> None:
    chunks = chunk_pages([PageText(1, sentences("English", 60))], chunk_size=300, overlap=60)

    assert len(chunks) > 5
    assert all(c.char_count <= 300 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_never_cut_a_sentence() -> None:
    chunks = chunk_pages([PageText(1, sentences("English", 40))], chunk_size=300, overlap=60)

    for chunk in chunks:
        assert chunk.text.startswith("English sentence number")
        assert chunk.text.endswith("words.")


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_pages([PageText(1, sentences("English", 40))], chunk_size=300, overlap=100)

    for previous, current in zip(chunks, chunks[1:]):
        first_sentence = current.text.split(". ")[0] + "."
        last_sentence = previous.text.rsplit(". ", 1)[-1]
        # The next chunk begins with sentences taken from the end of the previous one...
        assert first_sentence in previous.text
        assert last_sentence in current.text
        # ...and the repeated part stays within the overlap budget.
        repeated = previous.text[previous.text.index(first_sentence) :]
        assert len(repeated) <= 100


def test_zero_overlap_means_no_repeated_sentences() -> None:
    text = sentences("English", 40)
    chunks = chunk_pages([PageText(1, text)], chunk_size=300, overlap=0)

    assert " ".join(c.text for c in chunks) == text


def test_page_ranges_follow_their_sentences() -> None:
    pages = [PageText(1, sentences("Alpha", 3)), PageText(2, sentences("Beta", 3))]
    chunks = chunk_pages(pages, chunk_size=10_000)

    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)

    small = chunk_pages(pages, chunk_size=120, overlap=0)
    assert all(c.page_start == c.page_end == 1 for c in small if "Alpha" in c.text)
    assert all(c.page_start == c.page_end == 2 for c in small if "Beta" in c.text)


def test_bangla_sentences_split_at_dari() -> None:
    expected = ["ঢাকা বাংলাদেশের রাজধানী।", "পদ্মা একটি বড় নদী।", "সুন্দরবন একটি বন।"]
    # Room for the longest single sentence, but never for two together.
    chunk_size = max(len(s) for s in expected) + 1
    chunks = chunk_pages([PageText(1, " ".join(expected))], chunk_size=chunk_size, overlap=0)

    assert [c.text for c in chunks] == expected


def test_decimal_numbers_do_not_split_sentences() -> None:
    chunks = chunk_pages([PageText(1, "Output was 4.2 million litres. Next.")], chunk_size=30, overlap=0)

    assert chunks[0].text == "Output was 4.2 million litres."


def test_pdf_line_wraps_become_spaces_and_paragraphs_are_kept() -> None:
    text = "First line\ncontinues here.\n\nNew paragraph."
    chunk = chunk_pages([PageText(1, text)])[0]

    assert chunk.text == "First line continues here.\nNew paragraph."


def test_overlong_sentence_is_split_at_word_boundaries() -> None:
    long_sentence = " ".join(["word"] * 100)  # 499 chars, no punctuation
    chunks = chunk_pages([PageText(1, long_sentence)], chunk_size=100, overlap=0)

    assert all(c.char_count <= 100 for c in chunks)
    assert " ".join(c.text for c in chunks) == long_sentence


def test_empty_pages_produce_no_chunks() -> None:
    assert chunk_pages([PageText(1, ""), PageText(2, "   ")]) == []


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "x")], chunk_size=100, overlap=100)
