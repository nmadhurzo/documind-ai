import unicodedata

from app.ingestion.cleaning import clean_text


def test_normalizes_bangla_to_nfc() -> None:
    decomposed = "য়"  # য + nukta (two code points)
    assert clean_text(decomposed) == unicodedata.normalize("NFC", decomposed)


def test_removes_invisible_characters_but_keeps_zwj() -> None:
    text = "a​b﻿c­d  র‍্য"
    assert clean_text(text) == "abcd র‍্য"


def test_joins_english_words_hyphenated_across_lines() -> None:
    assert clean_text("infor-\nmation retrieval") == "information retrieval"


def test_does_not_join_real_hyphenated_compounds() -> None:
    assert clean_text("state-of-the-art") == "state-of-the-art"


def test_collapses_whitespace_and_blank_lines() -> None:
    assert clean_text("  a \t  b  \r\n\n\n\n c  ") == "a b\n\nc"


def test_removes_control_characters_and_converts_form_feed() -> None:
    assert clean_text("one\x07two\fthree") == "onetwo\n\nthree"
