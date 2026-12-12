"""Text cleaning: make extracted text consistent without changing its meaning.

What we fix:
- Unicode normalization (NFC). The same Bangla letter can be stored as one code
  point or as several (e.g. "য়" = য + ় ). NFC picks one form so that
  identical-looking words are identical bytes, which matters for keyword search.
- Invisible junk: zero-width spaces, byte-order marks, soft hyphens, control chars.
- Words split across lines by a hyphen in English ("infor-\\nmation").
- Messy whitespace and runs of blank lines.

What we deliberately keep:
- ZWJ/ZWNJ (U+200D/U+200C): in Bangla they change how conjuncts render
  (e.g. র‍্য). Display text keeps them; the search tokenizer drops them.
- Single newlines: the chunker decides how to treat line structure.
"""

import re
import unicodedata

_REMOVE_CHARS = dict.fromkeys(map(ord, "​⁠﻿­"), None)
_HYPHENATED_LINE_BREAK = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
_HORIZONTAL_SPACE = re.compile(r"[ \t  -   　]+")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")


def _strip_control_chars(text: str) -> str:
    return "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc"
    )


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    text = text.translate(_REMOVE_CHARS)
    text = _strip_control_chars(text)
    text = _HYPHENATED_LINE_BREAK.sub("", text)
    lines = [_HORIZONTAL_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MANY_BLANK_LINES.sub("\n\n", text)
    return text.strip()
