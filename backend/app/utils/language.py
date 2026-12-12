"""Language detection for Bangla / English, based on the script of each word.

Why not a language-detection library? Our only two languages use different
alphabets (Bengali script vs Latin), so counting words per script is simpler,
faster and more reliable than statistical detectors, which often mislabel
short queries.
"""

import re
from typing import Literal

Language = Literal["bn", "en", "mixed", "unknown"]

_BANGLA_WORD = re.compile(r"[ঀ-৿]+")
_LATIN_WORD = re.compile(r"[A-Za-z]+")

LANGUAGE_NAMES = {"bn": "Bangla (বাংলা)", "en": "English"}


def _word_counts(text: str) -> tuple[int, int]:
    return len(_BANGLA_WORD.findall(text)), len(_LATIN_WORD.findall(text))


def detect_language(text: str) -> Language:
    """Language of a whole document: bn, en, mixed, or unknown (no words)."""
    bangla, latin = _word_counts(text)
    total = bangla + latin
    if total == 0:
        return "unknown"
    share = bangla / total
    if share >= 0.8:
        return "bn"
    if share <= 0.2:
        return "en"
    return "mixed"


def question_language(text: str) -> Literal["bn", "en"]:
    """Which language to answer in: the script used by most words in the question.

    "পদ্মা সেতুর length কত?" -> bn (3 Bangla words vs 1 English).
    "What is পদ্মা সেতু?" -> en.
    """
    bangla, latin = _word_counts(text)
    return "bn" if bangla > latin else "en"
