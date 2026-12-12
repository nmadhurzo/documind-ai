"""Tokenizer for keyword (BM25) search in Bangla and English.

Steps for every token:
1. Unicode NFC + lowercase; drop ZWJ/ZWNJ (invisible joiners that only affect
   rendering); convert Bangla digits ০-৯ to 0-9 so "২০২৪" matches "2024".
2. Split into words. NOTE: Python's \\w is wrong for Bangla: vowel signs like া
   are "combining marks", not letters, so \\w+ would cut "ঢাকা" into pieces.
   We match whole runs of Bengali-block characters instead.
3. Drop very common words (stopwords) that carry no meaning for search.
4. Light stemming: strip common inflection suffixes so "ঢাকার" (Dhaka's) matches
   "ঢাকা" and "levels" matches "level". It is deliberately crude: the same rules
   run on documents and queries, so consistency matters more than linguistics.
"""

import re
import unicodedata

_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_JOINERS = dict.fromkeys(map(ord, "‌‍"), None)
# Bengali block minus its digits (already mapped) and the dari (U+0964, outside the block).
_TOKEN = re.compile(r"[ঀ-৥ৰ-৿]+|[a-z0-9]+")

ENGLISH_STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i "
    "if in into is it its me my no not of on or our so than that the their them then there "
    "these they this to was we were what when where which while who whom why will with "
    "would you your".split()
)
BANGLA_STOPWORDS = frozenset(
    unicodedata.normalize("NFC", w)
    for w in (
        "এবং ও বা আর এই সেই ঐ যে যা যিনি কি কী কে কোন কোনো কত কেন কিভাবে কীভাবে কখন "
        "কোথায় একটি একটা এক হয় হয়ে হয়েছে হবে ছিল ছিলেন আছে আছেন করে করা করেন করেছে "
        "জন্য থেকে দিয়ে নিয়ে মধ্যে পর্যন্ত না নয় তার তাদের তিনি তারা আমি আমরা আমাদের "
        "আপনি আপনার এর এ সে তা তো ই"
    ).split()
)

# Longest first, so "গুলোর" is tried before "র". NFC-normalized like the text.
_BANGLA_SUFFIXES = tuple(
    unicodedata.normalize("NFC", s)
    for s in (
        "গুলোতে গুলোর গুলো দেরকে দের েরা ের কে তে টির টিতে টি টা রা য় র ে"
    ).split()
)
_MIN_STEM = 2


def _stem_bangla(token: str) -> str:
    for suffix in _BANGLA_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= _MIN_STEM:
            return token[: -len(suffix)]
    return token


def _stem_english(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def normalize_for_search(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return text.translate(_JOINERS).translate(_BANGLA_DIGITS)


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in _TOKEN.findall(normalize_for_search(text)):
        if token.isascii():
            if token in ENGLISH_STOPWORDS:
                continue
            tokens.append(_stem_english(token))
        else:
            if token in BANGLA_STOPWORDS:
                continue
            tokens.append(_stem_bangla(token))
    return tokens
