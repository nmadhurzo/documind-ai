"""Post-processing of the LLM answer: check citations instead of trusting them.

- Finds [n] markers (also Bangla digits [১], and grouped forms like [1, 2]).
- Removes markers that point to sources that don't exist (a common small-model
  mistake), so the UI never shows a citation leading nowhere.
- Reports which sources were actually cited, in order of first use.
- Detects the INSUFFICIENT_EVIDENCE escape hatch.
"""

import re
from dataclasses import dataclass

from app.generation.prompts import INSUFFICIENT_MARKER

_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_CITATION = re.compile(r"\[\s*([0-9০-৯]+(?:\s*[,،]\s*[0-9০-৯]+)*)\s*\]")


@dataclass(frozen=True)
class ParsedAnswer:
    text: str
    cited_numbers: list[int]  # valid source numbers, in order of first citation
    insufficient: bool


_MARKER_ONLY = re.sub(r"[^A-Z]", "", INSUFFICIENT_MARKER)  # "INSUFFICIENTEVIDENCE"
_MARKER_ANYWHERE = re.compile(r"insufficient[\s_]evidence[.!]?", re.IGNORECASE)


def parse_answer(raw: str, source_count: int) -> ParsedAnswer:
    text = raw.strip()
    # The whole reply is the marker (ignoring case, spaces, underscores, punctuation).
    if re.sub(r"[^A-Z]", "", text.upper()) == _MARKER_ONLY:
        return ParsedAnswer(text="", cited_numbers=[], insufficient=True)
    # A real answer that merely *mentions* the marker: drop the marker, keep the rest.
    text = _MARKER_ANYWHERE.sub("", text).strip()

    cited: list[int] = []

    def replace(match: re.Match[str]) -> str:
        numbers = [int(n.translate(_BANGLA_DIGITS)) for n in re.split(r"[,،]", match.group(1))]
        valid = [n for n in numbers if 1 <= n <= source_count]
        for n in valid:
            if n not in cited:
                cited.append(n)
        return "".join(f"[{n}]" for n in valid)  # "[1, 9]" -> "[1]" if only 1 exists

    text = _CITATION.sub(replace, text)
    text = re.sub(r"[ \t]+([.,;:!?।])", r"\1", text)  # tidy spaces left by removed markers
    return ParsedAnswer(text=text, cited_numbers=cited, insufficient=not text)
