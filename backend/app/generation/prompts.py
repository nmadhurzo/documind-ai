"""Prompt templates. All the "grounding" rules the LLM must follow live here.

Hallucination = the model states something fluent and confident that is not in
the sources. Small local models hallucinate easily, so the prompt:
- gives ONLY numbered sources and forbids outside knowledge,
- requires a [n] citation after every factual sentence (checkable afterwards),
- defines an exact escape hatch (INSUFFICIENT_EVIDENCE) so "I don't know" is an
  easy, explicitly allowed answer instead of a failure,
- fixes the answer language.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from app.generation.llm import ChatMessage
from app.utils.language import LANGUAGE_NAMES

INSUFFICIENT_MARKER = "INSUFFICIENT_EVIDENCE"

INSUFFICIENT_EVIDENCE_REPLY = {
    "en": "I couldn't find enough information in your documents to answer this question.",
    "bn": "আপনার ডকুমেন্টগুলোতে এই প্রশ্নের উত্তর দেওয়ার মতো যথেষ্ট তথ্য পাওয়া যায়নি।",
}

ANSWER_SYSTEM_PROMPT = f"""You are DocuMind, a careful research assistant. You answer questions using ONLY the numbered sources the user provides.

Rules:
1. Use only facts stated in the sources. Never use outside knowledge, never guess, never invent numbers, names or dates.
2. After every sentence that states a fact, cite the source number(s) it came from in square brackets, like [1] or [2][3]. Cite only numbers that exist.
3. If the sources do not contain the information needed to answer, reply with exactly {INSUFFICIENT_MARKER} and nothing else.
4. If the sources answer only part of the question, answer that part and say clearly what is not covered.
5. Write the answer in the language you are told to use, even if the sources are in another language. Keep names and numbers exactly as in the sources.
6. Be concise: a few sentences, or a short list when the question asks for several items."""

REWRITE_SYSTEM_PROMPT = """You rewrite follow-up questions so they can be understood without the conversation.
Replace pronouns and vague references ("it", "that", "they", "এটা", "সেটা", "তারা") with what they refer to in the conversation.
Keep the same language as the follow-up question. Do not answer the question.
Output only the rewritten question on one line, nothing else."""


@dataclass(frozen=True)
class Source:
    number: int  # 1-based, as cited in the answer: [1], [2], ...
    document_name: str
    page_start: int
    page_end: int
    page_numbering: str | None
    text: str


def format_location(source: Source) -> str:
    if source.page_numbering == "none":
        return source.document_name
    prefix = "~page" if source.page_numbering == "approximate" else "page"
    if source.page_start == source.page_end:
        return f"{source.document_name}, {prefix} {source.page_start}"
    return f"{source.document_name}, {prefix}s {source.page_start}-{source.page_end}"


def build_answer_messages(question: str, sources: Sequence[Source], language: str) -> list[ChatMessage]:
    blocks = [f"[{s.number}] ({format_location(s)})\n{s.text}" for s in sources]
    user_prompt = (
        "Sources:\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {question}\n\n"
        + f"Answer in {LANGUAGE_NAMES[language]}, citing sources as [n]. "
        + f"If the sources don't contain the answer, reply {INSUFFICIENT_MARKER}."
    )
    return [
        ChatMessage("system", ANSWER_SYSTEM_PROMPT),
        ChatMessage("user", user_prompt),
    ]


def build_rewrite_messages(question: str, history: Sequence[tuple[str, str]]) -> list[ChatMessage]:
    """history: (question, answer) pairs, oldest first."""
    transcript = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history)
    return [
        ChatMessage("system", REWRITE_SYSTEM_PROMPT),
        ChatMessage(
            "user",
            f"Conversation:\n{transcript}\n\nFollow-up question: {question}\n\nRewritten question:",
        ),
    ]
