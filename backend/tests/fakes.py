"""Lightweight stand-ins for the AI models, so the API tests run in seconds.

They implement the same methods as the real classes (duck typing via the
Embedder / Reranker / LLM protocols) and behave *plausibly*: texts that share
words get similar fake embeddings, so retrieval tests are still meaningful.
"""

import hashlib
import math
import re
from collections.abc import Callable

from app.generation.llm import ChatMessage, LLMUnavailableError
from app.models import EMBEDDING_DIM
from app.utils.text import tokenize


class FakeEmbedder:
    """Bag-of-words hashed into 1024 buckets, L2-normalized."""

    dimension = EMBEDDING_DIM

    def __init__(self) -> None:
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in tokenize(text) or ["<empty>"]:
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimension
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeReranker:
    """Score = share of the query's words that appear in the passage (0..1)."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return [0.0] * len(passages)
        return [len(query_tokens & set(tokenize(p))) / len(query_tokens) for p in passages]


def _cite_first_source(messages: list[ChatMessage]) -> str:
    """Default fake answer: quote the first sentence of source [1] and cite it."""
    prompt = messages[-1].content
    match = re.search(r"<source id=\"1\"[^>]*>\n(.+?)(?:[.।]|\n|$)", prompt)
    return f"{match.group(1).strip()} [1]." if match else "INSUFFICIENT_EVIDENCE"


class FakeLLM:
    model = "fake-llm"

    def __init__(self, responder: Callable[[list[ChatMessage]], str] | None = None) -> None:
        self.responder = responder or _cite_first_source
        self.calls: list[list[ChatMessage]] = []
        self.available = True

    def chat(self, messages: list[ChatMessage], temperature: float | None = None) -> str:
        if not self.available:
            raise LLMUnavailableError("fake LLM is switched off")
        self.calls.append(messages)
        if "rewrite follow-up questions" in messages[0].content:
            # Fake rewrite: append the previous question so context words are kept.
            previous = re.search(r"User: (.+)", messages[-1].content)
            follow_up = re.search(r"Follow-up question: (.+)", messages[-1].content)
            return f"{follow_up.group(1)} ({previous.group(1) if previous else ''})"
        return self.responder(messages)
