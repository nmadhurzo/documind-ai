"""The complete RAG pipeline for one question.

  question ─► detect language (bn/en)
           ─► follow-up? rewrite into a standalone question using history
           ─► hybrid search + rerank (only this user's documents)
           ─► enough evidence? ── no ─► honest "not found" reply (LLM not called)
           ─► grounded prompt ─► local LLM ─► verify citations
           ─► save question + answer in the conversation
"""

import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import NotFoundError
from app.generation.citations import parse_answer
from app.generation.llm import LLM
from app.generation.prompts import (
    INSUFFICIENT_EVIDENCE_REPLY,
    Source,
    build_answer_messages,
    build_rewrite_messages,
)
from app.models import Conversation, Message
from app.retrieval.embeddings import Embedder
from app.retrieval.reranker import Reranker
from app.services.search import RetrievedChunk, search
from app.utils.language import question_language

logger = logging.getLogger(__name__)


@dataclass
class ChatResult:
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    language: str
    citations: list[dict[str, Any]]
    insufficient_evidence: bool
    grounded: bool  # False if the model answered without citing any source
    standalone_question: str
    timings_ms: dict[str, float] = field(default_factory=dict)


def get_owned_conversation(db: Session, owner_id: uuid.UUID, conversation_id: uuid.UUID) -> Conversation:
    """404 for both "doesn't exist" and "belongs to someone else": never reveal which."""
    conversation = db.get(Conversation, conversation_id)
    if conversation is None or conversation.owner_id != owner_id:
        raise NotFoundError("Conversation not found.")
    return conversation


def _recent_history(db: Session, conversation_id: uuid.UUID, turns: int) -> list[tuple[str, str]]:
    messages = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.seq.desc())
        .limit(turns * 2)
    ).all()
    messages = list(reversed(messages))
    pairs, pending_question = [], None
    for message in messages:
        if message.role == "user":
            pending_question = message.content
        elif pending_question is not None:
            pairs.append((pending_question, message.content))
            pending_question = None
    return pairs


def rewrite_question(llm: LLM, question: str, history: Sequence[tuple[str, str]]) -> str:
    """Turn "how big is it?" into "how big is the Riverbend treatment plant?"."""
    rewritten = llm.chat(build_rewrite_messages(question, history), temperature=0.0)
    rewritten = rewritten.strip().strip('"').splitlines()[0].strip() if rewritten.strip() else ""
    # Guard against the model answering instead of rewriting, or returning junk.
    if not rewritten or len(rewritten) > 3 * len(question) + 200:
        return question
    return rewritten


def _select_evidence(chunks: list[RetrievedChunk], min_score: float) -> list[RetrievedChunk]:
    if not chunks:
        return []
    if chunks[0].rerank_score is None:  # reranker disabled: trust retrieval order
        return chunks
    return [c for c in chunks if c.rerank_score >= min_score]


def _citation_payload(source: Source, chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "source_number": source.number,
        "chunk_id": str(chunk.chunk_id),
        "document_id": str(chunk.document_id),
        "document_name": chunk.document_name,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "page_numbering": chunk.page_numbering,
        "text": chunk.text,
        "score": chunk.rerank_score,
    }


def answer_question(
    db: Session,
    owner_id: uuid.UUID,
    question: str,
    *,
    settings: Settings,
    embedder: Embedder,
    reranker: Reranker | None,
    llm: LLM,
    conversation_id: uuid.UUID | None = None,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> ChatResult:
    total_started = time.perf_counter()
    timings: dict[str, float] = {}
    question = question.strip()
    language = question_language(question)

    if conversation_id is not None:
        conversation = get_owned_conversation(db, owner_id, conversation_id)
    else:
        conversation = Conversation(owner_id=owner_id, title=question[:200])
        db.add(conversation)
        db.flush()

    # 1. Follow-up handling
    standalone = question
    history = _recent_history(db, conversation.id, settings.history_turns)
    if history and settings.query_rewrite:
        started = time.perf_counter()
        standalone = rewrite_question(llm, question, history)
        timings["rewrite"] = round((time.perf_counter() - started) * 1000, 1)

    # 2. Retrieval
    result = search(
        db,
        owner_id,
        standalone,
        embedder=embedder,
        reranker=reranker,
        candidates=settings.retrieval_candidates,
        top_k=settings.retrieval_top_k,
        rrf_k=settings.rrf_k,
        document_ids=document_ids,
    )
    timings.update(result.timings_ms)
    evidence = _select_evidence(result.chunks, settings.rerank_min_score)

    # 3. Generation (only when there is evidence)
    citations: list[dict[str, Any]] = []
    insufficient = not evidence
    grounded = False
    answer = INSUFFICIENT_EVIDENCE_REPLY[language]
    if evidence:
        sources = [
            Source(i, c.document_name, c.page_start, c.page_end, c.page_numbering, c.text)
            for i, c in enumerate(evidence, start=1)
        ]
        started = time.perf_counter()
        raw = llm.chat(build_answer_messages(standalone, sources, language))
        timings["generate"] = round((time.perf_counter() - started) * 1000, 1)
        parsed = parse_answer(raw, len(sources))
        if parsed.insufficient:
            insufficient = True
        else:
            answer = parsed.text
            grounded = bool(parsed.cited_numbers)
            citations = [
                _citation_payload(sources[n - 1], evidence[n - 1]) for n in parsed.cited_numbers
            ]

    # 4. Persist the exchange
    db.add(Message(conversation_id=conversation.id, role="user", content=question, language=language))
    assistant = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=answer,
        language=language,
        citations=citations,
        insufficient_evidence=insufficient,
    )
    db.add(assistant)
    conversation.updated_at = func.now()  # bump so recent conversations sort first
    db.commit()

    timings["total"] = round((time.perf_counter() - total_started) * 1000, 1)
    logger.info(
        "Answered question (lang=%s, evidence=%d, cited=%d, insufficient=%s) in %.0f ms",
        language,
        len(evidence),
        len(citations),
        insufficient,
        timings["total"],
    )
    return ChatResult(
        conversation_id=conversation.id,
        message_id=assistant.id,
        answer=answer,
        language=language,
        citations=citations,
        insufficient_evidence=insufficient,
        grounded=grounded,
        standalone_question=standalone,
        timings_ms=timings,
    )
