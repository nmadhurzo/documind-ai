"""Search orchestration: vector + BM25 -> RRF fusion -> cross-encoder rerank.

                  ┌─ vector search (pgvector, cosine) ─ top 30 ─┐
  question ──────►│                                             ├─► RRF ─► rerank ─► top 5
                  └─ BM25 keyword search ─────────── top 30 ─┘

Every query is scoped to ONE user's READY documents (and optionally to a subset
of their documents). This is where document-level authorization is enforced
for search: other users' chunks are never even candidates.
"""

import logging
import threading
from collections import OrderedDict
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.models import Chunk, Document, DocumentStatus
from app.retrieval.bm25 import BM25Index
from app.retrieval.embeddings import Embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker
from app.utils.text import tokenize

logger = logging.getLogger(__name__)

SearchMode = Literal["vector", "bm25", "hybrid"]


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    chunk_index: int
    text: str
    page_start: int
    page_end: int
    page_numbering: str | None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class SearchResult:
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)


def _ready_scope(owner_id: uuid.UUID, document_ids: Sequence[uuid.UUID] | None):
    """WHERE conditions limiting chunks to this owner's ready documents."""
    conditions = [Document.owner_id == owner_id, Document.status == DocumentStatus.READY]
    if document_ids:
        conditions.append(Document.id.in_(document_ids))
    return conditions


# ---------------------------------------------------------------- vector search


def vector_search(
    db: Session,
    owner_id: uuid.UUID,
    query_embedding: list[float],
    top_k: int,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> list[tuple[uuid.UUID, float]]:
    """(chunk_id, cosine distance) of the nearest chunks, closest first."""
    # With a WHERE filter, a plain HNSW scan might return fewer than top_k rows
    # (it stops after ef_search candidates, many of which can belong to other
    # users). Iterative scan (pgvector >= 0.8) keeps searching until enough match.
    db.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
    db.execute(text("SET LOCAL hnsw.ef_search = 100"))
    distance = Chunk.embedding.cosine_distance(query_embedding).label("distance")
    rows = db.execute(
        select(Chunk.id, distance)
        .join(Document, Chunk.document_id == Document.id)
        .where(*_ready_scope(owner_id, document_ids), Chunk.embedding.is_not(None))
        .order_by(distance)
        .limit(top_k)
    ).all()
    return [(row.id, float(row.distance)) for row in rows]


# ---------------------------------------------------------------- BM25 (cached per user)


class BM25Cache:
    """One BM25 index per user, rebuilt only when that user's chunks change.

    Building an index means reading and tokenizing all of the user's chunks, so
    we cache it. The fingerprint is the exact set of the user's READY document
    ids: chunks never change after ingestion, so the same set of documents
    means the same chunks. (Chunk count + newest timestamp is NOT enough: a
    deletion plus a new document with as many chunks can leave both unchanged.)

    At most `max_users` indexes are kept; the least recently used is dropped.
    """

    def __init__(self, max_users: int = 64) -> None:
        self._entries: OrderedDict[uuid.UUID, tuple[tuple, BM25Index, dict[uuid.UUID, uuid.UUID]]] = (
            OrderedDict()
        )
        self._max_users = max_users
        self._lock = threading.Lock()

    def _fingerprint(self, db: Session, owner_id: uuid.UUID) -> tuple:
        return tuple(
            db.scalars(select(Document.id).where(*_ready_scope(owner_id, None)).order_by(Document.id))
        )

    def get(self, db: Session, owner_id: uuid.UUID) -> tuple[BM25Index, dict[uuid.UUID, uuid.UUID]]:
        """(index over all the user's ready chunks, chunk_id -> document_id)."""
        fingerprint = self._fingerprint(db, owner_id)
        with self._lock:
            cached = self._entries.get(owner_id)
            if cached and cached[0] == fingerprint:
                self._entries.move_to_end(owner_id)
                return cached[1], cached[2]

        rows = db.execute(
            select(Chunk.id, Chunk.document_id, Chunk.text)
            .join(Document, Chunk.document_id == Document.id)
            .where(*_ready_scope(owner_id, None))
        ).all()
        index = BM25Index([r.id for r in rows], [tokenize(r.text) for r in rows])
        chunk_to_document = {r.id: r.document_id for r in rows}
        with self._lock:
            self._entries[owner_id] = (fingerprint, index, chunk_to_document)
            self._entries.move_to_end(owner_id)
            while len(self._entries) > self._max_users:
                self._entries.popitem(last=False)
        logger.info("Built BM25 index for user %s: %d chunks", owner_id, len(rows))
        return index, chunk_to_document

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


bm25_cache = BM25Cache()


def bm25_search(
    db: Session,
    owner_id: uuid.UUID,
    query: str,
    top_k: int,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> list[tuple[uuid.UUID, float]]:
    index, chunk_to_document = bm25_cache.get(db, owner_id)
    allowed = None
    if document_ids:
        wanted = set(document_ids)
        allowed = {chunk for chunk, doc in chunk_to_document.items() if doc in wanted}
    return index.search(tokenize(query), top_k, allowed)


# ---------------------------------------------------------------- full pipeline


def _load_chunks(db: Session, chunk_ids: list[uuid.UUID]) -> dict[uuid.UUID, RetrievedChunk]:
    rows = db.execute(
        select(Chunk, Document.filename, Document.page_numbering)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.id.in_(chunk_ids))
    ).all()
    return {
        chunk.id: RetrievedChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document_name=filename,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            page_numbering=page_numbering,
        )
        for chunk, filename, page_numbering in rows
    }


def search(
    db: Session,
    owner_id: uuid.UUID,
    query: str,
    *,
    embedder: Embedder,
    reranker: Reranker | None,
    mode: SearchMode = "hybrid",
    use_reranker: bool = True,
    candidates: int = 30,
    top_k: int = 5,
    rrf_k: int = 60,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> SearchResult:
    timings: dict[str, float] = {}

    def timed(name: str, started: float) -> None:
        timings[name] = round((time.perf_counter() - started) * 1000, 1)

    vector_ids: list[uuid.UUID] = []
    bm25_ids: list[uuid.UUID] = []

    if mode in ("vector", "hybrid"):
        started = time.perf_counter()
        query_embedding = embedder.embed_query(query)
        timed("embed_query", started)
        started = time.perf_counter()
        vector_ids = [cid for cid, _ in vector_search(db, owner_id, query_embedding, candidates, document_ids)]
        timed("vector_search", started)

    if mode in ("bm25", "hybrid"):
        started = time.perf_counter()
        bm25_ids = [cid for cid, _ in bm25_search(db, owner_id, query, candidates, document_ids)]
        timed("bm25_search", started)

    rankings = [r for r in (vector_ids, bm25_ids) if r]
    fused = reciprocal_rank_fusion(rankings, k=rrf_k)
    if not fused:
        return SearchResult(chunks=[], timings_ms=timings)

    loaded = _load_chunks(db, [cid for cid, _ in fused])
    vector_rank = {cid: i for i, cid in enumerate(vector_ids, start=1)}
    bm25_rank = {cid: i for i, cid in enumerate(bm25_ids, start=1)}
    results = []
    for cid, score in fused:
        chunk = loaded.get(cid)
        if chunk is None:  # its document was deleted while we were searching
            continue
        chunk.fused_score = score
        chunk.vector_rank = vector_rank.get(cid)
        chunk.bm25_rank = bm25_rank.get(cid)
        results.append(chunk)

    if use_reranker and reranker is not None:
        started = time.perf_counter()
        scores = reranker.score(query, [c.text for c in results])
        for chunk, score in zip(results, scores):
            chunk.rerank_score = score
        results.sort(key=lambda c: c.rerank_score, reverse=True)
        timed("rerank", started)

    return SearchResult(chunks=results[:top_k], timings_ms=timings)
