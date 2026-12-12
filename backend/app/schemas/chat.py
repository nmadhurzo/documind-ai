import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    rerank: bool = True
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: list[uuid.UUID] | None = None


class SearchHit(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    chunk_index: int
    page_start: int
    page_end: int
    text: str
    vector_rank: int | None
    bm25_rank: int | None
    fused_score: float
    rerank_score: float | None


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    timings_ms: dict[str, float]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: uuid.UUID | None = None
    # Restrict the search to these documents (default: all of the user's documents).
    document_ids: list[uuid.UUID] | None = None


class Citation(BaseModel):
    source_number: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_name: str
    page_start: int
    page_end: int
    page_numbering: str | None
    text: str
    score: float | None


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    language: str
    citations: list[Citation]
    insufficient_evidence: bool
    grounded: bool
    standalone_question: str
    timings_ms: dict[str, float]


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    role: str
    content: str
    language: str | None
    citations: list[Citation]
    insufficient_evidence: bool
    created_at: datetime


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]
