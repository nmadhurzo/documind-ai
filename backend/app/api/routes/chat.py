"""Search, question answering, and conversation history."""

import uuid

from fastapi import APIRouter, Response, status
from sqlalchemy import select

from app.api.deps import AppSettings, CurrentUser, DbSession, EmbedderDep, LLMDep, RerankerDep
from app.core.errors import ServiceUnavailableError
from app.generation.llm import LLMUnavailableError
from app.models import Conversation
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationOut,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from app.services.chat import answer_question, get_owned_conversation
from app.services.search import search

router = APIRouter(tags=["chat"])


@router.post("/search", response_model=SearchResponse)
def search_documents(
    body: SearchRequest,
    user: CurrentUser,
    db: DbSession,
    settings: AppSettings,
    embedder: EmbedderDep,
    reranker: RerankerDep,
) -> SearchResponse:
    """Retrieval only (no LLM). Useful to inspect and compare search modes."""
    result = search(
        db,
        user.id,
        body.query,
        embedder=embedder,
        reranker=reranker,
        mode=body.mode,
        use_reranker=body.rerank,
        candidates=settings.retrieval_candidates,
        top_k=body.top_k,
        rrf_k=settings.rrf_k,
        document_ids=body.document_ids,
    )
    hits = [SearchHit(**vars(chunk)) for chunk in result.chunks]
    return SearchResponse(hits=hits, timings_ms=result.timings_ms)


@router.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    user: CurrentUser,
    db: DbSession,
    settings: AppSettings,
    embedder: EmbedderDep,
    reranker: RerankerDep,
    llm: LLMDep,
) -> ChatResponse:
    try:
        result = answer_question(
            db,
            user.id,
            body.question,
            settings=settings,
            embedder=embedder,
            reranker=reranker,
            llm=llm,
            conversation_id=body.conversation_id,
            document_ids=body.document_ids,
        )
    except LLMUnavailableError as exc:
        db.rollback()
        raise ServiceUnavailableError(
            "The local language model is not available. Make sure Ollama is running "
            f"and the model '{settings.llm_model}' is pulled."
        ) from exc
    return ChatResponse(**vars(result))


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(user: CurrentUser, db: DbSession) -> list[Conversation]:
    return list(
        db.scalars(
            select(Conversation)
            .where(Conversation.owner_id == user.id)
            .order_by(Conversation.updated_at.desc())
        )
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: uuid.UUID, user: CurrentUser, db: DbSession) -> Conversation:
    return get_owned_conversation(db, user.id, conversation_id)


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conversation_id: uuid.UUID, user: CurrentUser, db: DbSession) -> Response:
    db.delete(get_owned_conversation(db, user.id, conversation_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
