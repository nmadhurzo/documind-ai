"""Shared FastAPI dependencies ("Depends(...)").

Routes declare what they need (a DB session, the current user, the embedder);
FastAPI provides it. Tests replace any of these with fakes through
app.dependency_overrides, without touching route code.
"""

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import decode_access_token
from app.db.session import get_db
from app.generation.llm import LLM, get_llm
from app.models import User
from app.retrieval.embeddings import Embedder, get_embedder
from app.retrieval.reranker import Reranker, get_reranker
from app.services.storage import FileStorage

# Tells FastAPI (and the /docs "Authorize" button) where tokens come from.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{get_settings().api_prefix}/auth/login")

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)], db: DbSession, settings: AppSettings
) -> User:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired login. Please sign in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    user_id = decode_access_token(
        token, settings.jwt_secret_key.get_secret_value(), settings.jwt_algorithm
    )
    if user_id is None:
        raise unauthorized
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise unauthorized
    return user


def get_storage(settings: AppSettings) -> FileStorage:
    return FileStorage(settings.upload_dir)


CurrentUser = Annotated[User, Depends(get_current_user)]
Storage = Annotated[FileStorage, Depends(get_storage)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
RerankerDep = Annotated[Reranker | None, Depends(get_reranker)]
LLMDep = Annotated[LLM, Depends(get_llm)]
