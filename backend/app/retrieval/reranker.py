"""Cross-encoder reranking: a second, more precise look at the best candidates.

Retrieval so far used a *bi-encoder* (bge-m3): question and chunk are embedded
separately, then compared. That's fast (chunk vectors are precomputed) but the
two texts never "see" each other.

A *cross-encoder* (bge-reranker-v2-m3) reads question and chunk TOGETHER in one
pass and outputs a relevance score. Much more accurate, but it must run once per
(question, chunk) pair at query time, so we only apply it to the ~30 candidates
hybrid search already found. Scores are passed through a sigmoid: 0..1.
"""

import logging
import time
from functools import lru_cache
from typing import Protocol

from app.core.config import get_settings
from app.retrieval.device import GpuFallbackModel, use_offline_model_cache

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self._local_files_only = local_files_only
        self._max_length = max_length
        self._runner = GpuFallbackModel(f"reranker {model_name}", device, self._create_model)

    def _create_model(self, device: str):
        if self._local_files_only:
            use_offline_model_cache()
        from sentence_transformers import CrossEncoder

        started = time.perf_counter()
        model = CrossEncoder(
            self.model_name,
            max_length=self._max_length,
            device=device,
            local_files_only=self._local_files_only,
        )
        if device in ("mps", "cuda"):
            model.model.half()
        logger.info(
            "Loaded reranker %s on %s in %.1fs", self.model_name, device, time.perf_counter() - started
        )
        return model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self._runner.run(
            lambda model: model.predict(
                [(query, passage) for passage in passages], batch_size=8, show_progress_bar=False
            )
        )
        return [float(s) for s in scores]


@lru_cache
def get_reranker() -> Reranker | None:
    """The configured reranker, or None when RERANKER_MODEL is empty (disabled)."""
    settings = get_settings()
    if not settings.reranker_model:
        return None
    return CrossEncoderReranker(
        settings.reranker_model,
        settings.reranker_max_length,
        settings.embedding_device,
        settings.models_local_files_only,
    )
