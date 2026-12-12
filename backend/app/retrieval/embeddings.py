"""Embeddings: turn text into vectors whose direction encodes meaning.

We use BAAI/bge-m3 through sentence-transformers:
- multilingual (100+ languages incl. Bangla) and *cross-lingual*: a Bangla
  question and an English passage with the same meaning get nearby vectors;
- 1024 dimensions; vectors are L2-normalized, so cosine similarity = dot product.

The model is loaded lazily (first use) and only once per process, because
loading takes seconds and ~1.1 GB of RAM in float16.
"""

import logging
import threading
import time
from functools import lru_cache
from typing import Protocol

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Anything that can embed text. Tests use a tiny fake with the same methods."""

    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def resolve_device(preferred: str) -> str:
    import torch

    if preferred != "auto":
        return preferred
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        dimension: int,
        device: str = "auto",
        batch_size: int = 8,
        max_seq_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._device_preference = device
        self._batch_size = batch_size
        self._max_seq_length = max_seq_length
        self._model = None
        self._lock = threading.Lock()  # one encode at a time; the model isn't thread-safe

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            device = resolve_device(self._device_preference)
            started = time.perf_counter()
            model = SentenceTransformer(self.model_name, device=device)
            if device in ("mps", "cuda"):
                model.half()  # float16: half the memory, same quality for retrieval
            model.max_seq_length = self._max_seq_length
            actual = model.get_sentence_embedding_dimension()
            if actual != self.dimension:
                raise ValueError(
                    f"{self.model_name} produces {actual}-d vectors but the database expects "
                    f"{self.dimension}. Change EMBEDDING_DIM and write a migration."
                )
            logger.info(
                "Loaded embedding model %s on %s in %.1fs",
                self.model_name,
                device,
                time.perf_counter() - started,
            )
            self._model = model
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            vectors = self._load().encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vectors.astype("float32").tolist()

    def embed_query(self, text: str) -> list[float]:
        # bge-m3 needs no special "query:" prefix (unlike e5 or bge-v1.5 models).
        return self.embed_documents([text])[0]


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    return SentenceTransformerEmbedder(
        settings.embedding_model,
        settings.embedding_dim,
        settings.embedding_device,
        settings.embedding_batch_size,
        settings.embedding_max_seq_length,
    )
