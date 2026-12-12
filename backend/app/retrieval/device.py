"""Choosing where models run, and recovering when the GPU runs out of memory.

On Apple Silicon the GPU ("mps") shares RAM with everything else. On an 8 GB
Mac, Ollama's LLM can take most of what the GPU may use, and then a PyTorch
call can fail with an out-of-memory error or, worse, silently return NaN
values. Storing NaN embeddings would corrupt search without any error.

So every model call goes through `GpuFallbackModel.run`:
  1. try on the preferred device (GPU if available);
  2. check that the output contains only finite numbers;
  3. on a GPU memory error or NaN/inf output, free GPU memory, reload the model
     on the CPU (slower but reliable) and retry once.
"""

import gc
import logging
import os
import threading
from collections.abc import Callable
from typing import Generic, TypeVar

import numpy as np

logger = logging.getLogger(__name__)

M = TypeVar("M")


class NonFiniteOutputError(RuntimeError):
    """A model returned NaN or infinity."""


def use_offline_model_cache() -> None:
    """Tell the Hugging Face libraries not to contact the Hub at all.

    `local_files_only=True` alone still lets some lookups (e.g. model cards)
    reach the network. HF_HUB_OFFLINE is read when huggingface_hub is first
    imported, so this must run before sentence_transformers is imported.
    """
    os.environ["HF_HUB_OFFLINE"] = "1"


def resolve_device(preferred: str) -> str:
    import torch

    if preferred != "auto":
        return preferred
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def is_device_memory_error(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, (torch.OutOfMemoryError, NonFiniteOutputError)):
        return True
    message = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("out of memory" in message or "insufficient memory" in message)


def release_gpu_memory() -> None:
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_finite(values) -> None:
    if not np.all(np.isfinite(np.asarray(values, dtype="float32"))):
        raise NonFiniteOutputError("model output contains NaN or infinity")


class GpuFallbackModel(Generic[M]):
    """Lazily loads a model with `factory(device)` and runs calls with CPU fallback."""

    def __init__(self, name: str, preferred_device: str, factory: Callable[[str], M]) -> None:
        self.name = name
        self._preferred_device = preferred_device
        self._factory = factory
        self._model: M | None = None
        self.device: str | None = None
        self._lock = threading.Lock()  # one call at a time: models aren't thread-safe

    def _get(self) -> M:
        if self._model is None:
            self.device = resolve_device(self._preferred_device)
            self._model = self._factory(self.device)
        return self._model

    def run(self, call: Callable[[M], object]):
        with self._lock:
            try:
                output = call(self._get())
                ensure_finite(output)
                return output
            except Exception as exc:
                if self.device == "cpu" or not is_device_memory_error(exc):
                    raise
                logger.warning(
                    "%s failed on %s (%s); reloading it on the CPU and retrying",
                    self.name,
                    self.device,
                    exc.__class__.__name__,
                )
                self._model = None
                release_gpu_memory()
                self._preferred_device = "cpu"
                output = call(self._get())
                ensure_finite(output)
                return output
