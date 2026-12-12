"""Minimal client for Ollama's local chat API (POST /api/chat).

Uses only the standard library (urllib), so no extra dependency is needed.
Ollama runs the model on this machine: no data leaves your computer and there
is no per-request cost.
"""

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Ollama isn't running, the model isn't pulled, or the request timed out."""


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


class LLM(Protocol):
    model: str

    def chat(self, messages: list[ChatMessage], temperature: float | None = None) -> str: ...


class OllamaLLM:
    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        num_ctx: int = 4096,
        timeout_seconds: int = 180,
        keep_alive: str = "10m",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout_seconds = timeout_seconds
        self.keep_alive = keep_alive

    def chat(self, messages: list[ChatMessage], temperature: float | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                # Low temperature = less "creative" sampling = fewer invented facts.
                "temperature": self.temperature if temperature is None else temperature,
                "num_ctx": self.num_ctx,
            },
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise LLMUnavailableError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise LLMUnavailableError(
                f"Could not reach Ollama at {self.base_url}. Is it running? ({exc})"
            ) from exc
        except ValueError as exc:  # body isn't JSON (proxy error page, truncated reply)
            raise LLMUnavailableError(f"Ollama sent an unreadable reply ({exc})") from exc

        content = body.get("message", {}).get("content", "")
        logger.info(
            "LLM %s: %d prompt tokens, %d output tokens in %.1fs",
            self.model,
            body.get("prompt_eval_count", 0),
            body.get("eval_count", 0),
            time.perf_counter() - started,
        )
        return content.strip()


@lru_cache
def get_llm() -> LLM:
    s = get_settings()
    return OllamaLLM(
        s.ollama_base_url,
        s.llm_model,
        s.llm_temperature,
        s.llm_num_ctx,
        s.llm_timeout_seconds,
        s.llm_keep_alive,
    )
