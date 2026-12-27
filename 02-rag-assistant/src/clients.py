"""Talking to Ollama over its local REST API.

Both classes are small on purpose. The rest of the code only depends on the two
simple interfaces below (Embedder, LLM), so you could swap in a different provider
without touching the pipeline.
"""

import re
from typing import Protocol

import httpx
import numpy as np

from . import config


class OllamaError(RuntimeError):
    """A problem talking to Ollama, with a message that says how to fix it."""


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class LLM(Protocol):
    def generate(self, system: str, user: str) -> str: ...


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class _OllamaBase:
    def __init__(self, model: str, base_url: str | None = None,
                 client: httpx.Client | None = None, timeout: float | None = None):
        self.model = model
        self.base_url = (base_url or config.OLLAMA_URL).rstrip("/")
        self._http = client or httpx.Client(timeout=timeout or config.REQUEST_TIMEOUT)

    def _post(self, path: str, payload: dict) -> dict:
        try:
            response = self._http.post(f"{self.base_url}{path}", json=payload)
        except httpx.ConnectError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}. Is the Ollama app running? "
                "(Look for its icon in the system tray, or run:  ollama serve)") from exc
        except httpx.TimeoutException as exc:
            raise OllamaError(
                "Ollama took too long to answer. Close other apps to free memory, "
                "or try a smaller model.") from exc
        if response.status_code == 404:
            raise OllamaError(f"Ollama does not have the model '{self.model}'. "
                              f"Install it with:  ollama pull {self.model}")
        if response.status_code >= 400:
            raise OllamaError(f"Ollama error {response.status_code}: {response.text[:300]}")
        return response.json()


class OllamaEmbedder(_OllamaBase):
    def __init__(self, model: str | None = None, **kwargs):
        super().__init__(model or config.EMBED_MODEL, **kwargs)

    def _embed(self, texts: list[str]) -> np.ndarray:
        data = self._post("/api/embed", {"model": self.model, "input": texts, "keep_alive": "10m"})
        return np.asarray(data["embeddings"], dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([config.DOC_PREFIX + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([config.QUERY_PREFIX + text])[0]


class OllamaLLM(_OllamaBase):
    def __init__(self, model: str | None = None, **kwargs):
        super().__init__(model or config.CHAT_MODEL, **kwargs)

    def generate(self, system: str, user: str) -> str:
        data = self._post("/api/chat", {
            "model": self.model,
            "stream": False,
            "keep_alive": "10m",
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            # temperature 0 = as repeatable as possible; num_ctx is set explicitly so the
            # prompt is never silently cut off by a small default window.
            "options": {"temperature": 0, "num_ctx": config.NUM_CTX},
        })
        return _THINK_RE.sub("", data["message"]["content"]).strip()
