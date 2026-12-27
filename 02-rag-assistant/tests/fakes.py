"""Stand-ins for Ollama so tests run anywhere, instantly, with no model installed."""

import re
import zlib

import numpy as np

STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "and", "in", "on", "for", "what", "does", "do",
             "who", "how", "when", "which", "that", "this", "with", "by", "or", "it", "be", "can"}
DIM = 1024


class HashEmbedder:
    """Turns words into vector positions by hashing. Texts that share words get similar
    vectors, which is enough to test retrieval logic without a real model."""

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word not in STOPWORDS:
                v[zlib.crc32(word.encode()) % DIM] += 1.0
        return v

    def embed_documents(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class StubLLM:
    """Echoes the top excerpt and cites it, like a perfectly obedient model."""

    def __init__(self, mode: str = "cite"):
        self.mode, self.calls, self.last_user = mode, 0, ""

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        self.last_user = user
        if self.mode == "refuse":
            return "I don't know based on the provided documents."
        m = re.search(r"\[1\] Source: (.+?), p\.(\d+)\n(.*?)(?:\n\n\[2\]|\n\nQuestion:)", user, re.DOTALL)
        doc, page, body = m.group(1), m.group(2), m.group(3)
        return f"{body.strip()} [{doc}, p.{page}]"
