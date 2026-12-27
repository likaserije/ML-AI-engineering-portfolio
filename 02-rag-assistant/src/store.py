"""A tiny vector store: exact cosine search with NumPy.

For a few thousand chunks this is instant and has no extra dependencies. At
millions of chunks you would switch to an approximate index (FAISS, pgvector, ...).
The class interface stays the same, which is the point of isolating it here.
"""

import json
from pathlib import Path

import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, meta: dict | None = None):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = (vectors / np.clip(norms, 1e-12, None)).astype(np.float32)
        self.chunks = chunks
        self.meta = meta or {}

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        q = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        scores = self.vectors @ q.astype(np.float32)
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps({"id": c.id, "doc": c.doc, "page": c.page, "text": c.text}) + "\n")
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "index_meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory) -> "VectorStore":
        directory = Path(directory)
        if not (directory / "vectors.npy").exists():
            raise FileNotFoundError(f"No index found in {directory}. Build it first:  python -m src.ingest")
        with open(directory / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        vectors = np.load(directory / "vectors.npy")
        meta = json.loads((directory / "index_meta.json").read_text(encoding="utf-8"))
        return cls(chunks, vectors, meta)
