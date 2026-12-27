"""The RAG pipeline: retrieve relevant excerpts, then ask the model to answer from them."""

import re
import time
from dataclasses import dataclass, field

from . import config
from .clients import LLM, Embedder, OllamaEmbedder, OllamaLLM
from .store import VectorStore

SYSTEM_PROMPT = f"""You are a careful assistant that answers questions using ONLY the excerpts provided.
Rules:
1. Use only information found in the excerpts. Do not use outside knowledge.
2. After each claim, cite its source in square brackets using the exact document name and page number from the excerpt header, for example: [nist-ai-rmf-1.0, p.25]. Never write the word "document" or a chunk number inside the brackets.
3. If the excerpts do not contain the answer, reply with exactly: {config.REFUSAL}
4. Keep the answer short (2-5 sentences)."""

_CITATION_RE = re.compile(r"\[([^\[\]]+?),\s*p\.?\s*(\d+)\]", re.IGNORECASE)


@dataclass
class Source:
    chunk_id: str
    doc: str
    page: int
    score: float
    text: str


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    sources: list[Source]
    top_score: float
    latency_s: float
    citations: list[tuple[str, int]] = field(default_factory=list)

    @property
    def citations_valid(self) -> bool:
        """True if the answer cites at least one source and every citation points to
        an excerpt that was really retrieved (a basic check against invented citations)."""
        if not self.citations:
            return False
        known = {(_norm_doc(s.doc), s.page) for s in self.sources}
        return all((_norm_doc(d), p) in known for d, p in self.citations)

    def to_dict(self) -> dict:
        return {
            "question": self.question, "answer": self.text, "refused": self.refused,
            "top_score": round(self.top_score, 4), "latency_s": round(self.latency_s, 2),
            "citations_valid": self.citations_valid,
            "sources": [{"doc": s.doc, "page": s.page, "score": round(s.score, 4),
                         "snippet": s.text[:300]} for s in self.sources],
        }


def _norm_doc(name: str) -> str:
    name = name.strip().lower()
    return name[:-4] if name.endswith(".pdf") else name


def _norm_text(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'").lower()


def parse_citations(text: str) -> list[tuple[str, int]]:
    return [(doc.strip(), int(page)) for doc, page in _CITATION_RE.findall(text)]


def is_refusal(text: str) -> bool:
    return _norm_text(config.REFUSAL.rstrip(".")) in _norm_text(text)


def build_context(sources: list[Source]) -> str:
    return "\n\n".join(f"Excerpt [{s.doc}, p.{s.page}]:\n{s.text}" for s in sources)


class RagPipeline:
    def __init__(self, embedder: Embedder, llm: LLM, store: VectorStore,
                 top_k: int = config.TOP_K, min_similarity: float = config.MIN_SIMILARITY):
        self.embedder, self.llm, self.store = embedder, llm, store
        self.top_k, self.min_similarity = top_k, min_similarity

    def retrieve(self, question: str) -> list[Source]:
        query_vector = self.embedder.embed_query(question)
        return [Source(c.id, c.doc, c.page, score, c.text)
                for c, score in self.store.search(query_vector, self.top_k)]

    def should_refuse(self, sources: list[Source]) -> bool:
        """Guardrail: if even the best excerpt is not similar enough, don't ask the model at all."""
        return not sources or sources[0].score < self.min_similarity

    def ask(self, question: str) -> Answer:
        start = time.time()
        sources = self.retrieve(question)
        top_score = sources[0].score if sources else 0.0

        if self.should_refuse(sources):
            text = config.REFUSAL
        else:
            user_prompt = f"Excerpts:\n\n{build_context(sources)}\n\nQuestion: {question}\n\nAnswer:"
            text = self.llm.generate(SYSTEM_PROMPT, user_prompt)

        return Answer(question=question, text=text, refused=is_refusal(text), sources=sources,
                      top_score=top_score, latency_s=time.time() - start,
                      citations=parse_citations(text))


def build_pipeline(index_dir=None, top_k=None, min_similarity=None,
                   embedder: Embedder | None = None, llm: LLM | None = None) -> RagPipeline:
    store = VectorStore.load(index_dir or config.INDEX_DIR)
    built_with = store.meta.get("embed_model")
    if embedder is None and built_with and built_with != config.EMBED_MODEL:
        raise RuntimeError(
            f"The index was built with '{built_with}' but EMBED_MODEL is '{config.EMBED_MODEL}'. "
            "Rebuild it:  python -m src.ingest")
    return RagPipeline(embedder or OllamaEmbedder(), llm or OllamaLLM(), store,
                       top_k if top_k is not None else config.TOP_K,
                       min_similarity if min_similarity is not None else config.MIN_SIMILARITY)
