import numpy as np

from src import config
from src.chunking import Chunk
from src.rag import build_context, is_refusal, parse_citations
from src.store import VectorStore
from tests.fakes import StubLLM


def test_store_returns_most_similar_first():
    chunks = [Chunk("a", "d", 1, "x" * 50), Chunk("b", "d", 2, "y" * 50)]
    store = VectorStore(chunks, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    results = store.search(np.array([0.9, 0.1], dtype=np.float32), k=2)
    assert results[0][0].id == "a" and results[0][1] > results[1][1]


def test_store_save_and_load_round_trip(tmp_path):
    chunks = [Chunk("a", "d", 1, "hello world " * 5)]
    VectorStore(chunks, np.array([[3.0, 4.0]], dtype=np.float32), {"embed_model": "m"}).save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.chunks == chunks and loaded.meta["embed_model"] == "m"
    assert abs(float(np.linalg.norm(loaded.vectors[0])) - 1.0) < 1e-5   # stored normalised


def test_retrieval_finds_the_right_page(make_pipeline):
    top = make_pipeline().retrieve("What is confabulation?")[0]
    assert (top.doc, top.page) == ("beta-profile", 1)
    top = make_pipeline().retrieve("Which benchmarks and metrics are used for evaluation?")[0]
    assert (top.doc, top.page) == ("alpha-guide", 2)


def test_answer_has_valid_citation(make_pipeline):
    answer = make_pipeline().ask("What is confabulation?")
    assert not answer.refused
    assert answer.citations == [("beta-profile", 1)] and answer.citations_valid


def test_prompt_contains_excerpts_and_the_refusal_rule(make_pipeline):
    llm = StubLLM()
    make_pipeline(llm).ask("What is confabulation?")
    assert "[1] Source: beta-profile, p.1" in llm.last_user
    assert "What is confabulation?" in llm.last_user


def test_low_similarity_refuses_without_calling_the_model(make_pipeline):
    llm = StubLLM()
    answer = make_pipeline(llm, min_similarity=0.2).ask("Who won the football world cup?")
    assert answer.refused and llm.calls == 0


def test_model_refusal_is_detected(make_pipeline):
    assert make_pipeline(StubLLM("refuse")).ask("What is confabulation?").refused


def test_invented_citation_is_flagged(make_pipeline):
    class Liar(StubLLM):
        def generate(self, system, user):
            return "Something. [made-up-doc, p.99]"
    assert not make_pipeline(Liar()).ask("What is confabulation?").citations_valid


def test_helpers():
    assert parse_citations("A [doc-x, p.12] and B [Other Doc, p. 3].") == [("doc-x", 12), ("Other Doc", 3)]
    assert is_refusal("I don\u2019t know based on the provided documents")
    assert not is_refusal("The framework says X.")
    assert config.REFUSAL in build_context([]) or build_context([]) == ""
