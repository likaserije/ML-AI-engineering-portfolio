import pandas as pd
from fastapi.testclient import TestClient

from src.api import create_app
from src.evaluate import (evaluate_rows, key_term_recall, load_eval_table, parse_pages, summarize)
from tests.fakes import StubLLM


def _write_questions(path):
    pd.DataFrame({
        "Question": ["What is confabulation?", "Which benchmarks and metrics are used?",
                     "Who won the football world cup?"],
        "Expected Answer": ["false statements", "benchmarks", "n/a"],
        "Document": ["beta-profile", "alpha-guide", ""],
        "Page": ["1", "2", ""],
        "Key Terms": ["confident; false", "benchmarks; metrics", ""],
    }).to_csv(path, index=False)


def test_parse_pages_handles_lists_ranges_and_floats():
    assert parse_pages("12;13") == [12, 13]
    assert parse_pages("12-14") == [12, 13, 14]
    assert parse_pages(12.0) == [12]
    assert parse_pages(float("nan")) == []


def test_question_table_accepts_flexible_columns_and_infers_answerable(tmp_path):
    f = tmp_path / "q.csv"
    _write_questions(f)
    rows = load_eval_table(f)
    assert [r.answerable for r in rows] == [True, True, False]
    assert rows[0].key_terms == ["confident", "false"] and rows[0].pages == [1]


def test_question_table_reads_excel(tmp_path):
    f = tmp_path / "q.xlsx"
    pd.DataFrame({"question": ["Q1?"], "page": [3]}).to_excel(f, index=False)
    assert load_eval_table(f)[0].pages == [3]


def test_key_term_recall():
    assert key_term_recall(["alpha", "beta"], "Alpha only") == 0.5
    assert key_term_recall([], "anything") is None


def test_full_evaluation_scores(tmp_path, make_pipeline):
    f = tmp_path / "q.csv"
    _write_questions(f)
    df = evaluate_rows(load_eval_table(f), make_pipeline(min_similarity=0.2), progress=lambda *_: None)
    s = summarize(df, retrieval_only=False)
    assert s["retrieval_hit_rate"] == 1.0
    assert s["refusal_accuracy_on_unanswerable"] == 1.0
    assert s["false_refusal_rate_on_answerable"] == 0.0
    assert s["fully_correct_rate"] == 1.0 and s["citation_validity_rate"] == 1.0


def test_retrieval_only_never_calls_the_model(tmp_path, make_pipeline):
    f = tmp_path / "q.csv"
    _write_questions(f)
    llm = StubLLM()
    evaluate_rows(load_eval_table(f), make_pipeline(llm), retrieval_only=True, progress=lambda *_: None)
    assert llm.calls == 0


def test_api_endpoints(make_pipeline):
    with TestClient(create_app(make_pipeline())) as client:
        assert client.get("/health").json()["chunks_indexed"] > 0
        body = client.post("/ask", json={"question": "What is confabulation?"}).json()
        assert body["refused"] is False and body["sources"][0]["doc"] == "beta-profile"
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
        assert "Document Q&amp;A Assistant" in client.get("/").text
