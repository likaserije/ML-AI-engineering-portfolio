"""Measure how good the assistant is, using YOUR question set.

Run:  python -m src.evaluate --retrieval-only     (fast: tests search only, no model)
      python -m src.evaluate                      (full: also generates answers; slow on CPU)
      python -m src.evaluate --limit 3            (try just the first 3 questions)

Question file columns (names are flexible, order does not matter):
  question        the question
  expected_answer your reference answer (for you; not used in scoring)
  document        PDF file name without .pdf (a partial name is fine, e.g. 100-1)
  page            PDF-viewer page number(s) holding the answer: 12  or  12;13  or  12-14
  key_terms       words/phrases a correct answer must contain, separated by ;
  answerable      yes/no (if missing: a question with an empty page is treated as unanswerable)
"""

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config
from .rag import RagPipeline, _norm_doc, _norm_text, build_pipeline

ALIASES = {
    "question": ["question", "questions", "q"],
    "expected_answer": ["expected_answer", "expected", "answer", "expected_answers"],
    "document": ["document", "doc", "source", "file"],
    "page": ["page", "pages", "page_number", "page_numbers"],
    "key_terms": ["key_terms", "keywords", "key_words", "terms"],
    "answerable": ["answerable", "in_documents", "has_answer"],
}


@dataclass
class EvalRow:
    question: str
    expected_answer: str = ""
    document: str = ""
    pages: list[int] = field(default_factory=list)
    key_terms: list[str] = field(default_factory=list)
    answerable: bool = True


def parse_pages(value) -> list[int]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    pages = []
    for token in re.split(r"[;,]", str(value)):
        token = token.strip()
        if not token:
            continue
        if re.fullmatch(r"\d+\s*-\s*\d+", token):
            a, b = (int(x) for x in re.split(r"\s*-\s*", token))
            pages.extend(range(min(a, b), max(a, b) + 1))
        else:
            try:
                pages.append(int(float(token)))
            except ValueError:
                pass
    return pages


def _is_blank(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == ""


def load_eval_table(path) -> list[EvalRow]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {path}")
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="cp1252")

    df.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in df.columns]
    renamed = {}
    for canonical, names in ALIASES.items():
        for name in names:
            if name in df.columns and canonical not in renamed.values():
                renamed[name] = canonical
                break
    df = df.rename(columns=renamed)
    if "question" not in df.columns:
        raise ValueError(f"The question file needs a 'question' column. Found: {list(df.columns)}")

    rows = []
    for _, r in df.iterrows():
        if _is_blank(r.get("question")):
            continue
        pages = parse_pages(r.get("page"))
        if "answerable" in df.columns and not _is_blank(r.get("answerable")):
            answerable = str(r["answerable"]).strip().lower() in ("yes", "y", "true", "1")
        else:
            answerable = bool(pages)
        terms = [] if _is_blank(r.get("key_terms")) else [
            t.strip() for t in re.split(r"[;|]", str(r["key_terms"])) if t.strip()]
        rows.append(EvalRow(
            question=str(r["question"]).strip(),
            expected_answer="" if _is_blank(r.get("expected_answer")) else str(r["expected_answer"]).strip(),
            document="" if _is_blank(r.get("document")) else str(r["document"]).strip(),
            pages=pages, key_terms=terms, answerable=answerable))
    return rows


def doc_matches(expected: str, actual: str) -> bool:
    if not expected:
        return True
    e, a = _norm_doc(expected), _norm_doc(actual)
    return e in a or a in e


def retrieval_hit(row: EvalRow, sources, tolerance: int) -> bool:
    return any(doc_matches(row.document, s.doc) and
               any(abs(s.page - p) <= tolerance for p in row.pages) for s in sources)


def key_term_recall(terms: list[str], answer: str) -> float | None:
    if not terms:
        return None
    text = _norm_text(re.sub(r"\s+", " ", answer))
    return sum(1 for t in terms if _norm_text(t) in text) / len(terms)


def evaluate_rows(rows: list[EvalRow], pipeline: RagPipeline, retrieval_only: bool = False,
                  page_tolerance: int = 1, progress=print) -> pd.DataFrame:
    results = []
    for i, row in enumerate(rows, 1):
        start = time.time()
        if retrieval_only:
            sources = pipeline.retrieve(row.question)
            refused, answer_text, citations_valid = pipeline.should_refuse(sources), "", None
        else:
            answer = pipeline.ask(row.question)
            sources, refused, answer_text = answer.sources, answer.refused, answer.text
            citations_valid = None if refused else answer.citations_valid
        top_score = sources[0].score if sources else 0.0

        results.append({
            "question": row.question, "answerable": row.answerable,
            "top_score": round(top_score, 4),
            "retrieved": "; ".join(f"{s.doc} p.{s.page}" for s in sources),
            "retrieval_hit": retrieval_hit(row, sources, page_tolerance) if (row.answerable and row.pages) else None,
            "refused": refused,
            "key_term_recall": None if retrieval_only or not row.answerable
            else key_term_recall(row.key_terms, answer_text),
            "citations_valid": citations_valid,
            "seconds": round(time.time() - start, 1),
            "answer": answer_text,
        })
        progress(f"  [{i}/{len(rows)}] {row.question[:70]}")
    return pd.DataFrame(results)


def _rate(series) -> float | None:
    series = series.dropna()
    return None if series.empty else round(float(series.astype(float).mean()), 3)


def summarize(df: pd.DataFrame, retrieval_only: bool) -> dict:
    ans, unans = df[df["answerable"]], df[~df["answerable"]]
    summary = {
        "n_questions": len(df), "n_answerable": len(ans), "n_unanswerable": len(unans),
        "retrieval_hit_rate": _rate(ans["retrieval_hit"]),
        "refusal_accuracy_on_unanswerable": _rate(unans["refused"]),
        "false_refusal_rate_on_answerable": _rate(ans["refused"]),
        "avg_top_score_answerable": _rate(ans["top_score"]),
        "avg_top_score_unanswerable": _rate(unans["top_score"]),
        "avg_seconds_per_question": _rate(df["seconds"]),
    }
    if not retrieval_only:
        recall = ans["key_term_recall"].dropna()
        summary.update({
            "avg_key_term_recall": _rate(recall),
            "fully_correct_rate": None if recall.empty else round(float((recall == 1.0).mean()), 3),
            "citation_validity_rate": _rate(df["citations_valid"]),
        })
    return summary


def print_report(df: pd.DataFrame, summary: dict) -> None:
    print("\n=== SUMMARY ===")
    for key, value in summary.items():
        print(f"  {key:<36} {value}")
    problems = []
    for _, r in df.iterrows():
        if r["answerable"]:
            if r["retrieval_hit"] is False:
                problems.append(("RETRIEVAL MISS", r["question"]))
            if r["refused"]:
                problems.append(("FALSE REFUSAL", r["question"]))
            if r["key_term_recall"] is not None and r["key_term_recall"] < 1.0 and not r["refused"]:
                problems.append(("MISSING KEY TERMS", r["question"]))
        elif not r["refused"]:
            problems.append(("SHOULD HAVE REFUSED", r["question"]))
    print(f"\n=== QUESTIONS TO INSPECT ({len(problems)}) ===")
    for kind, question in problems:
        print(f"  {kind:<20} {question[:90]}")


def log_to_mlflow(summary: dict, params: dict, results_path: Path) -> None:
    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit("MLflow is not installed. Run:  pip install -r requirements-extra.txt") from exc
    mlflow.set_tracking_uri(f"sqlite:///{(config.PROJECT_DIR / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("rag-assistant")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(results_path))


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG assistant on your question set.")
    parser.add_argument("--questions", default=str(config.EVAL_DIR / "eval_questions.csv"))
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--min-similarity", type=float)
    parser.add_argument("--page-tolerance", type=int, default=1,
                        help="count a retrieval hit if the page is within this many pages (default 1)")
    parser.add_argument("--mlflow", action="store_true", help="also log this run to MLflow")
    args = parser.parse_args()

    rows = load_eval_table(args.questions)
    if args.limit:
        rows = rows[:args.limit]
    pipeline = build_pipeline(top_k=args.top_k, min_similarity=args.min_similarity)
    print(f"Evaluating {len(rows)} questions "
          f"({'retrieval only' if args.retrieval_only else 'full, with the language model'})...")

    df = evaluate_rows(rows, pipeline, args.retrieval_only, args.page_tolerance)
    summary = summarize(df, args.retrieval_only)
    print_report(df, summary)

    results_dir = config.EVAL_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "retrieval" if args.retrieval_only else "full"
    results_path = results_dir / f"results_{mode}_{stamp}.csv"
    df.to_csv(results_path, index=False)

    params = {"mode": mode, "chat_model": config.CHAT_MODEL, "embed_model": config.EMBED_MODEL,
              "chunk_size": pipeline.store.meta.get("chunk_size"), "overlap": pipeline.store.meta.get("overlap"),
              "top_k": pipeline.top_k, "min_similarity": pipeline.min_similarity,
              "page_tolerance": args.page_tolerance, "doc_prefix_used": bool(config.DOC_PREFIX)}
    latest = {"timestamp": stamp, "params": params, "summary": summary}
    (config.EVAL_DIR / f"latest_summary_{mode}.json").write_text(json.dumps(latest, indent=2))
    print(f"\nDetailed results: {results_path}")
    print(f"Summary saved to: eval/latest_summary_{mode}.json")
    if args.mlflow:
        log_to_mlflow(summary, params, results_path)
        print("Logged to MLflow:  mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
