# Project 2: Document Q&A Assistant (RAG) with Measured Accuracy

![CI](https://github.com/likaserije/ml-ai-engineering-portfolio/actions/workflows/ci-rag.yml/badge.svg)

> 

## The problem
Teams rely on long, dense documents—such as compliance frameworks, legal policies, and internal onboarding handbooks—where manually searching hundreds of pages slows down daily work and onboarding. Because decisions in regulated or policy-driven domains carry real legal and operational risk, answers must be traceable to exact source pages so users can verify accuracy, audit compliance, and trust that the AI did not hallucinate.

## What this project demonstrates
- **Retrieval-augmented generation (RAG)** with citations, running **fully locally and free** (Ollama)
- A **guardrail**: the assistant refuses when the documents don't contain the answer
- A **measured evaluation** on a hand-written question set: retrieval hit rate, refusal accuracy,
  answer correctness, and citation validity
- **Experiments** comparing chunk size, number of retrieved excerpts, prompts and models
- Clean, swappable design (the model provider is isolated behind a small interface) and automated tests

## Documents used
Two NIST documents chosen:
NIST AI Risk Management Framework (AI RMF 1.0): nist-ai-rmf-1.0.pdf
NIST AI RMF: Generative Artificial Intelligence Profile: nist-ai-600-1-genai-profile.pdf


## Architecture
```mermaid
flowchart LR
    A[PDFs] --> B[Extract text by page]
    B --> C[Chunk with overlap]
    C --> D[Embed chunks<br/>nomic-embed-text]
    D --> E[(Vector store<br/>NumPy, cosine search)]
    Q[Question] --> F[Embed question]
    F --> G[Top-k similar chunks]
    E --> G
    G --> H{Similar enough?}
    H -- no --> R[Refuse]
    H -- yes --> I[llama3.2:3b answers<br/>from excerpts only, with citations]
    I --> J[Answer + sources]
```

## Results
  n_questions                          3
  n_answerable                         3
  n_unanswerable                       0
  retrieval_hit_rate                   1.0
  refusal_accuracy_on_unanswerable     None
  false_refusal_rate_on_answerable     0.333
  avg_top_score_answerable             0.804
  avg_top_score_unanswerable           None
  avg_seconds_per_question             16.867
  avg_key_term_recall                  0.667
  fully_correct_rate                   0.667
  citation_validity_rate               0.0

Failure Analysis Table 

1	What are the four core functions of the NIST AI RMF?	citation	The answer itself is 100% accurate (key_term_recall = 1.0), but the 3B model wrote [document, p.8] instead of the actual filename [nist-ai-rmf-1.0, p.8]. Update the system prompt to replace abstract placeholders ([document, p.X]) with a concrete example ([nist-ai-rmf-1.0, p.25]) and pass each chunk's exact source name clearly in the context header.
2	Which AI RMF function is cross-cutting and infused throughout all other functions?	citation	The answer is accurate (key_term_recall = 1.0), but the model cited the chunk index [2, p.25] instead of the document filename [nist-ai-rmf-1.0, p.25]. Explicitly instruct the LLM in the prompt to use the document filename (not chunk numbers) inside brackets.
3	What are the seven characteristics of trustworthy AI systems in AI RMF 1.0?	refusal (driven by PDF diagram extraction)	Vector search retrieved p.17 (top_score = 0.8404), but p.17 presents the 7 characteristics inside a graphic diagram whose extracted text is incomplete, causing the model to falsely abstain ("I don't know"). Increase TOP_K from 4 to 6 (or 8) so the surrounding prose sections (pp. 17–23) are also retrieved, or add a small text summary/table extraction step during ingestion.

## Experiments

| Experiment / Change | What Happened | What I Learned |
|---|---|---|
| **1. Citation prompt & context header format** (`[document, p.N]` placeholder + `[1]` chunk prefixes → concrete `[nist-ai-rmf-1.0, p.25]` example + `Excerpt [doc, p.N]:`) | `citation_validity_rate` jumped from **0.000 → 1.000** (100%). | Small 3B models (`llama3.2:3b`) copy abstract placeholders (`[document, p.8]`) or chunk indices (`[2, p.25]`) literally; showing a concrete example and matching the header format eliminates citation errors. |
| **2. Increase `TOP_K` (`4 → 6`)** | Eliminated the false refusal on multi-part list questions (e.g., the 7 trustworthy AI characteristics on `p.17` diagram), keeping `false_refusal_rate_on_answerable` at **0.067** (1/15). | When key information lives inside a PDF diagram with sparse extracted text, retrieving 2 extra chunks pulls in surrounding prose explanations so the LLM doesn't falsely abstain. |
| **3. Embedding task prefixes (`USE_PREFIX=1` vs. `USE_PREFIX=0` on `nomic-embed-text`)** | Removing `search_query:` / `search_document:` kept `retrieval_hit_rate` at **0.867**, but dropped `avg_top_score_answerable` (`0.777 → 0.759`) and narrowed the answerable vs. unanswerable score gap (`0.076 → 0.067`). | `nomic-embed-text` was trained asymmetrically; keeping task prefixes produces higher similarity confidence and wider separation for threshold guardrails at zero extra cost. |
| **4. Smaller chat model (`llama3.2:3b` → `llama3.2:1b`)** | Latency dropped **~30%** (`22.9s → 16.2s` on CPU) and unanswerable refusal stayed at **1.000** (5/5), **but** `citation_validity_rate` collapsed from **1.000 → 0.214**. | While `1b` is faster and obeys basic refusal rules, it loses instruction-following precision for strict `[doc, p.N]` citations—making `llama3.2:3b` essential for traceable compliance answers. |
| **5. Evaluation label audit (`eval_questions.csv` page offsets & `key_terms` stems)** | `retrieval_hit_rate` rose from **0.800 → 0.933** (14/15) and `fully_correct_rate` rose from **0.533 → 0.867** (13/15) once overly strict keyword stems and -1 PDF page offsets were corrected. | Keyword evaluation is brittle—inspecting the actual generated answers separated false label failures (4/7 flagged rows were already right) from genuine retrieval/generation errors. |


## What went wrong and how I diagnosed it

1. **Invalid citation formatting (`[document, p.8]` and `[2, p.25]`) — Generation / Prompting failure**
   * **Diagnosis:** In my initial full evaluation, `citation_validity_rate` was `0.0` even though the model's answers were factually right. Inspecting the output CSV showed `llama3.2:3b` literally copying the prompt's placeholder (`[document, p.8]`) or the chunk's list index (`[2, p.25]`) instead of the PDF filename.
   * **Fix:** Replaced the abstract placeholder in `SYSTEM_PROMPT` with a concrete example (`[nist-ai-rmf-1.0, p.25]`) and formatted excerpt headers directly as `Excerpt [doc, p.N]:` instead of `[1] Source: ...`. Citation validity jumped from **0.000 to 1.000**.

2. **Missing count of unique Generative AI risks (`"How many unique Generative AI risks..."`) — Retrieval failure**
   * **Diagnosis:** The assistant replied `"I don't know"`, and checking the retrieved chunks confirmed that vector search never pulled `p.11–12` (the Section 2 overview listing the 12 risks), returning only cover/TOC pages (`p.1`, `p.2`, `p.6`).
   * **Root cause:** Pure dense vector search struggles with counting/aggregation queries where the question shares general vocabulary with overview pages rather than specific risk descriptions. In production, adding hybrid search (BM25 keyword + vector similarity) or section-level metadata summaries would resolve this.

3. **False `MISSING KEY TERMS` flags on accurate answers (e.g., *Map* and *Manage* functions) — Labelling mistake**
   * **Diagnosis:** Four questions were flagged as failures despite valid citations and correct explanations. Reading the generated answers showed the LLM used valid synonyms (e.g., *"prioritize, respond to, and manage AI risks"* instead of my required stem `recover` for the Manage function, and `p.12` instead of `p.15` for homogenization).
   * **Fix:** Updated the overly rigid `key_terms` stems and corrected -1 PDF page offsets in `eval_questions.csv`, bringing `fully_correct_rate` from **0.533 to 0.867** and `retrieval_hit_rate` from **0.800 to 0.933**.


## How to run
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# put your PDFs in data\docs\
python -m src.ingest                        # build the index
python -m src.ask "Your question here"      # ask from the command line
python -m src.evaluate --retrieval-only     # fast evaluation of search
python -m src.evaluate                      # full evaluation (slow on CPU)
uvicorn src.api:app                         # chat page at http://127.0.0.1:8000
pytest                                      # tests (no Ollama needed)
```

## Design decisions
See [docs/decisions.md](docs/decisions.md).

## Limitations

* **Small local LLM constraints:** Running `llama3.2:3b` locally on CPU keeps the system free and private, but a 3B model occasionally confuses concepts across retrieved chunks (e.g., citing `"prompt injection"` instead of `"confabulation"`), struggles with counting across sections, and has ~23s latency per query.
* **Small evaluation set and crude keyword scoring:** The benchmark covers only 20 questions across two NIST documents, and substring `key_terms` matching cannot verify full semantic accuracy or catch subtle nuances that an LLM-as-a-judge or human review would spot.
* **PDF extraction artifacts:** Standard PDF text extraction flattens multi-column layouts, tables, and embedded diagrams (such as the seven trustworthy AI characteristics chart on p. 17 of `NIST AI 100-1`), which can degrade chunk readability and retrieval accuracy without layout-aware parsing or OCR.
* **Brute-force exact vector search:** Computing exact cosine similarity in memory works cleanly for hundreds of chunks from two PDFs, but would not scale to millions of enterprise documents without an approximate nearest-neighbor (ANN) vector index (such as FAISS, HNSW, or pgvector) and hybrid keyword search (BM25).
* **No indirect prompt-injection defenses:** Retrieved document chunks are injected directly into the LLM prompt without sanitization or trust boundaries, meaning malicious instructions hidden inside untrusted PDFs could potentially hijack the model's output.

