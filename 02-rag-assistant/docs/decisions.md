# Design decisions

Short notes on *why* it is built this way. **Rewrite each in your own words once you understand it.**

## 1. Everything runs locally with Ollama
**Why:** free, private (documents never leave the machine), and reproducible.
**Trade-off:** small models are slower and less accurate than hosted ones. The model sits behind a tiny
interface (`Embedder`, `LLM` in `clients.py`), so a hosted model can be swapped in later without touching the pipeline.

## 2. Ollama also provides the embeddings
**Why:** one tool to install, small download (nomic-embed-text is ~274 MB), no heavy ML libraries.
**Trade-off:** an index is tied to the embedding model that built it. The index records the model name and the
app refuses to mix them (the same idea as the scikit-learn version check in Project 1).

## 3. A plain NumPy vector store
**Why:** for a few hundred or thousand chunks, exact cosine search is instant, dependency-free, and easy to understand.
**Trade-off:** it will not scale to millions of chunks. The `VectorStore` class is the only place that would change.

## 4. Chunks of about 900 characters with 150 overlap, tagged with document and page
**Why:** small enough to be specific, big enough to hold a full idea; overlap stops answers being cut in half;
page tags make citations possible. **Treat these numbers as hypotheses and test them** (see the experiments).

## 5. The model must cite sources and may refuse
**Why:** an answer you cannot trace is not trustworthy. A similarity threshold refuses before calling the model at all
when nothing relevant was retrieved, which is cheaper and safer.
**Trade-off:** too strict a threshold causes false refusals. It is tuned on the evaluation set, not guessed.

## 6. Evaluate retrieval and generation separately
**Why:** when an answer is wrong you need to know whether search failed (wrong excerpts) or the model failed
(right excerpts, wrong answer). `--retrieval-only` also gives fast feedback on a slow machine.

## 7. Question set includes questions the documents cannot answer
**Why:** a system that never says "I don't know" will invent things. Measuring refusal is part of measuring quality.

## 8. Tests use fake models
**Why:** tests and CI must be fast and must not need a 2 GB model. The fakes verify the logic around the model
(chunking, search, citations, evaluation maths, API), not the model's intelligence.
