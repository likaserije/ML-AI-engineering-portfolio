"""Build the search index from the PDFs in data/docs/.

Run:  python -m src.ingest
"""

import argparse
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .chunking import chunk_pages
from .clients import Embedder, OllamaEmbedder
from .documents import extract_pages
from .store import VectorStore

BATCH_SIZE = 16


def build_index(docs_dir, index_dir, embedder: Embedder,
                chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP,
                progress=print) -> dict:
    pdfs = sorted(Path(docs_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {docs_dir}. Put your documents there first.")

    chunks, doc_info = [], []
    for pdf in pdfs:
        pages = extract_pages(pdf)
        doc_chunks = chunk_pages(pages, chunk_size, overlap)
        if not pages:
            progress(f"WARNING: no text found in {pdf.name} (is it a scanned image PDF?)")
        chunks.extend(doc_chunks)
        doc_info.append({"name": pdf.stem, "pages_with_text": len(pages), "chunks": len(doc_chunks),
                         "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()[:16]})
        progress(f"Read {pdf.name}: {len(pages)} pages -> {len(doc_chunks)} chunks")

    progress(f"Embedding {len(chunks)} chunks (this is the slow part)...")
    start, batches = time.time(), []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        batches.append(embedder.embed_documents([c.text for c in batch]))
        progress(f"  embedded {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")
    vectors = np.vstack(batches)

    meta = {
        "embed_model": config.EMBED_MODEL, "doc_prefix": config.DOC_PREFIX,
        "chunk_size": chunk_size, "overlap": overlap, "n_chunks": len(chunks),
        "dim": int(vectors.shape[1]), "docs": doc_info,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "embed_seconds": round(time.time() - start, 1),
    }
    VectorStore(chunks, vectors, meta).save(index_dir)
    progress(f"Done in {meta['embed_seconds']}s. Index saved to {index_dir}")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Build the document index.")
    parser.add_argument("--docs", default=str(config.DOCS_DIR))
    parser.add_argument("--index", default=str(config.INDEX_DIR))
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    args = parser.parse_args()
    build_index(args.docs, args.index, OllamaEmbedder(), args.chunk_size, args.overlap)


if __name__ == "__main__":
    main()
