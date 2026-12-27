"""Central settings. Most can be overridden with environment variables,
which makes experiments easy (no code edits needed)."""

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_DIR / "data" / "docs"
INDEX_DIR = PROJECT_DIR / "data" / "index"
EVAL_DIR = PROJECT_DIR / "eval"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# nomic-embed-text was trained with these task prefixes; other models don't use them.
_USE_PREFIX = "nomic" in EMBED_MODEL.lower() and os.environ.get("USE_PREFIX", "1") == "1"
DOC_PREFIX = "search_document: " if _USE_PREFIX else ""
QUERY_PREFIX = "search_query: " if _USE_PREFIX else ""

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 900))        # characters per chunk
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 150))  # characters shared between chunks
MIN_CHUNK_CHARS = 40                                       # drop tiny fragments (page numbers, headers)
TOP_K = int(os.environ.get("TOP_K", 6))                    # excerpts given to the model
MIN_SIMILARITY = float(os.environ.get("MIN_SIMILARITY", 0.0))  # below this, refuse without calling the model

NUM_CTX = int(os.environ.get("NUM_CTX", 4096))             # model context window (tokens)
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", 900))  # seconds; CPU models are slow

REFUSAL = "I don't know based on the provided documents."
