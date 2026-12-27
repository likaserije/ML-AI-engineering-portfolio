"""Splitting page text into overlapping chunks that each remember their source page."""

import re
from dataclasses import dataclass

from . import config
from .documents import Page


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    page: int
    text: str


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    """Cut one very long block into pieces, preferring to break at a space."""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def split_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paragraphs = [p for p in paragraphs if p]

    chunks, current = [], ""
    for para in paragraphs:
        if len(para) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(para, size, overlap))
        elif not current:
            current = para
        elif len(current) + 1 + len(para) <= size:
            current += " " + para
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            candidate = f"{tail} {para}".strip()
            current = candidate if len(candidate) <= size else para
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: list[Page], size: int = config.CHUNK_SIZE,
                overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    chunks = []
    for page in pages:
        for i, text in enumerate(split_text(page.text, size, overlap)):
            if len(text) >= config.MIN_CHUNK_CHARS:
                chunks.append(Chunk(f"{page.doc}::p{page.page}::c{i}", page.doc, page.page, text))
    return chunks
