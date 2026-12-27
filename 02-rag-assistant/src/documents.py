"""Reading PDFs into clean, page-tagged text."""

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    doc: str     # file name without ".pdf"
    page: int    # the page number your PDF viewer shows (1 = first page)
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)   # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path) -> list[Page]:
    pdf_path = Path(pdf_path)
    reader = PdfReader(str(pdf_path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(Page(pdf_path.stem, number, text))
    return pages


def load_documents(docs_dir) -> list[Page]:
    pdfs = sorted(Path(docs_dir).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {docs_dir}. Put your documents there first.")
    pages = []
    for pdf in pdfs:
        pages.extend(extract_pages(pdf))
    return pages
