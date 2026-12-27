from src.chunking import chunk_pages, split_text
from src.documents import Page, clean_text, extract_pages, load_documents


def test_clean_text_rejoins_hyphenated_words():
    assert clean_text("govern-\nance matters") == "governance matters"


def test_extract_pages_keeps_page_numbers(docs_dir):
    pages = extract_pages(docs_dir / "alpha-guide.pdf")
    assert [p.page for p in pages] == [1, 2]
    assert pages[0].doc == "alpha-guide"
    assert "governance" in pages[0].text.lower()


def test_load_documents_reads_every_pdf(docs_dir):
    assert {p.doc for p in load_documents(docs_dir)} == {"alpha-guide", "beta-profile"}


def test_chunks_respect_size_and_cover_all_words():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = split_text(text, size=300, overlap=50)
    assert all(len(c) <= 300 for c in chunks)
    joined = " ".join(chunks)
    assert all(f"word{i}" in joined for i in range(400))


def test_overlap_repeats_text_between_neighbours():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = split_text(text, size=200, overlap=60)
    assert len(chunks) > 2
    assert set(chunks[0].split()[-3:]) & set(chunks[1].split())


def test_chunks_keep_source_info_and_unique_ids():
    pages = [Page("doc", 7, "A sentence that is long enough to keep. " * 30)]
    chunks = chunk_pages(pages, size=300, overlap=40)
    assert all(c.doc == "doc" and c.page == 7 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_tiny_fragments_are_dropped():
    assert chunk_pages([Page("doc", 1, "12")], size=300, overlap=40) == []
