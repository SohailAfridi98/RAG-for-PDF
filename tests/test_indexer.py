"""Offline unit tests for PDF text cleaning, chunking, and BM25 tokenization."""

from rag_pdf.indexer import chunk_pages, clean_page_text, tokenize_bm25


def test_clean_page_text_strips_running_header():
    raw = "CONSTITUTION OF PAKISTAN\n12\nFundamental   Rights\nArticle 9"
    assert clean_page_text(raw) == "12 Fundamental Rights Article 9"


def test_chunk_pages_preserves_page_numbers_and_overlap():
    words = [f"word{i}" for i in range(60)]
    pages = [(5, " ".join(words))]
    chunks = chunk_pages(pages, chunk_words=30, overlap=10)
    assert len(chunks) >= 2
    assert all(c.page == 5 for c in chunks)
    # Overlap check: chunk 1 starts at word20
    assert chunks[1].text.startswith("word20 ")


def test_tokenize_bm25_extracts_alphanumeric():
    assert tokenize_bm25("Article 175A: Supreme Court!") == ["article", "175a", "supreme", "court"]
