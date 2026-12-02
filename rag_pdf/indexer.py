"""PDF text extraction, chunking, and persistent FAISS + BM25 indexing."""

import os
import pickle
import re
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Chunk:
    text: str
    page: int


def clean_page_text(text: str) -> str:
    """Remove repetitive running headers and normalize whitespace."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and lines[0].upper() == "CONSTITUTION OF PAKISTAN":
        lines = lines[1:]
    cleaned = " ".join(lines)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize_bm25(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def chunk_pages(pages: List[Tuple[int, str]], chunk_words: int = 260, overlap: int = 50) -> List[Chunk]:
    """Split (page_number, raw_text) pairs into overlapping word chunks."""
    chunks: List[Chunk] = []
    step = max(1, chunk_words - overlap)
    for page_num, raw_text in pages:
        cleaned = clean_page_text(raw_text)
        if not cleaned:
            continue
        words = cleaned.split()
        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if len(window) < 20 and start > 0:
                continue
            chunks.append(Chunk(text=" ".join(window), page=page_num))
    return chunks


def load_and_chunk_pdf(pdf_path: str, chunk_words: int = 260, overlap: int = 50) -> List[Chunk]:
    """Extract text page-by-page with PyMuPDF and build overlapping chunks."""
    import fitz

    doc = fitz.open(pdf_path)
    pages = [(i + 1, doc[i].get_text("text")) for i in range(len(doc))]
    return chunk_pages(pages, chunk_words=chunk_words, overlap=overlap)


def build_or_load_index(
    pdf_path: str,
    index_dir: str,
    embed_model,
    chunk_words: int = 260,
    overlap: int = 50,
):
    """Build or reload cached FAISS index, BM25 index, and chunk list."""
    import faiss
    from rank_bm25 import BM25Okapi

    os.makedirs(index_dir, exist_ok=True)
    faiss_path = os.path.join(index_dir, "index.faiss")
    meta_path = os.path.join(index_dir, "chunks.pkl")

    if os.path.exists(faiss_path) and os.path.exists(meta_path):
        faiss_index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            chunks: List[Chunk] = pickle.load(f)
    else:
        chunks = load_and_chunk_pdf(pdf_path, chunk_words=chunk_words, overlap=overlap)
        embeddings = embed_model.encode(
            [c.text for c in chunks],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")
        faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        faiss_index.add(embeddings)
        faiss.write_index(faiss_index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(chunks, f)

    bm25 = BM25Okapi([tokenize_bm25(c.text) for c in chunks])
    return faiss_index, bm25, chunks
