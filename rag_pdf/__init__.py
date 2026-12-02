"""Modular Hybrid RAG package for querying PDF documents."""

from rag_pdf.config import EMBED_MODEL_ID, GEMINI_MODEL_ID, RERANK_MODEL_ID
from rag_pdf.indexer import Chunk, clean_page_text, load_and_chunk_pdf, tokenize_bm25
from rag_pdf.retriever import HybridRAGPipeline, reciprocal_rank_fusion

__all__ = [
    "Chunk",
    "EMBED_MODEL_ID",
    "GEMINI_MODEL_ID",
    "HybridRAGPipeline",
    "RERANK_MODEL_ID",
    "clean_page_text",
    "load_and_chunk_pdf",
    "reciprocal_rank_fusion",
    "tokenize_bm25",
]
