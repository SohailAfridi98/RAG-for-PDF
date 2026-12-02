"""Hybrid retrieval (FAISS + BM25 + RRF + Cross-Encoder) and Gemini generation."""

from typing import Dict, List, Tuple
import numpy as np

from rag_pdf.config import GEMINI_MODEL_ID
from rag_pdf.indexer import Chunk, tokenize_bm25


def reciprocal_rank_fusion(
    dense_ids: List[int],
    sparse_ids: List[int],
    k: int = 60,
) -> List[int]:
    """Fuse dense and sparse ranked indices using Reciprocal Rank Fusion."""
    dense_rank = {int(idx): rank for rank, idx in enumerate(dense_ids) if idx >= 0}
    sparse_rank = {int(idx): rank for rank, idx in enumerate(sparse_ids) if idx >= 0}

    rrf_scores: Dict[int, float] = {}
    for idx in set(dense_rank) | set(sparse_rank):
        score = 0.0
        if idx in dense_rank:
            score += 1.0 / (k + dense_rank[idx])
        if idx in sparse_rank:
            score += 1.0 / (k + sparse_rank[idx])
        rrf_scores[idx] = score

    return sorted(rrf_scores, key=rrf_scores.get, reverse=True)


class HybridRAGPipeline:
    """Coordinates hybrid retrieval, cross-encoder reranking, and Gemini QA."""

    def __init__(self, embed_model, reranker, faiss_index, bm25, chunks: List[Chunk], genai_client, model_id: str = GEMINI_MODEL_ID):
        self.embed_model = embed_model
        self.reranker = reranker
        self.faiss_index = faiss_index
        self.bm25 = bm25
        self.chunks = chunks
        self.client = genai_client
        self.model_id = model_id

    def retrieve(self, query: str, top_k: int = 6, candidate_k: int = 16) -> List[Chunk]:
        q_emb = self.embed_model.encode([query], normalize_embeddings=True).astype("float32")
        _, dense_ids = self.faiss_index.search(q_emb, candidate_k)

        bm25_scores = self.bm25.get_scores(tokenize_bm25(query))
        sparse_ids = np.argsort(bm25_scores)[::-1][:candidate_k]

        fused_ids = reciprocal_rank_fusion(list(dense_ids[0]), list(sparse_ids))[:candidate_k]
        pairs = [(query, self.chunks[idx].text) for idx in fused_ids]
        rerank_scores = self.reranker.predict(pairs)

        reranked = [
            self.chunks[idx]
            for idx, _ in sorted(zip(fused_ids, rerank_scores), key=lambda x: x[1], reverse=True)
        ]
        return reranked[:top_k]

    def answer(self, query: str, top_k: int = 6, temperature: float = 0.1) -> Tuple[str, str]:
        from google.genai import types

        retrieved = self.retrieve(query, top_k=top_k)
        context = "\n\n".join(f"[PDF Page {c.page}] {c.text}" for c in retrieved)

        response = self.client.models.generate_content(
            model=self.model_id,
            contents=f"Context:\n{context}\n\nQuestion: {query}",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a precise legal assistant for the Constitution of the Islamic Republic of Pakistan. "
                    "Answer strictly using the provided context excerpts. Cite exact Article numbers and PDF page numbers when mentioned. "
                    "If the answer is not in the context, say so clearly without guessing."
                ),
                temperature=temperature,
                max_output_tokens=2048,
            ),
        )
        reply = (response.text or "").strip()

        pages: List[str] = []
        sources_md: List[str] = []
        for i, c in enumerate(retrieved, 1):
            if str(c.page) not in pages:
                pages.append(str(c.page))
            excerpt = c.text[:350] + ("..." if len(c.text) > 350 else "")
            sources_md.append(f"**[{i}] PDF Page {c.page}**\n> {excerpt}")

        if pages:
            reply += f"\n\n**Cited PDF Pages:** {', '.join(pages)}"
        return reply, "\n\n".join(sources_md)
