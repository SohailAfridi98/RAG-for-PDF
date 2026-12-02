"""Offline unit tests for Reciprocal Rank Fusion and HybridRAGPipeline."""

from types import SimpleNamespace
import numpy as np

from rag_pdf.indexer import Chunk
from rag_pdf.retriever import HybridRAGPipeline, reciprocal_rank_fusion


def test_reciprocal_rank_fusion_boosts_shared_candidates():
    # Index 2 appears at rank 0 in both dense and sparse -> should win
    fused = reciprocal_rank_fusion(dense_ids=[2, 0, 1], sparse_ids=[2, 3, 0])
    assert fused[0] == 2


def test_hybrid_pipeline_retrieve_and_answer_mocked():
    chunks = [
        Chunk(text="Article 9 guarantees security of person.", page=18),
        Chunk(text="Article 10 covers safeguards as to arrest.", page=18),
        Chunk(text="Article 251 states Urdu is the national language.", page=160),
    ]

    class FakeEmbedder:
        def encode(self, texts, normalize_embeddings=True):
            return np.zeros((len(texts), 4), dtype="float32")

    class FakeFaiss:
        def search(self, q_emb, k):
            return np.zeros((1, 3)), np.array([[2, 0, 1]])

    class FakeBM25:
        def get_scores(self, tokens):
            return np.array([0.1, 0.2, 0.9])

    class FakeReranker:
        def predict(self, pairs):
            # Score Article 251 highest
            return [0.95 if "251" in text else 0.1 for _, text in pairs]

    class FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text="Urdu is the national language (Article 251).")

    fake_client = SimpleNamespace(models=FakeModels())
    pipeline = HybridRAGPipeline(
        embed_model=FakeEmbedder(),
        reranker=FakeReranker(),
        faiss_index=FakeFaiss(),
        bm25=FakeBM25(),
        chunks=chunks,
        genai_client=fake_client,
    )

    # Test retrieval + answer without network or API calls
    import sys
    fake_types = SimpleNamespace(GenerateContentConfig=lambda **kw: kw)
    sys.modules.setdefault("google", SimpleNamespace())
    sys.modules["google.genai"] = SimpleNamespace(types=fake_types)

    reply, sources_md = pipeline.answer("What is the national language?", top_k=2)
    assert "Article 251" in reply
    assert "Cited PDF Pages:" in reply
    assert "PDF Page 160" in sources_md
