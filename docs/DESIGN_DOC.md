# Design Document — `RAG-for-PDF`

## 1. Objective
Provide a fast, CPU-friendly, grounded Question-Answering system over the **Constitution of the Islamic Republic of Pakistan** (`pakistan_constitution.pdf`, 222 pages) with transparent page-level citations.

## 2. Retrieval & Reranking Pipeline
- **Chunking (`rag_pdf/indexer.py`):** Strips repetitive `CONSTITUTION OF PAKISTAN` headers via `PyMuPDF` and creates overlapping 260-word windows (`overlap=50`) tagged with exact PDF page numbers.
- **Hybrid Search (`rag_pdf/retriever.py`):** Dense semantic search (`BAAI/bge-small-en-v1.5` + `faiss-cpu`) is fused with sparse lexical search (`BM25Okapi`) using Reciprocal Rank Fusion (`k=60`) so both conceptual queries and exact citations (`Article 175A`, `Article 63A`) are recalled.
- **Cross-Encoder Reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks the top-16 fused candidates down to `top_k` (default `6`).

## 3. Grounding & CPU-First Execution
- **Generation:** `gemini-3.5-flash-lite` via `google-genai` runs with low temperature (`0.1`) and a strict system prompt requiring citations and prohibiting ungrounded speculation.
- **Persistence & Offline Testing:** FAISS indices are cached to `constitution_index/` on disk, and all core logic (`chunk_pages`, `reciprocal_rank_fusion`, `HybridRAGPipeline`) is decoupled from Colab/API calls for offline `pytest` verification.
