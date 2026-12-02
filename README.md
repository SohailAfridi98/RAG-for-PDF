# Constitution of Pakistan — Modular Hybrid RAG Chatbot

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SohailAfridi98/RAG-for-PDF/blob/main/Rag_pdf.ipynb)

A modular, CPU-ready **Hybrid Retrieval-Augmented Generation (RAG)** assistant for querying the **Constitution of the Islamic Republic of Pakistan** (`pakistan_constitution.pdf`, 222 pages) through an interactive **Gradio** web interface—with offline `pytest` verification and zero GPU required.

## Key Features

- **Hybrid Retrieval (FAISS + BM25 + RRF):** Combines dense semantic search (`BAAI/bge-small-en-v1.5`) with sparse keyword matching (`BM25Okapi`) via Reciprocal Rank Fusion so both conceptual questions and exact citations (*Article 175A*, *Article 63A*) are retrieved reliably.
- **Cross-Encoder Reranking:** Reranks the top 16 hybrid candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` to surface the highest-precision passages.
- **Interactive Gradio `Blocks` GUI:** Features live **Top-K** and **Temperature** sliders, one-click sample questions, and a collapsible **Retrieved Constitutional Sources** evidence panel.
- **Offline `pytest` Suite:** Tests text cleaning, overlapping chunking, RRF fusion, and the RAG pipeline using deterministic mocks without API calls.

## Architecture

```mermaid
flowchart LR
    A[pakistan_constitution.pdf<br/>222 Pages] --> B[PyMuPDF Indexer<br/>rag_pdf/indexer.py]
    B --> C[FAISS Dense Index<br/>BAAI/bge-small-en-v1.5]
    B --> D[BM25 Sparse Index<br/>rank-bm25]
    E[User Query<br/>Gradio Blocks GUI] --> C
    E --> D
    C --> F[Reciprocal Rank Fusion<br/>Top 16 Candidates]
    D --> F
    F --> G[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    G --> H[Gemini API<br/>gemini-3.5-flash-lite]
    H --> I[Grounded Answer +<br/>Source Evidence Panel]
```

## Quickstart

### Option 1: Google Colab (Recommended)
1. Click the **Open in Colab** badge above (standard **CPU** runtime works out of the box).
2. Add your `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/) to **Colab Secrets** (or enter it when prompted).
3. Run the cells to install dependencies, execute `pytest -v`, and launch the Gradio GUI.

### Option 2: Local Setup
```bash
git clone https://github.com/SohailAfridi98/RAG-for-PDF.git
cd RAG-for-PDF
pip install -r requirements.txt
pytest -v
python -m rag_pdf.app
```

## Repository Structure

```text
├── rag_pdf/
│   ├── __init__.py
│   ├── config.py                  # Model IDs, chunk config & API key resolver
│   ├── indexer.py                 # PyMuPDF extraction, chunking & FAISS/BM25 cache
│   ├── retriever.py               # RRF hybrid retrieval, reranking & Gemini QA
│   └── app.py                     # Interactive Gradio Blocks GUI
├── tests/
│   ├── test_indexer.py            # Offline unit tests for PDF cleaning & chunking
│   └── test_retriever.py          # Offline unit tests for RRF & mocked RAG pipeline
├── docs/
│   └── DESIGN_DOC.md              # Architecture & engineering design notes
├── Rag_pdf.ipynb                  # Thin Colab testbench (pytest + Gradio)
├── pakistan_constitution.pdf      # Constitution of the Islamic Republic of Pakistan
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```
