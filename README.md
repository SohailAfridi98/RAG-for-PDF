# Constitution of Pakistan — Hybrid RAG Chatbot

[Open In Colab](https://www.google.com/search?q=https://colab.research.google.com/github/SohailAfridi98/RAG-for-PDF/blob/main/Rag_pdf.ipynb)

A fast, lightweight **Hybrid Retrieval-Augmented Generation (RAG)** chatbot for querying the **Constitution of the Islamic Republic of Pakistan** (`pakistan_constitution.pdf`, 222 pages) through a **Gradio** web interface—designed to run smoothly on a **standard CPU Google Colab runtime** with no GPU required.

## Why This Architecture?

- **CPU-Friendly Local Retrieval:** Extracts text with `PyMuPDF`, embeds with `BAAI/bge-small-en-v1.5` (~133 MB), and combines **FAISS** semantic search with **BM25** (`rank-bm25`) via Reciprocal Rank Fusion (RRF) so both conceptual questions and exact legal citations (e.g., *Article 175A*, *Article 63A*) match reliably.
- **Cross-Encoder Reranking:** Reranks the top 12 hybrid candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB) to pass only the top 4 highest-precision passages to the generator.
- **Fast Grounded Generation:** Uses the **Gemini API** (`google-genai`, `gemini-3.5-flash-lite`) for fast, high-accuracy answers without requiring a GPU backend.
- **Page-Level Citations & Persistence:** Caches the FAISS index and chunks to disk and attaches exact PDF page numbers to every answer.

## Architecture

```mermaid
flowchart LR
    A[pakistan_constitution.pdf<br/>222 Pages] --> B[PyMuPDF Extraction<br/>& Overlapping Chunks]
    B --> C[FAISS Dense Index<br/>BAAI/bge-small-en-v1.5]
    B --> D[BM25 Sparse Index<br/>rank-bm25]
    E[User Query<br/>Gradio Chat GUI] --> C
    E --> D
    C --> F[Reciprocal Rank Fusion<br/>Top 12 Candidates]
    D --> F
    F --> G[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]
    G --> H[Gemini API<br/>gemini-3.5-flash-lite]
    H --> I[Answer + PDF Page Citations]
```

## Tech Stack

| Component | Implementation |
|---|---|
| **PDF Parsing** | `PyMuPDF` (`fitz`) |
| **Dense Embeddings** | [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) + `faiss-cpu` |
| **Sparse Retrieval** | `rank-bm25` (`BM25Okapi`) + Reciprocal Rank Fusion |
| **Reranker** | [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) |
| **LLM** | Gemini API (`google-genai`, `gemini-3.5-flash-lite`) |
| **Frontend GUI** | `gradio` (`gr.ChatInterface`) |
| **Environment** | Google Colab (Standard CPU Runtime) |

## Quickstart (Google Colab)

1. Click the **Open in Colab** badge above (standard **CPU** runtime works out of the box—no GPU needed).
2. Add your `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/) to **Colab Secrets** (key icon in the left sidebar) or enter it when prompted in Section 2.
3. Run **Sections 1–2** to install dependencies and upload `pakistan_constitution.pdf` if not already in `/content/`.
4. Run **Sections 3–5** to build (or reload) the cached FAISS + BM25 index and initialize the Gemini generator.
5. Run **Section 6** to launch the **Gradio Chatbot GUI** inline in Colab (and via a public `gradio.live` link).

## Example Questions

- *"What are the Fundamental Rights guaranteed under Part II?"*
- *"What is the procedure for a vote of no-confidence against the Prime Minister?"*
- *"How are Judges of the Supreme Court appointed under Article 175A?"*
- *"What are the qualifications to become President of Pakistan?"*

## Repository Structure

```text
├── Rag_pdf.ipynb               # CPU-ready Colab notebook (Hybrid RAG + Cross-Encoder + Gemini + Gradio GUI)
├── pakistan_constitution.pdf   # Constitution of the Islamic Republic of Pakistan (222 pages)
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```
