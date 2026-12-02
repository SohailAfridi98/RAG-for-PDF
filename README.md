# RAG for PDF — Local Question Answering with LlamaIndex & Mistral-7B

[[https://colab.research.google.com/assets/colab-badge.svg]](https://colab.research.google.com/github/SohailAfridi98/RAG-for-PDF/blob/main/Rag_pdf.ipynb)

A **100% local, open-weights Retrieval-Augmented Generation (RAG)** pipeline for querying PDF documents without external LLM API keys, demonstrated on the **Constitution of Pakistan** (`pakistan_constitution.pdf`).

## Architecture

```mermaid
flowchart LR
    A[PDF Document<br/>pakistan_constitution.pdf] --> B[SimpleDirectoryReader<br/>pypdf]
    B --> C[Embeddings<br/>thenlper/gte-large]
    C --> D[VectorStoreIndex<br/>SimpleDocumentStore]
    E[User Query] --> F[LlamaIndex Query Engine]
    D --> F
    F --> G[Mistral-7B-Instruct-v0.1<br/>Q4_K_M GGUF via llama.cpp]
    G --> H[Grounded Answer]
