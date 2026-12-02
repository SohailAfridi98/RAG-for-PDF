"""Interactive Gradio Blocks GUI for the Constitution of Pakistan RAG assistant."""

import inspect
import os
import traceback
import gradio as gr

from rag_pdf.config import (
    CHUNK_OVERLAP,
    CHUNK_WORDS,
    EMBED_MODEL_ID,
    GEMINI_MODEL_ID,
    INDEX_DIR,
    PDF_PATH,
    RERANK_MODEL_ID,
    get_gemini_api_key,
)
from rag_pdf.indexer import build_or_load_index
from rag_pdf.retriever import HybridRAGPipeline

CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; margin: auto !important; }
.header-banner {
    background: linear-gradient(135deg, #064e3b 0%, #047857 100%);
    color: white;
    padding: 20px 24px;
    border-radius: 14px;
    margin-bottom: 12px;
}
.header-banner h1 { margin: 0 0 6px 0; font-size: 1.55rem; color: white; }
.header-banner p { margin: 0; opacity: 0.92; font-size: 0.95rem; }
.status-pill {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    margin-top: 10px;
}
"""

SAMPLE_QUESTIONS = [
    "What are the Fundamental Rights guaranteed under Part II?",
    "What is the procedure for a vote of no-confidence against the Prime Minister?",
    "How are Judges of the Supreme Court appointed under Article 175A?",
    "What are the qualifications to become President of Pakistan?",
]


def create_demo(pipeline: HybridRAGPipeline):
    """Build the Gradio Blocks UI bound to a HybridRAGPipeline."""

    def respond(message, history, top_k, temperature):
        history = history or []
        if not message or not str(message).strip():
            return "", history, "*Ask a question to inspect retrieved Constitutional passages.*"
        query = str(message).strip()
        try:
            answer, sources_md = pipeline.answer(query, top_k=int(top_k), temperature=float(temperature))
        except Exception as e:
            traceback.print_exc()
            answer = f"**Error:** {type(e).__name__}: {e}"
            sources_md = "*No sources retrieved due to an error.*"
        history = history + [
            {"role": "user", "content": query},
            {"role": "assistant", "content": answer},
        ]
        return "", history, sources_md

    chatbot_kwargs = {"height": 460, "show_label": False}
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chatbot_kwargs["type"] = "messages"

    theme = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate")

    with gr.Blocks(theme=theme, css=CUSTOM_CSS, title="Constitution of Pakistan — AI Legal Assistant") as demo:
        gr.HTML(f"""
            <div class="header-banner">
                <h1>Constitution of Pakistan — Hybrid RAG Assistant</h1>
                <p>Grounded constitutional Q&amp;A with page-level citations and live evidence inspection.</p>
                <div class="status-pill">
                    Indexed Chunks: {len(pipeline.chunks)} &nbsp;|&nbsp; Retriever: FAISS + BM25 + MiniLM Reranker &nbsp;|&nbsp; LLM: {pipeline.model_id}
                </div>
            </div>
        """)

        with gr.Row():
            with gr.Column(scale=1, min_width=270):
                gr.Markdown("### Retrieval Settings")
                top_k_slider = gr.Slider(
                    minimum=2, maximum=10, value=6, step=1,
                    label="Top-K Passages",
                    info="More passages improve coverage on broad questions.",
                )
                temp_slider = gr.Slider(
                    minimum=0.0, maximum=0.5, value=0.1, step=0.05,
                    label="Temperature",
                    info="Lower values keep answers strictly factual.",
                )
                gr.Markdown("### Quick Questions")
                sample_btns = [gr.Button(q, size="sm", variant="secondary") for q in SAMPLE_QUESTIONS]

            with gr.Column(scale=3):
                chatbot = gr.Chatbot(**chatbot_kwargs)
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask anything about the Constitution of Pakistan (e.g., Article 25A, Fundamental Rights, Senate elections)...",
                        show_label=False,
                        scale=5,
                        container=False,
                    )
                    send_btn = gr.Button("Ask", variant="primary", scale=1)
                    clear_btn = gr.Button("Clear", variant="stop", scale=1)

                with gr.Accordion("Retrieved Constitutional Sources (Evidence)", open=False):
                    sources_box = gr.Markdown("*Ask a question to view the exact PDF excerpts and page numbers used.*")

        send_btn.click(respond, inputs=[msg_box, chatbot, top_k_slider, temp_slider], outputs=[msg_box, chatbot, sources_box])
        msg_box.submit(respond, inputs=[msg_box, chatbot, top_k_slider, temp_slider], outputs=[msg_box, chatbot, sources_box])
        clear_btn.click(lambda: ("", [], "*Ask a question to view the exact PDF excerpts and page numbers used.*"), outputs=[msg_box, chatbot, sources_box])
        for btn, q_text in zip(sample_btns, SAMPLE_QUESTIONS):
            btn.click(
                lambda h, k, t, q=q_text: respond(q, h, k, t),
                inputs=[chatbot, top_k_slider, temp_slider],
                outputs=[msg_box, chatbot, sources_box],
            )
    return demo


def launch_app(pdf_path: str = PDF_PATH, index_dir: str = INDEX_DIR, share: bool = True, debug: bool = True):
    from google import genai
    from sentence_transformers import CrossEncoder, SentenceTransformer

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    api_key = get_gemini_api_key()
    embed_model = SentenceTransformer(EMBED_MODEL_ID, device="cpu")
    reranker = CrossEncoder(RERANK_MODEL_ID, device="cpu")
    faiss_index, bm25, chunks = build_or_load_index(
        pdf_path=pdf_path,
        index_dir=index_dir,
        embed_model=embed_model,
        chunk_words=CHUNK_WORDS,
        overlap=CHUNK_OVERLAP,
    )
    client = genai.Client(api_key=api_key)
    pipeline = HybridRAGPipeline(
        embed_model=embed_model,
        reranker=reranker,
        faiss_index=faiss_index,
        bm25=bm25,
        chunks=chunks,
        genai_client=client,
        model_id=GEMINI_MODEL_ID,
    )
    demo = create_demo(pipeline)
    demo.launch(share=share, debug=debug)


if __name__ == "__main__":
    launch_app(share=False, debug=True)
