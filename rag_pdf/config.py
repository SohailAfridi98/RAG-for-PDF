"""Configuration constants and Gemini API key resolution."""

import os
from getpass import getpass
from typing import Optional

PDF_PATH = "pakistan_constitution.pdf"
INDEX_DIR = "constitution_index"

EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"

CHUNK_WORDS = 260
CHUNK_OVERLAP = 50


def get_gemini_api_key(prompt_if_missing: bool = True) -> Optional[str]:
    """Resolve GEMINI_API_KEY from environment, Colab Secrets, or interactive prompt."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        from google.colab import userdata

        key = userdata.get("GEMINI_API_KEY")
        if key:
            return key
    except Exception:
        pass
    if prompt_if_missing:
        return getpass("Enter your GEMINI_API_KEY: ")
    return None
