"""Application configuration and environment settings."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    """Central configuration for the RAG pipeline."""

    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "openrouter/auto")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "lightweight")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    collection_name: str = os.getenv("CHROMA_COLLECTION", "multi_source_rag")
    default_chunk_size: int = 500
    default_chunk_overlap: int = 100
    default_top_k: int = 5


settings = Settings()
