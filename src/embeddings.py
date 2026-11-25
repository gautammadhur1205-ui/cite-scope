"""Embedding generation using SentenceTransformers."""

import logging
from typing import Optional

from src.config import settings

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Lazy-loaded SentenceTransformer embedding wrapper."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model '%s'...", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate dense embeddings for a list of strings."""
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Generate a dense embedding for a single query string."""
        return self.embed_texts([query])[0]
