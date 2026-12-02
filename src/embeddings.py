"""Embedding generation with lightweight low-RAM backend and optional SentenceTransformers."""

import logging
from typing import Optional

from sklearn.feature_extraction.text import HashingVectorizer

from src.config import settings

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Generates normalized 384-dim embeddings without exceeding 512MB RAM limits."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        backend: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model
        self.backend = (backend or settings.embedding_backend).lower().strip()
        self._st_model = None
        self._vectorizer = HashingVectorizer(
            n_features=384,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )

    def _load_st(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer '%s'...", self.model_name)
            self._st_model = SentenceTransformer(self.model_name)
        return self._st_model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate dense L2-normalized embeddings for a list of strings."""
        if not texts:
            return []

        if self.backend == "sentence-transformers":
            try:
                model = self._load_st()
                vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
                return vectors.tolist()
            except ImportError:
                logger.warning("sentence-transformers not installed; using lightweight embeddings.")

        matrix = self._vectorizer.transform(texts)
        return matrix.toarray().tolist()

    def embed_query(self, query: str) -> list[float]:
        """Generate a dense embedding for a single query string."""
        return self.embed_texts([query])[0]
