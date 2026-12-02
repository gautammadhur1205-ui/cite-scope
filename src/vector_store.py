"""ChromaDB vector store wrapper with metadata filtering."""

import logging
from typing import Any, Optional

import chromadb

from src.chunking import Chunk
from src.config import settings
from src.embeddings import EmbeddingModel

logger = logging.getLogger(__name__)


class VectorStore:
    """Persistent or in-memory ChromaDB collection wrapper."""

    def __init__(
        self,
        persist_dir: Optional[str] = settings.chroma_persist_dir,
        collection_name: str = settings.collection_name,
        embedder: Optional[EmbeddingModel] = None,
        in_memory: bool = False,
    ) -> None:
        self.collection_name = collection_name
        self.embedder = embedder or EmbeddingModel()

        if in_memory or not persist_dir:
            self.client = chromadb.Client()
        else:
            self.client = chromadb.PersistentClient(path=persist_dir)

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 100) -> int:
        """Embed and upsert chunks into ChromaDB in memory-safe batches."""
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            ids = [c.chunk_id for c in batch]
            metadatas = [
                {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in c.metadata.items()}
                for c in batch
            ]
            embeddings = self.embedder.embed_texts(texts)

            self.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        logger.info("Upserted %d chunks into '%s'", len(chunks), self.collection_name)
        return len(chunks)

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        where: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        """Run dense vector similarity search with optional metadata filtering."""
        total = self.collection.count()
        if total == 0:
            return []

        query_embedding = self.embedder.embed_query(query_text)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        res = self.collection.query(**kwargs)
        results: list[dict[str, Any]] = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            results.append(
                {
                    "chunk_id": cid,
                    "text": doc,
                    "metadata": meta or {},
                    "score": round(1.0 - float(dist), 4),
                }
            )
        return results

    def get_all_documents(self, where: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        """Return all stored chunks (optionally filtered by metadata)."""
        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if where:
            kwargs["where"] = where
        res = self.collection.get(**kwargs)
        items: list[dict[str, Any]] = []
        for cid, doc, meta in zip(
            res.get("ids", []),
            res.get("documents", []),
            res.get("metadatas", []),
        ):
            items.append({"chunk_id": cid, "text": doc, "metadata": meta or {}})
        return items

    def count(self) -> int:
        """Return total number of chunks stored."""
        return self.collection.count()

    def clear(self) -> None:
        """Delete and recreate the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
