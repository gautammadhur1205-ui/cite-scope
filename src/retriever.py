"""Hybrid retriever combining BM25 lexical search and dense vector search via RRF."""

import re
import time
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from src.vector_store import VectorStore


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    """Retrieves relevant chunks using Vector, BM25, or Hybrid (RRF) search."""

    def __init__(self, vector_store: VectorStore) -> None:
        self.vector_store = vector_store

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        where: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        docs = self.vector_store.get_all_documents(where=where)
        if not docs:
            return []

        corpus_tokens = [_tokenize(d["text"]) for d in docs]
        bm25 = BM25Okapi(corpus_tokens)
        scores = bm25.get_scores(_tokenize(query))

        ranked_indices = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in ranked_indices:
            if scores[idx] <= 0 and len(results) > 0:
                continue
            item = dict(docs[idx])
            item["score"] = round(float(scores[idx]), 4)
            results.append(item)
        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        where: Optional[dict[str, Any]] = None,
        rrf_k: int = 60,
    ) -> tuple[list[dict[str, Any]], float]:
        """Retrieve top-k chunks and return (results, latency_ms)."""
        start = time.perf_counter()
        mode = mode.lower().strip()

        if mode == "vector":
            results = self.vector_store.query(query, top_k=top_k, where=where)
            return results, round((time.perf_counter() - start) * 1000, 2)

        if mode == "bm25":
            results = self._bm25_search(query, top_k=top_k, where=where)
            return results, round((time.perf_counter() - start) * 1000, 2)

        # Hybrid: Reciprocal Rank Fusion (RRF)
        candidate_k = max(top_k * 2, 10)
        vec_results = self.vector_store.query(query, top_k=candidate_k, where=where)
        bm25_results = self._bm25_search(query, top_k=candidate_k, where=where)

        fused: dict[str, dict[str, Any]] = {}
        rrf_scores: dict[str, float] = {}

        for rank, item in enumerate(vec_results, start=1):
            cid = item["chunk_id"]
            fused[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, item in enumerate(bm25_results, start=1):
            cid = item["chunk_id"]
            if cid not in fused:
                fused[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        final_results = []
        for cid in sorted_ids:
            entry = dict(fused[cid])
            entry["score"] = round(rrf_scores[cid], 5)
            final_results.append(entry)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return final_results, latency_ms
