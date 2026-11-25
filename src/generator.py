"""LLM answer generation with source citations using Google Gemini."""

import logging
import time
from typing import Any, Optional

from google import genai

from src.config import settings

logger = logging.getLogger(__name__)


class RAGGenerator:
    """Generates grounded answers with inline citations from retrieved chunks."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.api_key = (api_key or settings.gemini_api_key).strip()
        self.model_name = model_name or settings.llm_model
        self._client = genai.Client(api_key=self.api_key) if self.api_key else None

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def generate(
        self,
        query: str,
        contexts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate an answer grounded in retrieved contexts with citations."""
        start = time.perf_counter()

        if not contexts:
            return {
                "answer": "No relevant context found in the knowledge base. Please ingest documents first.",
                "citations": [],
                "generation_latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "used_llm": False,
            }

        formatted_contexts = []
        citations = []
        for idx, ctx in enumerate(contexts, start=1):
            meta = ctx.get("metadata", {})
            source = meta.get("source", "unknown")
            source_type = meta.get("source_type", "doc")
            extra = f"page {meta['page']}" if "page" in meta else meta.get("row_range", "")
            label = f"[{idx}] {source} ({source_type}{', ' + str(extra) if extra else ''})"
            formatted_contexts.append(f"{label}\n{ctx['text']}")
            citations.append(
                {
                    "index": idx,
                    "source": source,
                    "source_type": source_type,
                    "score": ctx.get("score", 0.0),
                    "snippet": ctx["text"][:220] + ("..." if len(ctx["text"]) > 220 else ""),
                }
            )

        if not self._client:
            fallback_answer = (
                "⚠️ **GEMINI_API_KEY is not configured.** Showing top retrieved context instead:\n\n"
                + "\n\n".join(formatted_contexts[:2])
            )
            return {
                "answer": fallback_answer,
                "citations": citations,
                "generation_latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "used_llm": False,
            }

        prompt = (
            "You are a precise AI assistant answering questions strictly from the provided context.\n"
            "Rules:\n"
            "1. Only state facts supported by the context below.\n"
            "2. Cite your sources inline using bracketed numbers like [1], [2].\n"
            "3. If the context does not contain enough information, say so clearly.\n\n"
            f"Context:\n{chr(10).join(formatted_contexts)}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

        response = self._client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        answer_text = (response.text or "").strip()
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return {
            "answer": answer_text,
            "citations": citations,
            "generation_latency_ms": latency_ms,
            "used_llm": True,
        }
