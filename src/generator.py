"""LLM answer generation with source citations via OpenRouter or Google Gemini."""

import logging
import time
from typing import Any, Optional

import requests
from google import genai

from src.config import settings

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(
    prompt: str,
    provider: str = "openrouter",
    api_key: str = "",
    model_name: str = "",
) -> str:
    """Send a prompt to OpenRouter or Google Gemini and return the response text."""
    provider = provider.lower().strip()
    if provider == "openrouter":
        key = (api_key or settings.openrouter_api_key).strip()
        model = model_name or settings.openrouter_model
        resp = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/multi-source-rag-eval",
                "X-Title": "Multi-Source RAG Eval",
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    key = (api_key or settings.gemini_api_key).strip()
    model = model_name or settings.gemini_model
    client = genai.Client(api_key=key)
    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()


class RAGGenerator:
    """Generates grounded answers with inline citations from retrieved chunks."""

    def __init__(
        self,
        provider: str = "openrouter",
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.provider = provider.lower().strip()
        if self.provider == "openrouter":
            self.api_key = (api_key if api_key is not None else settings.openrouter_api_key).strip()
            self.model_name = model_name or settings.openrouter_model
        else:
            self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
            self.model_name = model_name or settings.gemini_model

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and not self.api_key.startswith("your_"))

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

        if not self.is_configured:
            fallback_answer = (
                f"⚠️ **{self.provider.upper()} API key is not configured.** Showing top retrieved context instead:\n\n"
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

        answer_text = call_llm(
            prompt=prompt,
            provider=self.provider,
            api_key=self.api_key,
            model_name=self.model_name,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return {
            "answer": answer_text,
            "citations": citations,
            "generation_latency_ms": latency_ms,
            "used_llm": True,
        }
