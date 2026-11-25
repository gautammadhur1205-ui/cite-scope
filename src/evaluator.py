"""RAG evaluation metrics: Context Precision, Faithfulness, and Answer Relevance."""

import json
import logging
import re
from typing import Any, Optional

from src.config import settings
from src.generator import call_llm

logger = logging.getLogger(__name__)


def _keyword_overlap(text_a: str, text_b: str) -> float:
    tokens_a = set(re.findall(r"\w{3,}", text_a.lower()))
    tokens_b = set(re.findall(r"\w{3,}", text_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a)


class RAGEvaluator:
    """Evaluates RAG outputs using LLM-as-a-Judge (OpenRouter/Gemini) with heuristic fallback."""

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

    def _heuristic_eval(
        self,
        query: str,
        answer: str,
        contexts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        combined_ctx = " ".join(c.get("text", "") for c in contexts)
        if not contexts:
            return {
                "context_precision": 0.0,
                "faithfulness": 0.0,
                "answer_relevance": 0.0,
                "overall_score": 0.0,
                "method": "heuristic",
                "reasoning": "No contexts retrieved.",
            }

        chunk_scores = [_keyword_overlap(query, c.get("text", "")) for c in contexts]
        context_precision = round(min(1.0, sum(1 for s in chunk_scores if s > 0.1) / len(contexts)), 3)
        faithfulness = round(min(1.0, _keyword_overlap(answer, combined_ctx)), 3)
        answer_relevance = round(min(1.0, _keyword_overlap(query, answer) * 1.4), 3)
        overall = round((context_precision + faithfulness + answer_relevance) / 3, 3)

        return {
            "context_precision": context_precision,
            "faithfulness": faithfulness,
            "answer_relevance": answer_relevance,
            "overall_score": overall,
            "method": "heuristic",
            "reasoning": "Computed via lexical overlap (add an API key for LLM-as-a-Judge).",
        }

    def evaluate(
        self,
        query: str,
        answer: str,
        contexts: list[dict[str, Any]],
        use_llm_judge: bool = True,
    ) -> dict[str, Any]:
        """Score a RAG response on Context Precision, Faithfulness, and Answer Relevance (0-1)."""
        if not use_llm_judge or not self.is_configured or not contexts:
            return self._heuristic_eval(query, answer, contexts)

        context_block = "\n---\n".join(c.get("text", "") for c in contexts)
        prompt = (
            "You are an impartial RAG evaluation judge. Score the following RAG output from 0.0 to 1.0 "
            "on three metrics and return ONLY valid JSON with keys: "
            '"context_precision", "faithfulness", "answer_relevance", "reasoning".\n\n'
            "- context_precision: fraction of retrieved context that is actually relevant to the question.\n"
            "- faithfulness: degree to which the answer is grounded in the retrieved context without hallucination.\n"
            "- answer_relevance: degree to which the answer directly and completely addresses the question.\n\n"
            f"Question: {query}\n\n"
            f"Retrieved Context:\n{context_block}\n\n"
            f"Generated Answer:\n{answer}\n\n"
            "JSON:"
        )

        try:
            raw = call_llm(
                prompt=prompt,
                provider=self.provider,
                api_key=self.api_key,
                model_name=self.model_name,
            )
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return self._heuristic_eval(query, answer, contexts)

            parsed = json.loads(match.group(0))
            cp = round(max(0.0, min(1.0, float(parsed.get("context_precision", 0.0)))), 3)
            faith = round(max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0)))), 3)
            rel = round(max(0.0, min(1.0, float(parsed.get("answer_relevance", 0.0)))), 3)
            overall = round((cp + faith + rel) / 3, 3)
            return {
                "context_precision": cp,
                "faithfulness": faith,
                "answer_relevance": rel,
                "overall_score": overall,
                "method": f"llm_judge ({self.provider})",
                "reasoning": str(parsed.get("reasoning", "")),
            }
        except Exception as exc:
            logger.warning("LLM judge failed (%s); falling back to heuristic eval.", exc)
            return self._heuristic_eval(query, answer, contexts)
