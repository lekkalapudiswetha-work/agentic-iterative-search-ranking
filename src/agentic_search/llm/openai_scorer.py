from __future__ import annotations

import json
from typing import Any

from agentic_search.data.models import RankingResult
from agentic_search.llm.base import LLMRelevanceScore


class OpenAILLMScorer:
    def __init__(self, model: str = "gpt-4.1-mini", temperature: float = 0) -> None:
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model
        self.temperature = temperature

    def score(self, query: str, documents: list[RankingResult]) -> list[LLMRelevanceScore]:
        payload = [
            {"doc_id": document.doc_id, "text": document.text[:1500]}
            for document in documents
        ]
        prompt = (
            "Score each passage for relevance to the query on a 0-10 scale. "
            "Return strict JSON with key 'scores', a list of objects containing "
            "doc_id, score, and reasoning.\n\n"
            f"Query: {query}\nPassages: {json.dumps(payload)}"
        )
        response = self.client.responses.create(
            model=self.model,
            temperature=self.temperature,
            input=prompt,
        )
        data = json.loads(response.output_text)
        return [
            LLMRelevanceScore(
                doc_id=str(item["doc_id"]),
                score=float(item["score"]),
                reasoning=str(item.get("reasoning", "")),
            )
            for item in data["scores"]
        ]

    def refine_query(self, query: str, documents: list[RankingResult], n_terms: int = 4) -> str:
        passages = [{"doc_id": document.doc_id, "text": document.text[:1000]} for document in documents[:10]]
        prompt = (
            "Rewrite the search query to improve retrieval quality. Keep it concise, "
            "preserve the user's intent, and add only useful discriminative terms. "
            "Return strict JSON with key 'query'.\n\n"
            f"Original query: {query}\nTop passages: {json.dumps(passages)}"
        )
        response = self.client.responses.create(
            model=self.model,
            temperature=self.temperature,
            input=prompt,
        )
        data: dict[str, Any] = json.loads(response.output_text)
        return str(data["query"])


def build_llm(
    provider: str,
    model: str,
    temperature: float = 0,
    max_documents_per_prompt: int | None = None,
):
    del max_documents_per_prompt
    if provider == "openai":
        return OpenAILLMScorer(model=model, temperature=temperature)
    if provider == "mock":
        from agentic_search.llm.mock import KeywordOverlapLLM

        return KeywordOverlapLLM()
    raise ValueError(f"Unsupported LLM provider: {provider}")
