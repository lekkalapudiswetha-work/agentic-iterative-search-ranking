from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from agentic_search.data.models import RankingResult


@dataclass(frozen=True)
class LLMRelevanceScore:
    doc_id: str
    score: float
    reasoning: str


class LLMScorer(Protocol):
    def score(self, query: str, documents: list[RankingResult]) -> list[LLMRelevanceScore]:
        ...

    def refine_query(self, query: str, documents: list[RankingResult], n_terms: int = 4) -> str:
        ...
