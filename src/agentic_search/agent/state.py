from __future__ import annotations

from dataclasses import dataclass, field

from agentic_search.data.models import RankingResult


@dataclass
class IterationLog:
    iteration: int
    query: str
    action: str
    avg_score: float
    score_variance: float
    improvement: float
    top_doc_id: str | None
    accepted: bool = True
    utility: float = 0.0


@dataclass
class SearchState:
    query_id: str
    original_query: str
    current_query: str
    rankings: list[RankingResult] = field(default_factory=list)
    query_history: list[str] = field(default_factory=list)
    logs: list[IterationLog] = field(default_factory=list)
