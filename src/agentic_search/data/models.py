from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str


@dataclass(frozen=True)
class RankingResult:
    query_id: str
    query_text: str
    doc_id: str
    rank: int
    score: float
    text: str = ""
    metadata: dict[str, str | float | int] = field(default_factory=dict)


@dataclass(frozen=True)
class RelevanceJudgment:
    query_id: str
    doc_id: str
    relevance: int
