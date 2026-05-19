from __future__ import annotations

from collections import Counter

from agentic_search.data.models import RankingResult
from agentic_search.llm.base import LLMRelevanceScore
from agentic_search.retrieval.tokenization import tokenize


class KeywordOverlapLLM:
    """Deterministic local LLM substitute for reproducible experiments and tests."""

    def score(self, query: str, documents: list[RankingResult]) -> list[LLMRelevanceScore]:
        query_terms = set(tokenize(query))
        scores: list[LLMRelevanceScore] = []
        for document in documents:
            doc_terms = tokenize(document.text)
            overlap = query_terms.intersection(doc_terms)
            coverage = len(overlap) / max(len(query_terms), 1)
            density = len(overlap) / max(len(set(doc_terms)), 1)
            score = min(10.0, 10.0 * (0.8 * coverage + 0.2 * density))
            scores.append(
                LLMRelevanceScore(
                    doc_id=document.doc_id,
                    score=score,
                    reasoning=f"Keyword-overlap proxy found {len(overlap)} matching query terms.",
                )
            )
        return scores

    def refine_query(self, query: str, documents: list[RankingResult], n_terms: int = 4) -> str:
        existing_terms = set(tokenize(query))
        term_counts: Counter[str] = Counter()
        for document in documents[:10]:
            term_counts.update(
                term
                for term in tokenize(document.text)
                if len(term) > 3 and term not in existing_terms
            )
        additions = [term for term, _ in term_counts.most_common(n_terms)]
        if not additions:
            return query
        return f"{query} {' '.join(additions)}"
