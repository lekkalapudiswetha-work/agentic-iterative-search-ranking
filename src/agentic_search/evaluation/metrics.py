from __future__ import annotations

import math

from agentic_search.data.models import RankingResult


def precision_at_k(results: list[RankingResult], qrels: dict[str, int], k: int) -> float:
    top = results[:k]
    if not top:
        return 0.0
    relevant = sum(1 for result in top if qrels.get(result.doc_id, 0) > 0)
    return relevant / len(top)


def reciprocal_rank(results: list[RankingResult], qrels: dict[str, int], k: int = 10) -> float:
    for result in results[:k]:
        if qrels.get(result.doc_id, 0) > 0:
            return 1.0 / result.rank
    return 0.0


def dcg_at_k(results: list[RankingResult], qrels: dict[str, int], k: int) -> float:
    return sum(
        ((2 ** qrels.get(result.doc_id, 0)) - 1) / math.log2(rank + 1)
        for rank, result in enumerate(results[:k], start=1)
    )


def ndcg_at_k(results: list[RankingResult], qrels: dict[str, int], k: int) -> float:
    ideal_relevances = sorted(qrels.values(), reverse=True)[:k]
    ideal_dcg = sum(
        ((2 ** relevance) - 1) / math.log2(rank + 1)
        for rank, relevance in enumerate(ideal_relevances, start=1)
    )
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(results, qrels, k) / ideal_dcg


def evaluate_query(
    results: list[RankingResult],
    qrels: dict[str, int],
    k_values: list[int],
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"precision@{k}"] = precision_at_k(results, qrels, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(results, qrels, k)
    metrics["mrr@10"] = reciprocal_rank(results, qrels, k=10)
    return metrics


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
