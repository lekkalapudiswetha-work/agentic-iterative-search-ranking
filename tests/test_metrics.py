from agentic_search.data.models import RankingResult
from agentic_search.evaluation.metrics import ndcg_at_k, precision_at_k, reciprocal_rank


def test_ranking_metrics() -> None:
    results = [
        RankingResult("q1", "query", "d2", 1, 1.0),
        RankingResult("q1", "query", "d1", 2, 0.5),
    ]
    qrels = {"d1": 1}

    assert precision_at_k(results, qrels, 1) == 0.0
    assert precision_at_k(results, qrels, 2) == 0.5
    assert reciprocal_rank(results, qrels, 10) == 0.5
    assert 0.0 < ndcg_at_k(results, qrels, 2) < 1.0
