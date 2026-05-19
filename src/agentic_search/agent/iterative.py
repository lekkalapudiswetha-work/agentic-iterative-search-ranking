from __future__ import annotations

from agentic_search.agent.controller import AgentController
from agentic_search.agent.state import IterationLog, SearchState
from agentic_search.data.models import Query, RankingResult


class IterativeSearchAgent:
    def __init__(
        self,
        retriever,
        llm,
        controller: AgentController,
        top_k: int = 100,
        max_iterations: int = 5,
        refinement_terms: int = 4,
        llm_weight: float = 0.65,
        bm25_weight: float = 0.35,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.controller = controller
        self.top_k = top_k
        self.max_iterations = max_iterations
        self.refinement_terms = refinement_terms
        self.llm_weight = llm_weight
        self.bm25_weight = bm25_weight

    def run(self, query: Query) -> SearchState:
        state = SearchState(
            query_id=query.query_id,
            original_query=query.text,
            current_query=query.text,
            query_history=[query.text],
        )
        previous_avg_score: float | None = None
        best_rankings: list[RankingResult] = []
        best_utility = float("-inf")

        for iteration in range(1, self.max_iterations + 1):
            current_query = Query(query.query_id, state.current_query)
            candidates = self.retriever.search(current_query, top_k=self.top_k)
            reranked = rerank_with_llm_scores(
                state.current_query,
                candidates,
                self.llm,
                llm_weight=self.llm_weight,
                bm25_weight=self.bm25_weight,
            )
            scores = [float(result.metadata.get("llm_score", 0.0)) for result in reranked]
            utility = ranking_utility(reranked)
            if utility >= best_utility:
                best_rankings = reranked
                best_utility = utility
                state.rankings = reranked
                accepted = True
            else:
                state.rankings = best_rankings
                state.logs.append(
                    IterationLog(
                        iteration=iteration,
                        query=state.current_query,
                        action="stop",
                        avg_score=0.0,
                        score_variance=0.0,
                        improvement=utility - best_utility,
                        top_doc_id=reranked[0].doc_id if reranked else None,
                        accepted=False,
                        utility=utility,
                    )
                )
                break
            action, avg_score, variance, improvement = self.controller.decide(
                scores=scores,
                previous_avg_score=previous_avg_score,
            )
            state.logs.append(
                IterationLog(
                    iteration=iteration,
                    query=state.current_query,
                    action=action,
                    avg_score=avg_score,
                    score_variance=variance,
                    improvement=improvement,
                    top_doc_id=reranked[0].doc_id if reranked else None,
                    accepted=accepted,
                    utility=utility,
                )
            )

            if action == "refine_query" and iteration < self.max_iterations:
                state.current_query = self.llm.refine_query(
                    state.current_query,
                    reranked,
                    n_terms=self.refinement_terms,
                )
                state.query_history.append(state.current_query)
                previous_avg_score = avg_score
                continue
            break

        return state


def rerank_with_llm_scores(
    query_text: str,
    candidates: list[RankingResult],
    llm,
    llm_weight: float = 0.65,
    bm25_weight: float = 0.35,
) -> list[RankingResult]:
    llm_scores = {score.doc_id: score for score in llm.score(query_text, candidates)}
    max_bm25_score = max((candidate.score for candidate in candidates), default=0.0)
    reranked: list[RankingResult] = []
    for candidate in candidates:
        score = llm_scores.get(candidate.doc_id)
        normalized_bm25 = candidate.score / max_bm25_score if max_bm25_score > 0 else 0.0
        normalized_llm = (score.score / 10.0) if score else 0.0
        hybrid_score = (llm_weight * normalized_llm) + (bm25_weight * normalized_bm25)
        metadata = dict(candidate.metadata)
        metadata["bm25_score"] = candidate.score
        metadata["bm25_normalized"] = normalized_bm25
        metadata["llm_score"] = score.score if score else 0.0
        metadata["hybrid_score"] = hybrid_score
        metadata["llm_reasoning"] = score.reasoning if score else "No score returned."
        reranked.append(
            RankingResult(
                query_id=candidate.query_id,
                query_text=query_text,
                doc_id=candidate.doc_id,
                rank=candidate.rank,
                score=float(metadata["hybrid_score"]),
                text=candidate.text,
                metadata=metadata,
            )
        )
    reranked.sort(key=lambda result: (result.score, result.metadata.get("bm25_score", 0.0)), reverse=True)
    return [
        RankingResult(
            query_id=result.query_id,
            query_text=result.query_text,
            doc_id=result.doc_id,
            rank=rank,
            score=result.score,
            text=result.text,
            metadata=result.metadata,
        )
        for rank, result in enumerate(reranked, start=1)
    ]


def ranking_utility(results: list[RankingResult], top_n: int = 10) -> float:
    if not results:
        return 0.0
    top_results = results[:top_n]
    return sum(result.score for result in top_results) / len(top_results)
