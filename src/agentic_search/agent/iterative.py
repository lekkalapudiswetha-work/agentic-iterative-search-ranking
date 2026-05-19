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
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.controller = controller
        self.top_k = top_k
        self.max_iterations = max_iterations
        self.refinement_terms = refinement_terms

    def run(self, query: Query) -> SearchState:
        state = SearchState(
            query_id=query.query_id,
            original_query=query.text,
            current_query=query.text,
            query_history=[query.text],
        )
        previous_avg_score: float | None = None

        for iteration in range(1, self.max_iterations + 1):
            current_query = Query(query.query_id, state.current_query)
            candidates = self.retriever.search(current_query, top_k=self.top_k)
            reranked = rerank_with_llm_scores(state.current_query, candidates, self.llm)
            scores = [float(result.metadata.get("llm_score", 0.0)) for result in reranked]
            action, avg_score, variance, improvement = self.controller.decide(
                scores=scores,
                previous_avg_score=previous_avg_score,
            )
            state.rankings = reranked
            state.logs.append(
                IterationLog(
                    iteration=iteration,
                    query=state.current_query,
                    action=action,
                    avg_score=avg_score,
                    score_variance=variance,
                    improvement=improvement,
                    top_doc_id=reranked[0].doc_id if reranked else None,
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
) -> list[RankingResult]:
    llm_scores = {score.doc_id: score for score in llm.score(query_text, candidates)}
    reranked: list[RankingResult] = []
    for candidate in candidates:
        score = llm_scores.get(candidate.doc_id)
        metadata = dict(candidate.metadata)
        metadata["bm25_score"] = candidate.score
        metadata["llm_score"] = score.score if score else 0.0
        metadata["llm_reasoning"] = score.reasoning if score else "No score returned."
        reranked.append(
            RankingResult(
                query_id=candidate.query_id,
                query_text=query_text,
                doc_id=candidate.doc_id,
                rank=candidate.rank,
                score=float(metadata["llm_score"]),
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
