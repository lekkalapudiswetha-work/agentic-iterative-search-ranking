from agentic_search.agent.controller import AgentController
from agentic_search.agent.iterative import IterativeSearchAgent
from agentic_search.data.models import Document, Query
from agentic_search.llm.mock import KeywordOverlapLLM
from agentic_search.retrieval.bm25 import BM25Retriever


def test_iterative_agent_returns_state() -> None:
    documents = [
        Document("d1", "neural search ranking with bm25 and reranking"),
        Document("d2", "banana bread recipe with walnuts"),
        Document("d3", "query refinement improves search ranking"),
    ]
    retriever = BM25Retriever(documents)
    agent = IterativeSearchAgent(
        retriever=retriever,
        llm=KeywordOverlapLLM(),
        controller=AgentController(relevance_threshold=4.0),
        top_k=2,
        max_iterations=2,
    )

    state = agent.run(Query("q1", "search ranking"))

    assert state.rankings
    assert state.logs
    assert state.rankings[0].rank == 1
