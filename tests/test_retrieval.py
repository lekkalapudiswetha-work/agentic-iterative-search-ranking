from agentic_search.data.models import Document, Query
from agentic_search.retrieval.bm25 import BM25Retriever


def test_bm25_retrieves_matching_document_first() -> None:
    documents = [
        Document("d1", "classical bm25 passage retrieval"),
        Document("d2", "strawberry cake frosting"),
        Document("d3", "weather forecast and temperature"),
        Document("d4", "movie reviews and cinema"),
    ]
    retriever = BM25Retriever(documents)

    results = retriever.search(Query("q1", "bm25 retrieval"), top_k=2)

    assert results[0].doc_id == "d1"
    assert results[0].rank == 1
