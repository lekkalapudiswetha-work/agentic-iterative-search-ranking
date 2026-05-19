from __future__ import annotations

from rank_bm25 import BM25Okapi

from agentic_search.data.models import Document, Query, RankingResult
from agentic_search.retrieval.tokenization import tokenize


class BM25Retriever:
    def __init__(self, documents: list[Document]) -> None:
        if not documents:
            raise ValueError("BM25Retriever requires at least one document.")
        self.documents = documents
        self._doc_tokens = [tokenize(document.text) for document in documents]
        self._index = BM25Okapi(self._doc_tokens)

    def search(self, query: Query, top_k: int = 100) -> list[RankingResult]:
        scores = self._index.get_scores(tokenize(query.text))
        ranked_indices = scores.argsort()[::-1][:top_k]
        results: list[RankingResult] = []
        for rank, doc_index in enumerate(ranked_indices, start=1):
            document = self.documents[int(doc_index)]
            results.append(
                RankingResult(
                    query_id=query.query_id,
                    query_text=query.text,
                    doc_id=document.doc_id,
                    rank=rank,
                    score=float(scores[doc_index]),
                    text=document.text,
                    metadata={"retriever": "bm25"},
                )
            )
        return results
