from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("IR_DATASETS_HOME", str(Path("data/ir_datasets").resolve()))

import ir_datasets
from tqdm import tqdm

from agentic_search.data.models import Document, Query, RelevanceJudgment


@dataclass
class MsmarcoDataset:
    queries: list[Query]
    documents: list[Document]
    qrels: dict[str, dict[str, int]]


def load_msmarco_passage(
    dataset_id: str = "msmarco-passage/dev/judged",
    corpus_id: str = "msmarco-passage",
    split: str | None = None,
    max_queries: int | None = None,
    max_docs: int | None = None,
    judged_only_candidate_pool: bool = True,
) -> MsmarcoDataset:
    """Load passage-style IR data through ir_datasets.

    The default uses the full judged dev query set. When judged_only_candidate_pool is
    enabled, only documents that appear in qrels for the selected queries are loaded,
    which keeps experiments focused on judged passages.
    """

    del split
    dataset = ir_datasets.load(dataset_id)
    corpus = ir_datasets.load(corpus_id)

    queries = [Query(str(q.query_id), record_text(q)) for q in dataset.queries_iter()]
    if max_queries is not None:
        queries = queries[:max_queries]
    query_ids = {query.query_id for query in queries}

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for qrel in dataset.qrels_iter():
        query_id = str(qrel.query_id)
        if query_id in query_ids:
            qrels[query_id][str(qrel.doc_id)] = int(qrel.relevance)

    needed_doc_ids: set[str] | None = None
    if judged_only_candidate_pool:
        needed_doc_ids = {doc_id for query_qrels in qrels.values() for doc_id in query_qrels}

    documents: list[Document] = []
    iterator: Iterable = corpus.docs_iter()
    found_doc_ids: set[str] = set()
    progress_total = len(needed_doc_ids) if needed_doc_ids is not None else None
    for doc in tqdm(iterator, desc="Loading passages", total=progress_total):
        doc_id = str(doc.doc_id)
        if needed_doc_ids is not None and doc_id not in needed_doc_ids:
            continue
        documents.append(Document(doc_id=doc_id, text=record_text(doc)))
        found_doc_ids.add(doc_id)
        if needed_doc_ids is not None and found_doc_ids >= needed_doc_ids:
            break
        if max_docs is not None and len(documents) >= max_docs:
            break

    return MsmarcoDataset(queries=queries, documents=documents, qrels=dict(qrels))


def flatten_qrels(qrels: dict[str, dict[str, int]]) -> list[RelevanceJudgment]:
    return [
        RelevanceJudgment(query_id=query_id, doc_id=doc_id, relevance=relevance)
        for query_id, doc_scores in qrels.items()
        for doc_id, relevance in doc_scores.items()
    ]


def record_text(record) -> str:
    parts = []
    for field_name in ("title", "text", "body", "description"):
        value = getattr(record, field_name, None)
        if value:
            parts.append(str(value))
    if parts:
        return " ".join(parts)
    raise ValueError(f"Could not extract text from ir_datasets record: {record!r}")
