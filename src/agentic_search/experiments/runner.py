from __future__ import annotations

import csv
import json
from pathlib import Path

from tqdm import tqdm

from agentic_search.agent.controller import AgentController
from agentic_search.agent.iterative import IterativeSearchAgent, rerank_with_llm_scores
from agentic_search.data.msmarco import load_msmarco_passage
from agentic_search.evaluation.metrics import aggregate_metrics, evaluate_query
from agentic_search.llm.openai_scorer import build_llm
from agentic_search.retrieval.bm25 import BM25Retriever
from agentic_search.utils.config import ExperimentConfig


def run_all_experiments(config: ExperimentConfig) -> dict[str, dict[str, float]]:
    output_dir = Path(config.evaluation["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading MS MARCO dataset and qrels...", flush=True)
    dataset = load_msmarco_passage(**config.dataset)
    print(
        f"[2/6] Loaded {len(dataset.queries):,} queries and {len(dataset.documents):,} passages.",
        flush=True,
    )
    print("[3/6] Building BM25 index. This is the slowest phase for full MS MARCO...", flush=True)
    retriever = BM25Retriever(dataset.documents)
    print("[4/6] Initializing LLM scorer and agent controller...", flush=True)
    llm = build_llm(**config.llm)
    k_values = list(config.evaluation["k_values"])
    top_k = int(config.retrieval["top_k"])

    baseline_rows: list[dict[str, float]] = []
    rerank_rows: list[dict[str, float]] = []
    agent_rows: list[dict[str, float]] = []

    agent = IterativeSearchAgent(
        retriever=retriever,
        llm=llm,
        controller=AgentController(
            relevance_threshold=float(config.agent["relevance_threshold"]),
            improvement_epsilon=float(config.agent["improvement_epsilon"]),
            variance_threshold=float(config.agent["variance_threshold"]),
        ),
        top_k=top_k,
        max_iterations=int(config.agent["max_iterations"]),
        refinement_terms=int(config.agent["refinement_terms"]),
        llm_weight=float(config.agent.get("llm_weight", 0.65)),
        bm25_weight=float(config.agent.get("bm25_weight", 0.35)),
    )

    print(f"[5/6] Running experiments for {len(dataset.queries):,} queries...", flush=True)
    with (output_dir / "iteration_logs.jsonl").open("w", encoding="utf-8") as log_handle:
        for query in tqdm(dataset.queries, desc="Running experiments"):
            query_qrels = dataset.qrels.get(query.query_id, {})
            if not query_qrels:
                continue

            baseline = retriever.search(query, top_k=top_k)
            baseline_metrics = evaluate_query(baseline, query_qrels, k_values)
            baseline_rows.append(baseline_metrics)

            reranked = rerank_with_llm_scores(
                query.text,
                baseline,
                llm,
                llm_weight=float(config.agent.get("llm_weight", 0.65)),
                bm25_weight=float(config.agent.get("bm25_weight", 0.35)),
            )
            rerank_metrics = evaluate_query(reranked, query_qrels, k_values)
            rerank_rows.append(rerank_metrics)

            agent_state = agent.run(query)
            agent_metrics = evaluate_query(agent_state.rankings, query_qrels, k_values)
            agent_metrics["iterations"] = float(len(agent_state.logs))
            agent_metrics["generated_queries"] = float(max(len(agent_state.query_history) - 1, 0))
            agent_rows.append(agent_metrics)

            log_handle.write(
                json.dumps(
                    {
                        "query_id": query.query_id,
                        "original_query": query.text,
                        "query_history": agent_state.query_history,
                        "logs": [log.__dict__ for log in agent_state.logs],
                    }
                )
                + "\n"
            )
            log_handle.flush()

    summaries = {
        "experiment_1_bm25": aggregate_metrics(baseline_rows),
        "experiment_1_bm25_llm_rerank": aggregate_metrics(rerank_rows),
        "experiment_2_agent": aggregate_metrics(agent_rows),
        "experiment_3_iteration_analysis": {
            "avg_iterations": aggregate_metrics(agent_rows).get("iterations", 0.0),
            "avg_generated_queries": aggregate_metrics(agent_rows).get("generated_queries", 0.0),
        },
        "experiment_4_query_refinement": {
            "mrr@10_delta_agent_vs_bm25": aggregate_metrics(agent_rows).get("mrr@10", 0.0)
            - aggregate_metrics(baseline_rows).get("mrr@10", 0.0),
            "mrr@10_delta_agent_vs_rerank": aggregate_metrics(agent_rows).get("mrr@10", 0.0)
            - aggregate_metrics(rerank_rows).get("mrr@10", 0.0),
        },
    }

    print("[6/6] Writing summaries to results/summary.json and results/summary.csv...", flush=True)
    write_summary_csv(output_dir / "summary.csv", summaries)
    (output_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


def write_summary_csv(path: Path, summaries: dict[str, dict[str, float]]) -> None:
    rows = [
        {"experiment": experiment, "metric": metric, "value": value}
        for experiment, metrics in summaries.items()
        for metric, value in metrics.items()
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
