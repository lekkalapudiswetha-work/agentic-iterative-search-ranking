# Agentic Iterative Search Ranking

This repository implements the project proposal **"An Agent-Based Approach to Iterative Search Ranking via Query Space Exploration."** The core idea is to compare a static retrieval pipeline against an agent loop that repeatedly retrieves passages, scores relevance, decides whether to refine the query, and records the ranking trajectory.

## Recommended Dataset

The recommended main experiment now uses **BEIR FiQA** through `ir_datasets`:

```text
dataset_id: beir/fiqa/test
corpus_id: beir/fiqa/test
```

FiQA is a finance question-answering retrieval benchmark with roughly 57K documents and about 648 test queries. It is large enough to produce meaningful differences across retrieval setups, but small enough to run on a MacBook-class laptop without waiting for days.

Dataset files are cached under `data/ir_datasets` by default so the project does not write to your home directory.

## Dataset Options

Use these datasets depending on the experiment goal:

- **Main report dataset:** `configs/beir_fiqa.yaml`
- **Additional BEIR checks:** `configs/beir_scifact.yaml`, `configs/beir_nfcorpus.yaml`, `configs/beir_trec_covid.yaml`
- **Quick code-path sanity check only:** `configs/smoke.yaml`
- **Large-scale MS MARCO experiments:** `configs/msmarco_judged_1000.yaml`, `configs/msmarco_judged_5000.yaml`, `configs/msmarco_judged_full.yaml`

MS MARCO Passage Ranking v1 remains supported. The full MS MARCO judged dev setup evaluates 55,578 judged dev queries against approximately 8.8M passages, so it is faithful to the original large-scale proposal but not laptop-friendly with this pure-Python BM25 implementation.

## Implemented Systems

1. **BM25 baseline**
   - Builds a lexical retrieval index over the configured passage corpus.
   - Retrieves top-k passages for each query.

2. **BM25 + LLM reranking**
   - Retrieves candidates with BM25.
   - Scores candidate passages using an LLM-compatible scoring interface.
   - Reranks by relevance score while preserving BM25 scores for auditing.

3. **BM25 + iterative search agent**
   - Retrieves candidates.
   - Scores relevance.
   - Decides whether to refine the query, rerank, or stop.
   - Keeps the best accepted iteration instead of blindly returning the final refinement.
   - Stores query history, scores, rankings, and per-iteration logs.

## Experiments

The runner executes the proposal's four experiment setups:

1. **Baseline vs reranking**
   - Compares BM25 with BM25 + LLM reranking.

2. **Iterative agent performance**
   - Compares BM25 + Agent against the static systems.

3. **Iteration analysis**
   - Tracks average iterations and generated queries.

4. **Query refinement impact**
   - Compares final agent performance against the original-query baselines.

## Metrics

The implementation reports:

- `Precision@k`
- `MRR@10`
- `nDCG@k`
- average number of iterations
- generated query count
- agent improvement deltas

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,llm]"
```

## Running Experiments

Recommended FiQA experiment:

```bash
python -u -m agentic_search.cli --config configs/beir_fiqa.yaml
```

The `-u` flag is recommended because it shows progress immediately while the run is active.

Additional laptop-friendly BEIR benchmarks:

```bash
python -u -m agentic_search.cli --config configs/beir_scifact.yaml
python -u -m agentic_search.cli --config configs/beir_nfcorpus.yaml
python -u -m agentic_search.cli --config configs/beir_trec_covid.yaml
```

Practical MS MARCO query subsets:

```bash
python -u -m agentic_search.cli --config configs/msmarco_judged_1000.yaml
python -u -m agentic_search.cli --config configs/msmarco_judged_5000.yaml
```

Full judged MS MARCO dev experiment:

```bash
python -u -m agentic_search.cli --config configs/msmarco_judged_full.yaml
```

Smoke test configuration:

```bash
python -u -m agentic_search.cli --config configs/smoke.yaml
```

Results are written to:

```text
results/summary.json
results/summary.csv
results/iteration_logs.jsonl
```

## LLM Modes

The default config uses `provider: mock`, a deterministic keyword-overlap scorer. This keeps experiments reproducible and avoids API cost while preserving the same scoring/refinement interface.

The reranker uses a configurable hybrid score by default:

```yaml
agent:
  llm_weight: 0.65
  bm25_weight: 0.35
```

This keeps the system from discarding BM25's lexical signal when the LLM scorer is noisy.

To use OpenAI scoring, update the config:

```yaml
llm:
  provider: openai
  model: gpt-4.1-mini
  temperature: 0
  max_documents_per_prompt: 20
```

Then set `OPENAI_API_KEY` in your environment.

## Notes On Full Dataset Runs

The smoke config intentionally uses a judged-only candidate pool. That makes it useful for validating the code quickly, but it can make BM25 look artificially perfect because the candidate pool already contains the judged relevant passages. Do not use smoke results as final research results.

Full MS MARCO Passage Ranking is large. The full config is faithful to the requested experiment setup, but it can require substantial memory and runtime. The full MS MARCO config evaluates 55,578 judged dev queries against 8.8M passages. With the pure-Python BM25 baseline in this repository, that can take a very long time on a laptop. Use FiQA as the main practical dataset, then optionally use the 1,000-query or 5,000-query MS MARCO configs for additional evidence.

## Project Structure

```text
configs/                       Experiment configs
src/agentic_search/data/        IR dataset loading and typed records
src/agentic_search/retrieval/   BM25 retrieval
src/agentic_search/llm/         LLM scoring and query refinement
src/agentic_search/agent/       Agent loop, state, and control logic
src/agentic_search/evaluation/  Ranking metrics
src/agentic_search/experiments/ Experiment runner
tests/                          Unit tests
```
