# Experiment Configs

This directory contains runnable experiment configurations for the project.

## Recommended Order

1. `beir_fiqa.yaml`
   - Main recommended dataset.
   - Finance QA retrieval benchmark.
   - Roughly 57K documents and about 648 test queries.
   - Practical on a MacBook-class laptop and large enough for meaningful comparisons.

2. `beir_trec_covid.yaml`
   - Useful second benchmark.
   - Smaller query count but larger biomedical corpus.
   - Good for checking whether query refinement behaves differently outside finance.

3. `beir_scifact.yaml` and `beir_nfcorpus.yaml`
   - Smaller BEIR checks.
   - Helpful for debugging and sensitivity analysis.

4. `smoke.yaml`
   - Sanity check only.
   - Uses a judged-only candidate pool, so metrics can be artificially high.
   - Do not use as final report evidence.

5. `msmarco_judged_1000.yaml` and `msmarco_judged_5000.yaml`
   - MS MARCO Passage Ranking v1 subsets.
   - More faithful to the original proposal than smoke runs.
   - Still much slower than BEIR FiQA because they search the full MS MARCO passage corpus.

6. `msmarco_judged_full.yaml`
   - Full judged MS MARCO dev setup.
   - Evaluates 55,578 judged dev queries against approximately 8.8M passages.
   - Faithful large-scale configuration, but not recommended for local laptop iteration.

## Run Command

```bash
python -u -m agentic_search.cli --config configs/beir_fiqa.yaml
```

The `-u` flag keeps progress logs visible while the experiment is running.
