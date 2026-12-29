# Search Engine Evaluation

This module evaluates retrieval quality and response times through the
search engine's HTTP API.

## Setup

```bash
python3 -m venv ~/.ir-evaluation-venv
source ~/.ir-evaluation-venv/bin/activate
python -m pip install -r evaluation/requirements.txt
python -m evaluation.split_queries
```

## Run an experiment

Run from the repository root while the search server is running:

```bash
python -m evaluation.evaluate \
  --url http://127.0.0.1:8080 \
  --queries "$HOME/ir-query-splits/dev.json" \
  --model combined \
  --output evaluation/results/combined_run1
```

The model argument labels the experiment. The ranking model must be
configured separately on the search server.

Always specify --queries. Keep holdout.json separate until the model is frozen.

## Compare experiments

```bash
python -m evaluation.compare \
  evaluation/results/cosine_run1 \
  evaluation/results/bm25_run1 \
  --output evaluation/comparisons/experiment1
```

Experiments must use the same query set and timeout.

## Metrics

- Precision@5, Precision@10, Precision@30
- Recall@30 and F1@30
- Average Precision@10
- Harmonic mean of Precision@5 and F1@30
- Mean, median, maximum and P95 response times
- Errors, empty results, duplicate IDs and timeouts

Metrics follow the course evaluation notebook. Document IDs are
normalized and duplicate matches are counted only once, without
changing the original ranking positions.

## Outputs

Each experiment saves per-query JSON and CSV files and a summary JSON.
Comparisons produce a CSV table and two PNG charts.

Existing output directories are not overwritten.
