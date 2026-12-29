# English Wikipedia search engine

The engine searches 6,348,910 articles from the August 2021 English Wikipedia corpus. Flask serves six HTTP routes. All retrieval data is read locally. The process reuses read-only memory mappings, and each request computes its own results.

## Repository map

Start with `wsgi.py` for the complete engine. It checks the index and selects Combined by default. `search_frontend.py` exposes the HTTP API. Running that file directly without environment variables selects the small SQLite pilot instead. The full search path is `search_frontend.py` → `retrieval/engine.py` → `retrieval/combined.py`.

- `requirements-serve.txt` installs the HTTP runtime. `requirements-build.txt` includes `requirements.txt` and adds the offline indexing dependencies.
- `evaluation/` contains the split, metrics, HTTP client, model comparisons and offline experiments. `queries_train.json` contains the 30 labeled course queries.
- Root-level `test_*.py` modules use small fixtures for automated tests. Full-corpus timings require the real index.
- `inverted_index_gcp.py`, `run_frontend_in_colab.ipynb`, `startup_script_gcp.sh` and `run_frontend_in_gcp.sh` are course reference files. The production engine uses the packed index described below.

## Serve the full corpus

Use Linux with Python 3.12 and at least 12 GiB free for the serving files. From the repository root, copy the following files into one local directory. The source bucket is `gs://ir-final-project-519009-index`. The [public object listing](https://storage.googleapis.com/ir-final-project-519009-index/) is readable without a Google account. Each prefix also contains a receipt with object sizes and CRC32C checksums.

| Prefix | Required files |
| --- | --- |
| packed/ir-merge-1798477022/ | index.json, terms.sqlite, ids.npy, lengths.npy, norms.npy, body.bin, title.bin, anchor.bin |
| pagerank/ir-pr-1798533259/ | pagerank.sqlite |
| pageviews/ir-views-1798534361/ | views.sqlite |

For a fresh installation with Google Cloud CLI, run the following in Bash on the serving VM. Keep code, data and the Python environment together on that VM.

```bash
set -e
export IR_INDEX_DIR="$PWD/index"
mkdir -p "$IR_INDEX_DIR"
bucket=gs://ir-final-project-519009-index
gcloud storage cp "$bucket/packed/ir-merge-1798477022/"{index.json,terms.sqlite,ids.npy,lengths.npy,norms.npy,body.bin,title.bin,anchor.bin} "$IR_INDEX_DIR/"
gcloud storage cp "$bucket/pagerank/ir-pr-1798533259/pagerank.sqlite" "$bucket/pageviews/ir-views-1798534361/views.sqlite" "$IR_INDEX_DIR/"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-serve.txt
IR_MODEL=combined gunicorn --bind 127.0.0.1:8080 --workers 1 --timeout 60 wsgi:app
```

This starts a local listener. Configure network access separately for deployment. The course shell scripts are reference examples with placeholders and cleanup commands. Do not run them as a deployment pipeline.

The full entry point `wsgi.py` checks the corpus and popularity files before serving. It defaults to the Combined model. To compare versions, set IR_MODEL to cosine, bm25, bm25_title, hybrid or combined before starting a new process. IR_PR_DB and IR_VIEWS_DB can override the local SQLite paths. For a small development database, unset IR_INDEX_DIR and run `IR_DB=pilot.sqlite IR_MODEL=hybrid python search_frontend.py`.

## API

GET routes accept a query parameter named `query` and return pairs of Wikipedia ID strings and titles. POST routes accept a JSON array of IDs and preserve order and duplicates. Unknown IDs receive zero.

| Method | Path | Ranking or output |
| --- | --- | --- |
| GET | /search | Top 100 under the selected model |
| GET | /search_body | Top 100 by body TF-IDF cosine |
| GET | /search_title | All matches by count of distinct query terms in the title |
| GET | /search_anchor | All matches by distinct terms in incoming anchor text |
| POST | /get_pagerank | PageRank scores |
| POST | /get_pageview | August 2021 user views |

```bash
curl 'http://127.0.0.1:8080/search?query=solar+energy'
curl -H 'Content-Type: application/json' -d '[3434750,32927]' http://127.0.0.1:8080/get_pagerank
```

## Retrieval and indexing

Modules below are in `retrieval/`.

- `tokenizer.py` and `english.json` implement the Assignment 3 GCP tokenization and stopword rules.
- `inventory.py`, `batch.py` and `shard.py` validate the input corpus and process each Parquet shard into document metadata, body term counts, title terms, incoming anchor terms and directed edges.
- `merge_inputs.py` validates build manifests and stages files. `packed.py` merges them using DuckDB, deduplicates anchor postings and computes document norms. The SQLite dictionary stores record positions and document frequencies. Each body record contains two little-endian uint32 values (document index and TF). Title and anchor records contain only the document index.
- `pagerank.py` distributes dangling mass uniformly and uses ten iterations with damping 0.85. `pageviews.py` sums the August 2021 monthly English user counts by article ID.
- `engine.py` scores postings using NumPy. Hybrid divides BM25 by the maximum body score and adds distinct term coverage for titles (0.60) and anchors (0.25). BM25 uses k1=1.2 and b=0.75.
- `combined.py` reranks 100 candidates generated with anchor weight 0.40. For zero-based rank i it adds 10/(10+i), 0.5/(1+distinct title terms), 0.2 times normalized log(1+N*PageRank) and 0.2 times normalized log(1+views). Each log signal is divided by its candidate maximum, falling back to 1 for zero maxima.
- `pilot.py`, `merge.py` and `ranking.py` provide SQLite reference implementations. `search_frontend.py` connects the routes to the selected engine.

## Tests and evaluation

Use a separate build environment with Python 3.12. Run from the repository root with serving variables unset.

```bash
python -m pip install -r requirements-build.txt
python -m unittest discover -v
```

See [evaluation instructions](evaluation/README.md) for splitting queries, measuring HTTP response times and plotting comparisons. Freeze the selected model before evaluating the six held-out queries. To reproduce the offline quality comparisons on the 24 development queries with the local index, run the following command.

```bash
python -m evaluation.ablation ./index ./evaluation/results/ablation
```

This recomputes the top 100 for each of four anchor weights (0, 0.10, 0.25 and 0.40) and evaluates six reranking variants. The outputs are per-query rankings and a summary CSV. Measure serving latency separately via HTTP.

## Recorded experiments

We selected the model on 24 development queries. Each of five HTTP configurations was measured three times on an e2-standard-4 VM in us-central1-c. Quality is the mean of each query's harmonic mean of P@5 and F1@30. HTTP times include network latency.

| Model | Mean quality | Mean seconds |
| --- | ---: | ---: |
| Cosine | 0.1956 | 0.317 |
| BM25 | 0.3225 | 0.282 |
| BM25 + title | 0.4099 | 0.291 |
| Hybrid | 0.4395 | 0.296 |
| Combined | 0.5043 | 0.303 |

After freezing Combined, we measured mean quality 0.4895 and mean latency 0.342 seconds on six internal holdout queries. The course's hidden test set was unavailable. The report includes qualitative examples and the anchor-weight experiment.
