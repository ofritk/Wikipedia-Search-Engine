import json
from urllib.parse import urlencode
from urllib.request import urlopen

from .metrics import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    results_quality,
    average_precision,
)


def request_results(base_url, query, timeout=35):
    params = urlencode({"query": query})
    url = f"{base_url.rstrip('/')}/search?{params}"

    with urlopen(url, timeout=timeout) as response:
        results = json.load(response)

    return results


def timed_request(base_url, query, timeout=35):
    from time import perf_counter
    from urllib.error import URLError

    start = perf_counter()

    try:
        results = request_results(base_url, query, timeout)
        elapsed = perf_counter() - start

        if elapsed > timeout:
            return [], elapsed, "timeout", "Time limit exceeded"

        if not isinstance(results, list):
            raise ValueError("Expected a JSON list")

        status = "ok" if results else "empty"
        return results, elapsed, status, ""

    except Exception as exc:
        elapsed = perf_counter() - start

        is_timeout = isinstance(exc, TimeoutError) or (
            isinstance(exc, URLError)
            and isinstance(exc.reason, TimeoutError)
        )

        status = "timeout" if is_timeout else "error"
        return [], elapsed, status, str(exc)


def evaluate_query(base_url, query, true_ids, timeout=35):
    results, elapsed, status, error = timed_request(
        base_url, query, timeout
    )

    valid = all(
        isinstance(row, list)
        and len(row) == 2
        and type(row[0]) in (str, int)
        and isinstance(row[1], str)
        for row in results
    )

    if not valid or len(results) > 100:
        status = "error"
        error = "Invalid search results format or result count"
        results = []

    predicted_ids = [str(row[0]) for row in results]

    return {
        "query": query,
        "status": status,
        "error": error,
        "response_seconds": round(elapsed, 6),
        "result_count": len(predicted_ids),
        "duplicates": len(predicted_ids) - len(set(predicted_ids)),
        "precision_5": precision_at_k(true_ids, predicted_ids, 5),
        "precision_10": precision_at_k(true_ids, predicted_ids, 10),
        "precision_30": precision_at_k(true_ids, predicted_ids, 30),
        "recall_30": recall_at_k(true_ids, predicted_ids, 30),
        "f1_30": f1_at_k(true_ids, predicted_ids, 30),
        "ap_10": average_precision(true_ids, predicted_ids, 10),
        "quality": results_quality(true_ids, predicted_ids),
        "top_10": results[:10],
        "ranked_results": results,
    }


def run_evaluation(base_url, queries, timeout=35):
    rows = []

    for i, (query, true_ids) in enumerate(queries.items(), start=1):
        row = evaluate_query(base_url, query, true_ids, timeout)
        rows.append(row)

        print(
            f"[{i}/{len(queries)}] {query} | "
            f"Quality: {row['quality']:.3f} | "
            f"Time: {row['response_seconds']:.3f}s | "
            f"Status: {row['status']}",
            flush=True,
        )

    return rows


def summarize(rows):
    from statistics import mean, median
    from math import ceil
    from collections import Counter

    if not rows:
        raise ValueError("No queries evaluated")

    metrics = [
        "precision_5", "precision_10", "precision_30",
        "recall_30", "f1_30", "ap_10", "quality"
    ]

    summary = {
        f"mean_{metric}": round(mean(row[metric] for row in rows), 3)
        for metric in metrics
    }

    times = sorted(row["response_seconds"] for row in rows)
    p95_index = ceil(0.95 * len(times)) - 1

    summary.update({
        "query_count": len(rows),
        "mean_response_seconds": round(mean(times), 6),
        "median_response_seconds": round(median(times), 6),
        "max_response_seconds": max(times),
        "p95_response_seconds": times[p95_index],
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "over_35_seconds": sum(t > 35 for t in times),
        "total_duplicates": sum(row["duplicates"] for row in rows),
    })

    return summary


def save_results(rows, summary, output_dir):
    import csv
    from pathlib import Path

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    with (output / "queries.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2, ensure_ascii=False)

    with (output / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    with (output / "queries.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()

        for row in rows:
            csv_row = dict(row)
            csv_row["top_10"] = json.dumps(
                row["top_10"], ensure_ascii=False
            )
            csv_row["ranked_results"] = json.dumps(
                row["ranked_results"], ensure_ascii=False
            )
            writer.writerow(csv_row)


def main():
    import argparse
    import hashlib
    from pathlib import Path
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--queries", required=True, help="Explicit query split JSON file")
    parser.add_argument("--timeout", type=float, default=35)

    args = parser.parse_args()

    if not 0 < args.timeout <= 35:
        parser.error("Timeout must be between 0 and 35 seconds")

    if Path(args.output).exists():
        parser.error("Output directory already exists")

    query_data = Path(args.queries).read_bytes()
    queries = json.loads(query_data)

    started_at = datetime.now(timezone.utc).isoformat()

    rows = run_evaluation(args.url, queries, args.timeout)
    summary = summarize(rows)

    summary.update({
        "model": args.model,
        "server_url": args.url,
        "queries_file": args.queries,
        "queries_sha256": hashlib.sha256(query_data).hexdigest(),
        "started_at": started_at,
        "timeout_seconds": args.timeout,
    })

    save_results(rows, summary, args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
