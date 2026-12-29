import json
from pathlib import Path


def load_runs(folders):
    runs = []

    for folder in folders:
        path = Path(folder)

        with (path / "summary.json").open(encoding="utf-8") as file:
            summary = json.load(file)

        summary["run_name"] = path.name
        runs.append(summary)

    if not runs:
        raise ValueError("No experiments provided")

    if len({run["queries_sha256"] for run in runs}) != 1:
        raise ValueError("Experiments used different query sets")

    if len({run["timeout_seconds"] for run in runs}) != 1:
        raise ValueError("Experiments used different timeouts")

    return runs


def comparison_rows(runs):
    rows = []

    for run in runs:
        statuses = run["status_counts"]

        rows.append({
            "run_name": run["run_name"],
            "model": run["model"],
            "query_count": run["query_count"],
            "quality": run["mean_quality"],
            "ap_10": run["mean_ap_10"],
            "precision_5": run["mean_precision_5"],
            "f1_30": run["mean_f1_30"],
            "mean_time": run["mean_response_seconds"],
            "median_time": run["median_response_seconds"],
            "p95_time": run["p95_response_seconds"],
            "max_time": run["max_response_seconds"],
            "errors": statuses.get("error", 0),
            "timeouts": statuses.get("timeout", 0),
            "empty_results": statuses.get("empty", 0),
            "over_35_seconds": run["over_35_seconds"],
            "duplicates": run["total_duplicates"],
        })

    return sorted(rows, key=lambda row: row["quality"], reverse=True)


def save_comparison(rows, output_dir):
    import csv

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    path = output / "comparison.csv"

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    return output


def plot_comparison(rows, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    labels = [row["run_name"] for row in rows]

    charts = [
        ("quality", "Mean Retrieval Quality", "Quality", "#2563eb"),
        ("mean_time", "Average Retrieval Time", "Seconds", "#0d9488")
    ]

    for field, title, ylabel, color in charts:
        values = [row[field] for row in rows]

        fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.4), 5))
        bars = ax.bar(labels, values, color=color)

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.tick_params(axis="x", labelrotation=25)

        if field == "quality":
            ax.set_ylim(0, 1.1)
            filename = "quality_comparison.png"
        else:
            ax.axhline(1.0, color="red", linestyle="--",
                       label="1 second target")
            ax.set_ylim(0, max(1.1, max(values) * 1.15))
            ax.legend()
            filename = "retrieval_time_comparison.png"

        fig.tight_layout()
        fig.savefig(output / filename, dpi=200)
        plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if not args.no_plots:
        try:
            import matplotlib
        except ImportError:
            parser.error("Install matplotlib or use --no-plots")

    runs = load_runs(args.runs)
    rows = comparison_rows(runs)
    output = save_comparison(rows, args.output)

    if not args.no_plots:
        plot_comparison(rows, output)

    for row in rows:
        print(
            f"{row['model']}: "
            f"quality={row['quality']:.3f}, "
            f"mean time={row['mean_time']:.3f}s, "
            f"errors={row['errors']}, "
            f"timeouts={row['timeouts']}"
        )


if __name__ == "__main__":
    main()
