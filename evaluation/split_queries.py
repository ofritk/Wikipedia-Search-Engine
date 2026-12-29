import json
import random
from pathlib import Path


def split_queries(queries):
    names = sorted(queries)
    random.Random(519009).shuffle(names)

    return {
        "dev": names[:-6],
        "holdout": names[-6:]
    }


if __name__ == "__main__":
    queries = json.loads(Path("queries_train.json").read_text())
    splits = split_queries(queries)

    output_dir = Path.home() / "ir-query-splits"
    output_dir.mkdir(exist_ok=True)

    for name, query_names in splits.items():
        subset = {query: queries[query] for query in query_names}
        path = output_dir / f"{name}.json"
        path.write_text(json.dumps(subset, indent=2))
        print(f"{name}: {len(subset)} queries")

    print("\nHoldout queries:")
    for query in splits["holdout"]:
        print(query)
