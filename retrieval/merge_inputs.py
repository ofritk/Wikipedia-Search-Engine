"""Validate the completed shard run offline and stage selected inputs on a build VM."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .batch import PARTS, fingerprint, plan, version


def validate(inventory, manifest, metrics):
    expected = {row["name"]: row for row in plan(inventory)}
    if (metrics["version"] != version() or metrics["unique_ids"] != inventory["rows"]
            or metrics["totals"]["docs"] != inventory["rows"]
            or metrics["replay"]["skipped"] != len(expected) or metrics["replay"]["built"]):
        raise ValueError("Run version, ID count or replay mismatch")
    sizes = dict.fromkeys(PARTS, 0)
    seen = set()
    for shard in manifest["shards"]:
        row = shard["input"]
        stem = Path(row["name"]).stem
        folder = f"shard-builds/{version()}/{stem}/{row['generation']}"
        if (expected.pop(row["name"], None) != row or stem in seen
                or shard["summary"] != folder + "/summary.json"):
            raise ValueError("Unexpected input or path: " + stem)
        seen.add(stem)
        if set(shard["objects"]) != {part+".parquet" for part in PARTS}:
            raise ValueError("Missing or unexpected component: " + stem)
        total = 0
        for part in PARTS:
            obj = shard["objects"][part+".parquet"]
            if obj["size"] <= 0 or len(base64.b64decode(obj["crc32c"], validate=True)) != 4:
                raise ValueError("Invalid size or checksum: " + stem)
            sizes[part] += obj["size"]
            total += obj["size"]
        output = manifest["outputs"][stem]
        if output["rows"] != row["rows"] or total != output["bytes"]:
            raise ValueError("Shard total mismatch: " + stem)
    if expected or seen != set(manifest["outputs"]) or sum(sizes.values()) != metrics["total_bytes"]:
        raise ValueError("Incomplete or inconsistent manifest")
    return sizes


def stage(bucket, manifest, destination, parts, workers=6):
    # Call only after validate(). Use isolated directories for different runs.
    root = Path(destination)
    root.mkdir(exist_ok=True, parents=True)
    jobs = []
    for shard in manifest["shards"]:
        folder = Path(shard["summary"]).parent
        for part in parts:
            name = part + ".parquet"
            jobs.append((str(folder / name), root / folder.parent.name / name, shard["objects"][name]))
    missing = sum(meta["size"] for _, path, meta in jobs if not path.exists())
    if missing > shutil.disk_usage(root).free:
        raise OSError("Insufficient space for requested inputs")

    def transfer(job):
        key, path, meta = job
        if path.exists():
            if fingerprint(path) != meta:
                raise ValueError("Damaged local input: " + str(path))
            return 0
        path.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            local = Path(tmp) / path.name
            bucket.blob(key).download_to_filename(str(local), checksum="crc32c", timeout=300)
            if fingerprint(local) != meta:
                raise ValueError("Download mismatch: " + key)
            local.replace(path)
        return 1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        downloaded = 0
        for i, result in enumerate(pool.map(transfer, jobs), 1):
            downloaded += result
            if i % 20 == 0 or i == len(jobs):
                print("Verified", i, "/", len(jobs), flush=True)
    return downloaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stage-to", type=Path, help="Download selected Parquet files to a build VM")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=["docs", "body", "title", "anchor"])
    args = parser.parse_args()
    inventory, manifest, metrics = [json.loads((args.directory / (k+".json")).read_text())
                                    for k in ("inventory", "manifest", "metrics")]
    sizes = validate(inventory, manifest, metrics)
    print("PASS manifest", len(manifest["shards"]), "shards", metrics["unique_ids"], "unique IDs reported")
    for part, size in sizes.items():
        print(part, metrics["totals"][part], "rows", round(size / 2**20, 2), "MiB")
    parts = list(dict.fromkeys(args.parts))
    print("Selected inputs:", round(sum(sizes[p] for p in parts) / 2**30, 3), "GiB")
    if args.stage_to:
        from google.cloud import storage
        bucket = storage.Client().bucket(inventory["bucket"])
        print("Downloaded:", stage(bucket, manifest, args.stage_to, parts))
    else:
        print("PLAN ONLY - no Parquet downloads")


if __name__ == "__main__":
    main()
