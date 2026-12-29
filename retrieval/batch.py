"""Build independent Wikipedia shards. Default mode is offline planning."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import tempfile
import time

from .shard import build_shard

PARTS = ("docs", "body", "title", "anchor", "edges")


def version():
    h = hashlib.sha256()
    for filename in ("batch.py", "shard.py", "tokenizer.py", "english.json"):
        h.update(Path(__file__).with_name(filename).read_bytes())
    return h.hexdigest()[:16]


def plan(data, sample=False):
    files = data["files"]
    if len(files) != 60 or data["rows"] != 6348910:
        raise ValueError("Unexpected corpus")
    jobs = []
    for name, row in files.items():
        if (not re.fullmatch(r"multistream[0-9]+(?:_part[0-9]+)?_preprocessed\.parquet", name)
                or row["name"] != "wikipedia/" + name or int(row["size"]) <= 0
                or int(row["generation"]) <= 0 or row["rows"] <= 0 or not row["crc32c"]):
            raise ValueError(name)
        jobs.append(row)
    if sum(r["rows"] for r in jobs) != data["rows"]:
        raise ValueError("Row total mismatch")
    jobs.sort(key=lambda r: (-int(r["size"]), r["name"]))
    if sample:
        # Include the largest byte and row counts plus medium and small inputs.
        picks = [jobs[0], max(jobs, key=lambda r: r["rows"]), jobs[30], jobs[-1]]
        jobs = list({r["name"]: r for r in picks + jobs[:4]}.values())[:4]
        jobs.sort(key=lambda r: -int(r["size"]))
    return jobs


def fingerprint(path):
    import google_crc32c
    checksum = google_crc32c.Checksum()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(block)
    return {"size": path.stat().st_size, "crc32c": base64.b64encode(checksum.digest()).decode()}


def check_remote(bucket, name, expected):
    blob = bucket.get_blob(name)
    if blob is None:
        return False
    if blob.size != expected["size"] or blob.crc32c != expected["crc32c"]:
        raise ValueError("Conflicting object: " + name)
    return True


def process(bucket, row, prefix):
    started = time.monotonic()
    name = Path(row["name"]).name
    folder = f"{prefix}/{Path(name).stem}/{row['generation']}/"
    marker = bucket.get_blob(folder + "summary.json")
    if marker is not None:
        saved = json.loads(marker.download_as_bytes())
        if saved["input"] != row or saved["docs"] != row["rows"]:
            raise ValueError("Invalid checkpoint: " + name)
        for part in PARTS:
            key = part + ".parquet"
            if not check_remote(bucket, folder + key, saved["objects"][key]):
                raise ValueError("Missing committed output: " + key)
        return "SKIP", saved["docs"], 0
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / name
        dst = Path(tmp) / "records"
        bucket.blob(row["name"], generation=int(row["generation"])).download_to_filename(
            str(src), checksum="crc32c", timeout=300)
        if fingerprint(src) != {"size": int(row["size"]), "crc32c": row["crc32c"]}:
            raise ValueError("Source integrity error: " + name)
        stats = build_shard(src, dst)
        if stats["docs"] != row["rows"]:
            raise ValueError("Unexpected row count: " + name)
        stats.update(input=row, objects={})
        for part in PARTS:
            key = part + ".parquet"
            path = dst / key
            info = fingerprint(path)
            if not check_remote(bucket, folder + key, info):
                bucket.blob(folder + key).upload_from_filename(
                    str(path), if_generation_match=0, checksum="crc32c", timeout=300)
                if not check_remote(bucket, folder + key, info):
                    raise IOError("Upload missing: " + key)
            stats["objects"][key] = info
        # Publish last. A partial upload is never marked complete.
        bucket.blob(folder + "summary.json").upload_from_string(
            json.dumps(stats, sort_keys=True), content_type="application/json", if_generation_match=0)
    return "DONE", stats["docs"], round(time.monotonic() - started, 2)


def worker(bucket_name, row, prefix):
    import pyarrow as pa
    from google.cloud import storage
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    return process(storage.Client().bucket(bucket_name), row, prefix)


def execute(bucket, jobs, prefix, workers, fn=worker):
    failures = []
    total = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(fn, bucket, row, prefix): row["name"] for row in jobs}
        for future in as_completed(pending):
            name = pending[future]
            try:
                status, docs, elapsed = future.result()
            except Exception as exc:
                print("FAILED", name, repr(exc), flush=True)
                failures.append(name)
                continue
            total += docs
            print(status, name, docs, elapsed, flush=True)
    if failures:
        raise RuntimeError(f"Retry failed shards: {failures}")
    if total != sum(r["rows"] for r in jobs):
        raise ValueError("Incomplete batch")
    print("PASS batch", len(jobs), "files", total, "rows")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--run", action="store_true", help="Enable GCS reads and writes")
    args = parser.parse_args()
    data = json.loads(args.inventory.read_text())
    jobs = plan(data, args.sample)
    prefix = "shard-builds/" + version()
    print("Target", "gs://" + data["bucket"] + "/" + prefix, flush=True)
    print("Files", len(jobs), "workers", args.workers, "rows", sum(r["rows"] for r in jobs))
    if args.sample:
        for row in jobs:
            print(row["name"], row["rows"], "rows", round(int(row["size"])/2**20, 2), "MiB")
    if args.run:
        execute(data["bucket"], jobs, prefix, args.workers)
    else:
        print("PLAN ONLY - no network access or cloud changes")


if __name__ == "__main__":
    main()
