"""Verify the course bucket copy and inspect Parquet footers without reading articles."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import pyarrow as pa
import pyarrow.parquet as pq


def fetch(url, token, span=None):
    headers = {"Authorization": "Bearer " + token}
    if span:
        start, end = span
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=20) as response:
                if not span:
                    return json.load(response)
                if response.status != 206:
                    raise ValueError("Server ignored range request")
                data = response.read(end - start + 1)
                if len(data) != end - start + 1:
                    raise ValueError("Short range response")
                return data
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429):
                raise
            time.sleep(2 ** attempt)


def inventory(bucket, folder, project, token):
    base = "https://storage.googleapis.com/storage/v1/b/" + quote(bucket, safe="") + "/o"
    params = dict(prefix=folder + "multistream", userProject=project,
                  fields="nextPageToken,items(name,size,crc32c,generation)")
    files = {}
    while True:
        page = fetch(base + "?" + urlencode(params), token)
        for item in page.get("items", []):
            name = item["name"][len(folder):]
            if name.endswith(".parquet") and "/" not in name:
                files[name] = item
        if not page.get("nextPageToken"):
            return base, files
        params["pageToken"] = page["nextPageToken"]


def verify(src, dst, expected=60):
    if len(src) != expected or src.keys() != dst.keys():
        raise ValueError(f"Source count {len(src)}, destination {len(dst)}, differences {src.keys() ^ dst.keys()}")
    for name in src:
        for key in ("size", "crc32c"):
            if src[name][key] != dst[name][key]:
                raise ValueError(f"{name}: {key} mismatch")


def inspect(size, read):
    start = max(0, size - 16384)
    tail = read(start, size - 1)
    length = int.from_bytes(tail[-8:-4], "little") + 8
    if tail[-4:] != b"PAR1" or not 8 < length <= min(size - 4, 16777216):
        raise ValueError("Invalid or oversized Parquet footer")
    if length > len(tail):
        tail = read(size - length, start - 1) + tail
    meta = pq.read_metadata(pa.BufferReader(b"PAR1" + tail[-length:]))
    schema = meta.schema.to_arrow_schema()
    expected = {"id": pa.int64(), "title": pa.string(), "text": pa.string(),
                "anchor_text": pa.list_(pa.struct([("id", pa.int64()), ("text", pa.string())]))}
    if not meta.num_rows or any(schema.field(k).type != t for k, t in expected.items()):
        raise ValueError(f"Unexpected schema or empty file: {schema}")
    return meta.num_rows, meta.num_row_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    _, src = inventory("wikidata20210801_preprocessed", "", args.project, token)
    base, dst = inventory(args.bucket, "wikipedia/", args.project, token)
    verify(src, dst)
    print("PASS 60 names, sizes and CRC32C values match")
    for i, name in enumerate(sorted(dst), 1):
        item = dst[name]
        url = base + "/" + quote(item["name"], safe="") + "?" + urlencode(
            dict(alt="media", generation=item["generation"]))
        rows, groups = inspect(int(item["size"]), lambda a, b: fetch(url, token, (a, b)))
        item.update(rows=rows, row_groups=groups)
        print(f"{i}/60 {name} rows={rows} groups={groups}")
    total = sum(item["rows"] for item in dst.values())
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(bucket=args.bucket, rows=total, files=dst), indent=2))
    tmp.replace(args.out)
    print("PASS schemas and footers | Total rows:", total)
    print("Largest by rows:", max(dst, key=lambda name: dst[name]["rows"]))


if __name__ == "__main__":
    main()
