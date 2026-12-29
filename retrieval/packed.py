"""Build disk-backed inverted lists. Offsets count records, not bytes."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pyarrow.compute as pc

FIELDS = ("title", "anchor", "body")
BODY = np.dtype([("doc", "<u4"), ("tf", "<u4")])
DOC = np.dtype("<u4")


def documents(con, db, files, out):
    con.execute("""
        CREATE TABLE docs AS SELECT id, title, length,
            (row_number() OVER (ORDER BY id) - 1)::UINTEGER AS ix
        FROM read_parquet(?)
    """, [files])
    n, unique = con.execute("SELECT count(*), count(DISTINCT id) FROM docs").fetchone()
    if not n or n != unique or n >= 2**32:
        raise ValueError("Empty corpus, invalid IDs or too many documents")
    db.execute("CREATE TABLE titles (ix INTEGER PRIMARY KEY, title TEXT)")
    ids = np.empty(n, dtype="<i8")
    lengths = np.empty(n, dtype="<i8")
    offset = 0
    for batch in con.execute("SELECT id, length, title FROM docs ORDER BY ix").fetch_record_batch(65536):
        end = offset + batch.num_rows
        ids[offset:end] = batch.column(0).to_numpy()
        lengths[offset:end] = batch.column(1).to_numpy()
        db.executemany("INSERT INTO titles VALUES (?,?)",
                       enumerate(batch.column(2).to_pylist(), offset))
        offset = end
    if offset != n or (lengths < 0).any() or (np.diff(ids) <= 0).any():
        raise ValueError("Invalid document metadata")
    np.save(out / "ids.npy", ids)
    np.save(out / "lengths.npy", lengths)
    return lengths


def write_group(reader, handle, db, field, start):
    """Carry the last term across Arrow batches, including very long lists."""
    pending = None
    previous_id = -1
    offset = start
    counts = []
    for batch in reader:
        if not batch.num_rows:
            continue
        terms = pc.run_end_encode(batch.column(0))
        names = terms.values.to_pylist()
        ends = terms.run_ends.to_numpy().astype(np.int64)
        sizes = np.diff(ends, prepend=0)
        ids = batch.column(1).to_numpy()
        bad = ids[1:] <= ids[:-1]
        bad[ends[:-1]-1] = False
        if bad.any():
            raise ValueError("Repeated or unordered posting")
        if field == "body":
            tf = batch.column(2).to_numpy()
            if not np.all((tf > 0) & (tf <= 4294967295)):
                raise ValueError("Invalid term frequency")
            records = np.empty(len(ids), dtype=BODY)
            records["doc"], records["tf"] = ids, tf
        else:
            records = ids.astype(DOC, copy=False)
        records.tofile(handle)
        rows = []
        if pending is not None:
            if pending[0] == names[0]:
                if ids[0] <= previous_id:
                    raise ValueError("Repeated posting at batch boundary")
                sizes[0] += pending[2]
            else:
                rows.append(pending)
        previous_id = int(ids[-1])
        positions = offset + ends - sizes
        pending = (names[-1], int(positions[-1]), int(sizes[-1]))
        rows.extend(zip(names[:-1], positions[:-1].tolist(), sizes[:-1].tolist()))
        db.executemany(f"INSERT INTO {field} VALUES (?,?,?)", rows)
        if field == "body":
            counts.extend(row[2] for row in rows)
        offset += len(ids)
    if pending is not None:
        db.execute(f"INSERT INTO {field} VALUES (?,?,?)", pending)
        if field == "body":
            counts.append(pending[2])
    return offset, counts


def accumulate(path, start, counts, norms, totals):
    """Stream one hash partition. Document frequency is already global per term."""
    if not counts:
        return
    df = np.asarray(counts, dtype=np.int64)
    if np.any(df > len(norms)):
        raise ValueError("Invalid document frequency")
    ends = np.cumsum(df)
    data = np.memmap(path, mode="r", dtype=BODY, offset=start*BODY.itemsize, shape=(int(ends[-1]),))
    idf = np.log(len(norms) / df)
    step = 1 << 20
    for a in range(0, len(data), step):
        records = data[a:a+step]
        terms = np.searchsorted(ends, np.arange(a, a+len(records)), side="right")
        weights = records["tf"] * idf[terms]
        np.add.at(norms, records["doc"], weights * weights)
        np.add.at(totals, records["doc"], records["tf"])


def build_field(con, db, field, paths, out, norms, totals, buckets, batch_size):
    db.execute(f"CREATE TABLE {field} (term TEXT PRIMARY KEY, pos INTEGER, df INTEGER) WITHOUT ROWID")
    count = 0
    path = out / (field + ".bin")
    tf = ", p.tf" if field == "body" else ""
    with TemporaryDirectory(dir=out) as tmp, path.open("wb") as handle:
        # All occurrences of a term go to one bucket, even across different shards.
        dest = tmp.replace("'", "''")
        con.execute(f"""
            COPY (SELECT p.term, d.ix {tf}, hash(p.term) % {buckets} AS bucket
                  FROM read_parquet(?) p JOIN docs d ON d.id=p.id)
            TO '{dest}' (FORMAT PARQUET, PARTITION_BY (bucket), COMPRESSION SNAPPY)
        """, [paths])
        groups = sorted(Path(tmp).glob("bucket=*"))
        for i, folder in enumerate(groups, 1):
            distinct = "DISTINCT" if field == "anchor" else ""
            cols = "term, ix, tf" if field == "body" else "term, ix"
            files = [str(f) for f in folder.glob("*.parquet")]
            reader = con.execute(f"SELECT {distinct} {cols} FROM read_parquet(?) ORDER BY term, ix",
                                 [files]).fetch_record_batch(batch_size)
            start = count
            count, dfs = write_group(reader, handle, db, field, start)
            handle.flush()
            if field == "body":
                if sum(dfs) != count-start:
                    raise ValueError("Body offsets mismatch")
                accumulate(path, start, dfs, norms, totals)
            db.commit()
            if i % 8 == 0 or i == len(groups):
                print(field, i, "/", len(groups), "postings", count, flush=True)
    terms, total = db.execute(f"SELECT count(*), coalesce(sum(df),0) FROM {field}").fetchone()
    width = BODY.itemsize if field == "body" else DOC.itemsize
    if count != total or path.stat().st_size != width * count:
        raise ValueError("Invalid posting file: " + field)
    return dict(terms=terms, postings=count, bytes=path.stat().st_size)


def build(folders, destination, buckets=64, batch_size=262144, threads=4, memory_gb=4, expected=None):
    folders = [Path(f).resolve() for f in folders]
    dest = Path(destination).resolve()
    if dest.exists():
        raise FileExistsError(dest)
    if not folders or len(set(folders)) != len(folders) or min(buckets,batch_size,threads,memory_gb)<1:
        raise ValueError("Invalid build parameters")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as work:
        out = Path(work)/"index"
        out.mkdir()
        config = {"threads":str(threads), "memory_limit":f"{memory_gb}GB",
                  "temp_directory":str(Path(work)/"spill"), "preserve_insertion_order":"false"}
        with closing(duckdb.connect(config=config)) as con, closing(sqlite3.connect(out/"terms.sqlite")) as db:
            db.execute("PRAGMA cache_size=-131072")
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            lengths = documents(con, db, [str(f/"docs.parquet") for f in folders], out)
            result = dict(format=1, docs=len(lengths), tokens=int(lengths.sum()))
            norms = np.zeros(len(lengths))
            totals = np.zeros_like(lengths)
            for field in FIELDS:
                paths = [str(f/(field+".parquet")) for f in folders]
                before = con.execute("SELECT count(*) FROM read_parquet(?)", [paths]).fetchone()[0]
                print("Building", field, before, flush=True)
                result[field] = build_field(con, db, field, paths, out, norms, totals, buckets, batch_size)
                result[field]["input_rows"] = before
                if field != "anchor" and before != result[field]["postings"]:
                    raise ValueError("Unknown document ID in " + field)
            if not np.array_equal(totals, lengths) or not np.isfinite(norms).all():
                raise ValueError("Document lengths or weights mismatch")
            if expected is not None:
                for key in ("docs","tokens",*FIELDS):
                    value = result[key]["input_rows"] if key in FIELDS else result[key]
                    if value != expected[key]:
                        raise ValueError("Mismatch with run totals: " + key)
            np.save(out/"norms.npy", np.sqrt(norms))
            db.commit()
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("Invalid dictionary")
        (out/"index.json").write_text(json.dumps(result, indent=2))
        out.rename(dest)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-gb", type=int, default=4)
    args = parser.parse_args()
    folders = sorted(f.parent for f in args.inputs.glob("*/docs.parquet"))
    expected = json.loads(args.metrics.read_text())["totals"]
    print(json.dumps(build(folders, args.destination, threads=args.threads,
                           memory_gb=args.memory_gb, expected=expected), indent=2))
