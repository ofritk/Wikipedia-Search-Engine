import base64
from pathlib import Path
import tempfile
import unittest

import google_crc32c
import pyarrow as pa
import pyarrow.parquet as pq

from retrieval.batch import execute, fingerprint, plan, process


class Bucket:
    def __init__(self):
        self.data = {}
        self.fail = None
        self.downloads = 0

    def blob(self, key, generation=None):
        return Blob(self, key)

    def get_blob(self, key):
        if key in self.data:
            return self.blob(key)


class Blob:
    def __init__(self, bucket, key):
        self.bucket = bucket
        self.key = key
        raw = bucket.data.get(key, b"")
        self.size = len(raw)
        self.crc32c = base64.b64encode(google_crc32c.Checksum(raw).digest()).decode()

    def download_as_bytes(self):
        return self.bucket.data[self.key]

    def download_to_filename(self, name, **kwargs):
        self.bucket.downloads += 1
        Path(name).write_bytes(self.download_as_bytes())

    def upload_from_filename(self, name, **kwargs):
        self.upload_from_string(Path(name).read_bytes(), **kwargs)

    def upload_from_string(self, data, if_generation_match, **kwargs):
        if self.bucket.fail and self.key.endswith(self.bucket.fail):
            raise IOError("Interrupted upload")
        if self.key in self.bucket.data or if_generation_match != 0:
            raise AssertionError("Unexpected overwrite")
        if isinstance(data, str):
            data = data.encode()
        self.bucket.data[self.key] = data


def fixture():
    bucket = Bucket()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "sample.parquet"
        pq.write_table(pa.Table.from_pylist([
            dict(id=1, title="Moon", text="Moon moon", anchor_text=[dict(id=2, text="Sun")]),
            dict(id=2, title="Sun", text="Sunlight", anchor_text=[])]), src)
        row = dict(name="wikipedia/sample.parquet", rows=2, generation="100", **fingerprint(src))
        bucket.data[row["name"]] = src.read_bytes()
    return bucket, row


def local_worker(bucket_name, job, prefix):
    bucket, row = fixture()
    return process(bucket, row, prefix)


class BatchTest(unittest.TestCase):
    def test_plan(self):
        files = {}
        for i in range(60):
            name = f"multistream{i+1}_preprocessed.parquet"
            files[name] = dict(name="wikipedia/"+name, rows=100000, generation="1",
                               crc32c="abc", size=str(i+1))
        files["multistream2_preprocessed.parquet"]["rows"] += 348910
        data = dict(files=files, rows=6348910)
        sample = plan(data, True)
        self.assertEqual(len(plan(data)), 60)
        self.assertEqual([int(r["size"]) for r in sample], [60, 30, 2, 1])
        files.popitem()
        with self.assertRaises(ValueError):
            plan(data)

    def test_parallel(self):
        jobs = [dict(name=str(i), rows=2) for i in range(4)]
        self.assertEqual(execute("local", jobs, "build", 2, local_worker), 8)

    def test_resume_partial(self):
        bucket, row = fixture()
        bucket.fail = "title.parquet"
        with self.assertRaises(IOError):
            process(bucket, row, "build")
        self.assertFalse(any(k.endswith("summary.json") for k in bucket.data))
        bucket.fail = None
        self.assertEqual(process(bucket, row, "build")[0], "DONE")
        self.assertEqual(process(bucket, row, "build")[0], "SKIP")
        self.assertEqual(bucket.downloads, 2)

    def test_bad_source(self):
        bucket, row = fixture()
        row["crc32c"] = "wrong"
        with self.assertRaises(ValueError):
            process(bucket, row, "build")
        self.assertEqual(len(bucket.data), 1)

    def test_damaged_output(self):
        bucket, row = fixture()
        process(bucket, row, "build")
        key = next(k for k in bucket.data if k.endswith("body.parquet"))
        bucket.data[key] = b"changed"
        with self.assertRaises(ValueError):
            process(bucket, row, "build")
        del bucket.data[key]
        with self.assertRaises(ValueError):
            process(bucket, row, "build")
