import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import google_crc32c
from retrieval.merge_inputs import PARTS, stage, validate, version


class Source:
    def blob(self, key):
        return self

    def download_to_filename(self, path, **kwargs):
        Path(path).write_bytes(b"sample")


class MergeInputsTest(unittest.TestCase):
    def setUp(self):
        self.inventory = dict(files={}, rows=6348910)
        self.manifest = dict(shards=[], outputs={})
        crc = base64.b64encode(google_crc32c.Checksum(b"sample").digest()).decode()
        for i in range(60):
            stem = f"multistream{i+1}_preprocessed"
            name = stem+".parquet"
            row = dict(name="wikipedia/"+name, size="42", generation="1",
                       rows=100000 if i else 448910, crc32c=crc)
            self.inventory["files"][name] = row
            objects = {p+".parquet": dict(size=6, crc32c=crc) for p in PARTS}
            path = f"shard-builds/{version()}/{stem}/1/summary.json"
            self.manifest["shards"].append(dict(input=row, objects=objects, summary=path))
            self.manifest["outputs"][stem] = dict(rows=row["rows"], bytes=30)
        self.metrics = dict(unique_ids=6348910, version=version(), total_bytes=1800,
                            totals=dict(docs=6348910), replay=dict(skipped=60, built=0))

    def check(self):
        return validate(self.inventory, self.manifest, self.metrics)

    def test_totals(self):
        self.assertEqual(self.check(), dict.fromkeys(PARTS, 360))

    def test_duplicate(self):
        self.manifest["shards"][1] = self.manifest["shards"][0]
        with self.assertRaises(ValueError):
            self.check()

    def test_missing_part(self):
        del self.manifest["shards"][0]["objects"]["body.parquet"]
        with self.assertRaises(ValueError):
            self.check()

    def test_staging(self):
        self.check()
        with TemporaryDirectory() as dest:
            args = (Source(), self.manifest, dest, ["title"])
            self.assertEqual(stage(*args), 60)
            self.assertEqual(stage(*args), 0)
            next(Path(dest).glob("*/title.parquet")).write_bytes(b"broken")
            with self.assertRaises(ValueError):
                stage(*args)
