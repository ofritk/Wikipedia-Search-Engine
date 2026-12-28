from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from retrieval.merge import merge
from retrieval.packed import BODY, DOC, FIELDS, build
from retrieval.shard import build_shard


class PackedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root/"index"
        self.folders = []
        for i in range(3):
            rows = []
            for j in range(10):
                doc = 1000 - 3*(10*i+j)
                rows.append(dict(id=doc, title="Moon Moon "+str(doc),
                                 text="shared sun sun כוכב token"+str(j) if j else "",
                                 anchor_text=[dict(id=1000, text="Sun light"),
                                              dict(id=9999, text="outside"),
                                              dict(id=997, text="sun")]))
            src = self.root/f"{i}.parquet"
            pq.write_table(pa.Table.from_pylist(rows),src)
            folder = self.root/f"part{i}"
            build_shard(src,folder)
            self.folders.append(folder)

    def test_reference(self):
        ref = self.root/"reference.sqlite"
        merge(self.folders, ref)
        result = build(self.folders, self.dest, buckets=2, batch_size=4)
        self.assertEqual(result["anchor"]["postings"], 3)
        ids = np.load(self.dest/"ids.npy")
        with closing(sqlite3.connect(ref)) as old, closing(sqlite3.connect(self.dest/"terms.sqlite")) as db:
            rows = old.execute("SELECT id,title,length,norm FROM docs ORDER BY id").fetchall()
            expected_ids, titles, lengths, norms = zip(*rows)
            np.testing.assert_array_equal(ids, expected_ids)
            np.testing.assert_array_equal(np.load(self.dest/"lengths.npy"), lengths)
            np.testing.assert_allclose(np.load(self.dest/"norms.npy"), norms, rtol=1e-12)
            self.assertEqual(db.execute("SELECT * FROM titles ORDER BY ix").fetchall(),list(enumerate(titles)))
            for field in FIELDS:
                data = np.fromfile(self.dest/(field+".bin"), BODY if field=="body" else DOC)
                obtained = []
                for t, pos, df in db.execute(f"SELECT * FROM {field} ORDER BY term"):
                    for record in data[pos:pos+df]:
                        if field == "body":
                            obtained.append((t, int(ids[record["doc"]]), int(record["tf"])))
                        else:
                            obtained.append((t, int(ids[record])))
                self.assertEqual(obtained, old.execute(f"SELECT * FROM {field} ORDER BY term,id").fetchall())

    def test_duplicate_document(self):
        path = self.folders[1]/"docs.parquet"
        path.write_bytes((self.folders[0]/"docs.parquet").read_bytes())
        with self.assertRaisesRegex(ValueError, "invalid IDs"):
            build(self.folders, self.dest)
        self.assertFalse(self.dest.exists())

    def test_invalid_length(self):
        path = self.folders[0]/"docs.parquet"
        table = pq.read_table(path)
        pq.write_table(table.set_column(2,"length",pa.array([0]*10)),path)
        with self.assertRaisesRegex(ValueError, "lengths"):
            build(self.folders, self.dest, buckets=1)
        self.assertFalse(self.dest.exists())

    def test_no_postings(self):
        src = self.root/"empty.parquet"
        pq.write_table(pa.Table.from_pylist([dict(id=7, title="", text="", anchor_text=[])]),src)
        part = self.root/"empty"
        build_shard(src,part)
        result = build([part], self.dest)
        self.assertEqual(result["body"]["postings"], 0)
        self.assertEqual(np.load(self.dest/"norms.npy")[0], 0)

    def test_large_tf(self):
        root = self.folders[0]
        tf = 70000
        pq.write_table(pa.table(dict(id=[1000], title=["Sun"], length=[tf])),root/"docs.parquet")
        pq.write_table(pa.table(dict(term=["sun"], id=[1000], tf=[tf])),root/"body.parquet")
        pq.write_table(pa.table(dict(term=["sun"], id=[1000])),root/"title.parquet")
        build([root], self.dest)
        self.assertEqual(np.fromfile(self.dest/"body.bin", BODY)["tf"][0], tf)
