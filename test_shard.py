import tempfile
from pathlib import Path
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
from retrieval.shard import build_shard


class ShardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)/'sample.parquet'
        self.dest = Path(tmp.name)/'output'
        self.rows = [
            dict(id=10,title='Red Red',text='Moon moon the',anchor_text=[
                dict(id=20,text='Blue blue'),dict(id=20,text='grey'),
                dict(id=999,text='distant')]),
            dict(id=20,title='Empty',text=None,anchor_text=None)]

    def test_global_targets_and_counts(self):
        pq.write_table(pa.Table.from_pylist(self.rows),self.src)
        s = build_shard(self.src,self.dest)
        self.assertEqual((s['docs'],s['tokens'],s['edges'],s['outside_edges']),(2,2,2,1))
        self.assertEqual(s['title'],2)
        self.assertEqual(pq.read_table(self.dest/'body.parquet').to_pylist(),
                         [dict(term='moon',id=10,tf=2)])
        self.assertEqual(pq.read_table(self.dest/'anchor.parquet').to_pylist(),
                         [dict(term='blue',id=20),dict(term='grey',id=20),dict(term='distant',id=999)])
        with self.assertRaises(FileExistsError):
            build_shard(self.src,self.dest)

    def test_duplicate_ids(self):
        pq.write_table(pa.Table.from_pylist(self.rows*2),self.src)
        with self.assertRaises(ValueError):
            build_shard(self.src,self.dest)
        self.assertFalse(self.dest.exists())
