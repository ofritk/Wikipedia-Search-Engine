from contextlib import closing
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest
import pyarrow as pa
import pyarrow.parquet as pq

from retrieval.shard import build_shard
from retrieval.merge import merge
from retrieval.pilot import build, search
from retrieval.ranking import best, MODELS


class MergeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.dest = self.base/'merged.sqlite'
        self.rows = [
            dict(id=11,title='Blue Sky',text='blue blue sky',anchor_text=[dict(id=33,text='moon sky')]),
            dict(id=22,title='Red Sun',text='red sun',anchor_text=[dict(id=999,text='unused')]),
            dict(id=33,title='Moon',text='moon sky',anchor_text=[dict(id=11,text='blue')]),
            dict(id=44,title='Stars',text='',anchor_text=[dict(id=33,text='moon')])]
        self.parts = [self.part('first',self.rows[:2]),self.part('second',self.rows[2:])]

    def part(self, name, rows):
        src = self.base/(name+'.parquet')
        pq.write_table(pa.Table.from_pylist(rows),src)
        build_shard(src,self.base/name)
        return self.base/name

    def test_matches_direct(self):
        merge(self.parts,self.dest)
        src = self.base/'all.parquet'
        pq.write_table(pa.Table.from_pylist(self.rows),src)
        with closing(sqlite3.connect(':memory:')) as direct, closing(sqlite3.connect(self.dest)) as db:
            build(src,direct,4)
            for t in ('body','title','anchor','stats'):
                sql = f'SELECT * FROM {t} ORDER BY 1,2'
                self.assertEqual(direct.execute(sql).fetchall(),db.execute(sql).fetchall())
            for query in ('sky','moon moon sky','red blue','unused','the'):
                for field in ('body','title','anchor'):
                    self.assertEqual(search(direct,field,query),search(db,field,query))
                for model in MODELS:
                    self.assertEqual(best(direct,query,model),best(db,query,model))

    def test_resume_and_global_stats(self):
        with self.assertRaises(FileNotFoundError):
            merge(self.parts+[self.base/'missing'],self.dest)
        self.assertFalse(self.dest.exists())
        counts = merge(self.parts,self.dest)
        self.assertEqual(counts['anchor'],3)
        with closing(sqlite3.connect(self.dest)) as db:
            self.assertEqual(db.execute("SELECT df FROM stats WHERE term='sky'").fetchone(),(2,))
            self.assertAlmostEqual(db.execute('SELECT norm FROM docs WHERE id=11').fetchone()[0],
                                   math.hypot(2*math.log(4),math.log(2)))
            self.assertEqual(search(db,'anchor','moon'),[('33','Moon')])
        with self.assertRaises(FileExistsError):
            merge(self.parts,self.dest)

    def test_duplicate_ids(self):
        duplicate = self.part('duplicate',self.rows[:1])
        with self.assertRaises(sqlite3.IntegrityError):
            merge(self.parts+[duplicate],self.dest)
        self.assertFalse(self.dest.exists())
