import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from search_frontend import app
from retrieval.pilot import build


class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        dbpath = Path(tmp.name) / 'sample.sqlite'
        src = dbpath.with_suffix('.parquet')
        rows = [
            (1, 'Red Moon', 'red red moon', [(2,'blue blue'), (2,'blue'), (999,'absent')]),
            (2, 'Blue Moon', 'blue moon', [(1,'blue red')]),
            (3, 'Red Star', 'star', [])]
        rows.extend((i,'Ocean '+str(i),'ocean',[(i,'water')]) for i in range(4,109))
        pq.write_table(pa.Table.from_pylist([
            dict(id=i,title=t,text=s,anchor_text=[dict(id=d,text=a) for d,a in links])
            for i,t,s,links in rows]),src)
        db = sqlite3.connect(dbpath)
        try:
            build(src,db,len(rows))
        finally:
            db.close()
        env = patch.dict(os.environ, IR_DB=str(dbpath))
        env.start()
        cls.addClassCleanup(env.stop)
        cls.client = app.test_client()

    def query(self, route, text):
        r = self.client.get('/'+route,query_string={'query':text})
        self.assertEqual(r.status_code,200)
        self.assertTrue(r.is_json)
        return r.get_json()

    def test_empty(self):
        for route in ['search','search_body','search_title','search_anchor']:
            for q in ['', 'the and','absent']:
                self.assertEqual(self.query(route,q),[])

    def test_body(self):
        self.assertEqual(self.query('search_body','moon'),[['2','Blue Moon'],['1','Red Moon']])

    def test_title(self):
        self.assertEqual(self.query('search_title','star red red'),[['3','Red Star'],['1','Red Moon']])

    def test_anchor_targets(self):
        self.assertEqual(self.query('search_anchor','blue blue red'),[['1','Red Moon'],['2','Blue Moon']])

    def test_limits(self):
        for endpoint in ['search','search_body']:
            self.assertEqual(len(self.query(endpoint,'ocean')),100)
        self.assertEqual(len(self.query('search_title','ocean')),105)
        self.assertEqual(len(self.query('search_anchor','water')),105)

    def test_cosine_baseline(self):
        with patch.dict(os.environ, IR_MODEL='cosine'):
            self.assertEqual(self.query('search','moon'), self.query('search_body','moon'))

    def test_bm25_length(self):
        with patch.dict(os.environ, IR_MODEL='bm25'):
            self.assertEqual(self.query('search','moon'),[['2','Blue Moon'],['1','Red Moon']])
            self.assertEqual(self.query('search','water'),[])

    def test_bm25_formula(self):
        import math
        from retrieval.ranking import bm25
        from contextlib import closing
        with closing(sqlite3.connect(os.environ['IR_DB'])) as db:
            actual = bm25(db,['red'])
        expected = math.log(109/1.5)*4.4/(2+1.2*(0.25+0.75*3*108/111))
        self.assertAlmostEqual(actual[1],expected)

    def test_title_expansion(self):
        with patch.dict(os.environ, IR_MODEL='bm25_title'):
            self.assertEqual(self.query('search','red'),[['1','Red Moon'],['3','Red Star']])
            self.assertEqual(self.query('search','water'),[])

    def test_anchor_expansion(self):
        with patch.dict(os.environ, IR_MODEL='hybrid'):
            self.assertEqual(self.query('search','water')[0],['4','Ocean 4'])
            self.assertEqual(len(self.query('search','water')),100)
            self.assertEqual(self.query('search','red blue'),self.query('search','red blue blue'))

    def test_required_routes_stay_separate(self):
        for model in ('cosine','bm25','bm25_title','hybrid'):
            with patch.dict(os.environ,IR_MODEL=model):
                self.assertEqual(self.query('search_body','red'),[['1','Red Moon']])
                self.assertEqual(len(self.query('search_title','red')),2)
                self.assertEqual(len(self.query('search_anchor','water')),105)
