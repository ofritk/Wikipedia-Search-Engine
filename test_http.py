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
