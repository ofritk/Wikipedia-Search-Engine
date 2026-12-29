import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from retrieval.engine import Engine, open_index
from retrieval.packed import build
from retrieval.pilot import build as pilot, search
from retrieval.ranking import best, MODELS
from retrieval.shard import build_shard
from search_frontend import app


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.path = root/'index'
        src = root/'input.parquet'
        rows = [dict(id=3*i, title='Ocean Moon' if i==1 else 'Ocean',
                     text='sky red red' if i%2 else 'sky blue',
                     anchor_text=[dict(id=3*i,text='light'),dict(id=3,text='sun sun')])
                for i in range(602,0,-1)]
        pq.write_table(pa.Table.from_pylist(rows),src)
        cls.ref = sqlite3.connect(':memory:')
        cls.addClassCleanup(cls.ref.close)
        pilot(src,cls.ref,len(rows))
        build_shard(src,root/'part')
        build([root/'part'],cls.path,buckets=2)
        cls.engine = Engine(cls.path)
        cls.addClassCleanup(open_index.cache_clear)

    def test_models(self):
        for model in MODELS:
            for q in ('sky','red red blue','moon sun light','missing','the',''):
                self.assertEqual(self.engine.search('best',q,model),best(self.ref,q,model), (model,q))

    def test_routes(self):
        with patch.dict(os.environ,IR_INDEX_DIR=str(self.path),IR_MODEL='bm25'), app.test_client() as client:
            for field,q in [('body','red blue blue'),('title','moon ocean ocean'),('anchor','light sun sun')]:
                r = client.get('/search_'+field,query_string={'query':q})
                self.assertEqual(r.get_json(),[list(x) for x in search(self.ref,field,q)])
            self.assertEqual(client.get('/search?query=sky').get_json(),
                             [list(x) for x in best(self.ref,'sky','bm25')])

    def test_truncated(self):
        file = self.path/'body.bin'
        data = file.read_bytes()
        try:
            file.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                Engine(self.path)
        finally:
            file.write_bytes(data)

    def test_combined_routes(self):
        with patch.dict(os.environ, IR_INDEX_DIR=str(self.path), IR_MODEL='combined'), \
                patch('retrieval.engine.rerank', side_effect=lambda hits,n: hits[::-1]) as fn, \
                app.test_client() as client:
            self.assertEqual(client.get('/search?query=sky').get_json()[0][0],'600')
            for field in ('title','body','anchor'):
                self.assertEqual(client.get('/search_'+field+'?query=sky').status_code,200)
            fn.assert_called_once()
