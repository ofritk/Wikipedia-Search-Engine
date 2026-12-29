import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from retrieval.pagerank import build_ranks, lookup_ranks
from retrieval.shard import build_shard
from search_frontend import app


class RankTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root/'ranks.sqlite'

    def shard(self,name,graph):
        src = self.root/(name+'.parquet')
        dest = self.root/name
        rows = [dict(id=i,title='Test',text='example',
                     anchor_text=[dict(id=d,text='link') for d in targets])
                for i,targets in graph.items()]
        pq.write_table(pa.Table.from_pylist(rows),src)
        build_shard(src,dest)
        return dest

    def test_matrix(self):
        a = self.shard('a',{11:[33,33,22,999,15],22:[33]})
        b = self.shard('b',{33:[],44:[]})
        build_ranks([b,a],self.dest,batch=2)
        transition = np.array([[0,.5,.5,0],[0,0,1,0],[.25]*4,[.25]*4])
        expected = np.ones(4)/4
        for _ in range(10):
            expected = .15/4+.85*(expected @ transition)
        np.testing.assert_allclose(lookup_ranks(self.dest,[11,22,33,44]),expected,atol=1e-12,rtol=0)

    def test_no_edges(self):
        a = self.shard('empty',{1:[],2:[]})
        build_ranks([a],self.dest,1)
        self.assertEqual(lookup_ranks(self.dest,[1,2]),[.5,.5])

    def test_duplicate_docs(self):
        a = self.shard('a',{1:[1]})
        with self.assertRaises(ValueError):
            build_ranks([a,a],self.dest)
        self.assertFalse(self.dest.exists())

    def test_http(self):
        a = self.shard('a',{1:[2],2:[2]})
        build_ranks([a],self.dest,1)
        with patch.dict(os.environ,IR_PR_DB=str(self.dest)):
            client = app.test_client()
            result = client.post('/get_pagerank',json=['2',1,999,2]).get_json()
            np.testing.assert_allclose(result,[.925,.075,0,.925])
            self.assertTrue(all(type(v) is float for v in result))
            self.assertEqual(client.post('/get_pagerank',json=[]).get_json(),[])

    def test_large_cycle(self):
        a = self.shard('cycle',{i:[(i+1)%600] for i in range(600)})
        build_ranks([a],self.dest,2,batch=47)
        np.testing.assert_allclose(lookup_ranks(self.dest,range(600)),np.ones(600)/600)
        with self.assertRaises(FileExistsError):
            build_ranks([a],self.dest)
