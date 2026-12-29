import bz2
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from retrieval.pageviews import build_views, lookup
from search_frontend import app


class ViewsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)/'sample.bz2'
        self.db = Path(tmp.name)/'views.sqlite'
        self.src.write_bytes(bz2.compress(
            b'en.wikipedia Rome 10 desktop 12 A12\n'
            b'en.wikipedia City 20 desktop 9 A9\n'
            b'fr.wikipedia Rome 10 desktop 11 A11\n'
            b'en.wikipedia Rome null desktop 2 A2\n'
            b'en.wikipedia Rome 10 desktop null A2\n'
            b'en.wikipedia Rome 10 mobile-web 4 A4\n'))

    def test_sums_and_filters(self):
        self.assertEqual(build_views(self.src,self.db,2),(3,2,25))
        self.assertEqual(lookup(self.db,[10,20]),[16,9])
        with self.assertRaises(FileExistsError):
            build_views(self.src,self.db)

    def test_endpoint(self):
        build_views(self.src,self.db)
        with patch.dict(os.environ,IR_VIEWS_DB=str(self.db)):
            for ids, expected in [([],[]),([20,'10',404,20],[9,16,0,9])]:
                result = app.test_client().post('/get_pageview',json=ids)
                self.assertEqual(result.status_code,200)
                self.assertEqual(result.get_json(),expected)
                self.assertTrue(all(type(x) is int for x in result.get_json()))

    def test_large_request(self):
        build_views(self.src,self.db)
        self.assertEqual(lookup(self.db,list(range(100,1300))+[10]),[0]*1200+[16])

    def test_truncated_input(self):
        self.src.write_bytes(self.src.read_bytes()[:-6])
        with self.assertRaises(EOFError):
            build_views(self.src,self.db,1)
        self.assertFalse(self.db.exists())
