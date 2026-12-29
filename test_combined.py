import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from retrieval.combined import reorder, rerank


class CombinedTest(unittest.TestCase):
    def test_no_popularity(self):
        hits = [('4', 'Moon'), ('3', 'Sun')]
        self.assertEqual(reorder(hits, [0, 0], [0, 0], 2), hits)
        self.assertEqual(reorder([], [], [], 0), [])

    def test_title(self):
        hits = [('4', 'Red blue yellow moon'), ('3', 'Moon Moon')]
        self.assertEqual(reorder(hits, [0, 0], [0, 0], 2), hits[::-1])

    def test_local_signals(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp)/'signals.sqlite')
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    CREATE TABLE ranks (id INTEGER PRIMARY KEY, score REAL);
                    CREATE TABLE views (id INTEGER PRIMARY KEY, total INTEGER);
                    INSERT INTO ranks VALUES (3,0.8);
                    INSERT INTO views VALUES (3,1000);
                """)
            with patch.dict(os.environ, IR_PR_DB=path, IR_VIEWS_DB=path):
                hits = [('4', 'Moon'), ('3', 'Sun')]
                self.assertEqual(rerank(hits, 2), hits[::-1])
