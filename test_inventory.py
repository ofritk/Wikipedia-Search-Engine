import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from retrieval.inventory import inspect, verify


class InventoryTest(unittest.TestCase):
    def test_copy(self):
        src = {"a": {"size": "42", "crc32c": "xx"}}
        verify(src, src, 1)
        for dst in ({}, {"a": {"size": "42", "crc32c": "yy"}}):
            with self.assertRaises(ValueError):
                verify(src, dst, 1)

    def test_ranges(self):
        for n in (1, 80):
            table = pa.table({"id": [1] * n, "title": ["a"] * n, "text": ["b"] * n,
                              "anchor_text": [[{"id": 2, "text": "link"}]] * n})
            stream = pa.BufferOutputStream()
            pq.write_table(table, stream, row_group_size=1)
            data = stream.getvalue().to_pybytes()
            reads = []

            def read(a, b):
                reads.append((a, b))
                return data[a:b + 1]

            self.assertEqual(inspect(len(data), read), (n, n))
            self.assertEqual(len(reads), 1 if n == 1 else 2)
            with self.assertRaises(ValueError):
                inspect(len(data) - 1, read)
