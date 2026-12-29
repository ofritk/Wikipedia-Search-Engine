import json
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import evaluate, metrics
from evaluation.split_queries import split_queries


class EvaluationTests(unittest.TestCase):
    def test_split(self):
        queries = json.loads(Path(__file__).with_name('queries_train.json').read_text())
        groups = split_queries(queries)
        self.assertEqual(groups, split_queries(list(reversed(queries))))
        self.assertEqual((len(groups['dev']), len(groups['holdout'])), (24, 6))
        self.assertEqual(set(groups['dev'] + groups['holdout']), set(queries))

    def test_duplicate_positions(self):
        self.assertEqual(metrics.precision_at_k([1,2], ['1',1,2], 3), .667)
        self.assertEqual(metrics.average_precision([1,2], ['1',1,2]), .833)

    def test_course_metrics(self):
        self.assertEqual(metrics.f1_at_k(range(50), range(5), 30), .182)
        self.assertEqual(metrics.results_quality([1], []), 0)
        self.assertEqual(metrics.results_quality([1], [1]), 1)

    def test_ranking(self):
        with patch.object(evaluate, 'request_results', return_value=[['42','Moon']]):
            row = evaluate.evaluate_query('http://localhost','moon',[42])
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(row['quality'], 1)

    def test_timeout(self):
        with patch.object(evaluate, 'request_results', side_effect=TimeoutError):
            row = evaluate.evaluate_query('http://localhost','moon',[42])
        self.assertEqual(row['status'],'timeout')
        self.assertEqual(row['quality'],0)
