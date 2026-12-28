"""Ranking alternatives for the SQLite pilot. Weights are experimental."""
from collections import defaultdict
from heapq import nsmallest
from math import log1p

from .pilot import search as cosine_search
from .tokenizer import tokens

MODELS = ('cosine', 'bm25', 'bm25_title', 'hybrid')


def bm25(db, terms, k1=1.2, b=0.75):
    scores = defaultdict(float)
    n, avg_len = db.execute('SELECT count(*), avg(length) FROM docs').fetchone()
    if not avg_len:
        return scores
    for term in terms:
        row = db.execute('SELECT df FROM stats WHERE term=?', (term,)).fetchone()
        if not row:
            continue
        df = row[0]
        idf = log1p((n - df + 0.5) / (df + 0.5))
        postings = db.execute(
            'SELECT id,tf,length FROM body JOIN docs USING(id) WHERE term=?', (term,))
        for doc, tf, length in postings:
            norm = 1 - b + b * length / avg_len
            scores[doc] += idf * tf * (k1 + 1) / (tf + k1 * norm)
    return scores


def best(db, query, model='hybrid'):
    if model not in MODELS:
        raise ValueError('Unknown IR_MODEL: ' + model)
    if model == 'cosine':
        return cosine_search(db, 'body', query)
    terms = list(dict.fromkeys(tokens(query)))
    if not terms:
        return []
    scores = bm25(db, terms)
    if model != 'bm25':
        # Scale body scores into [0,1] and add distinct query term coverage.
        peak = max(scores.values(), default=1.0)
        for doc in scores:
            scores[doc] /= peak
        fields = [('title', 0.60)]
        if model == 'hybrid':
            fields.append(('anchor', 0.25))
        for field, weight in fields:
            for term in terms:
                for doc, in db.execute(f'SELECT id FROM {field} WHERE term=?', (term,)):
                    scores[doc] += weight / len(terms)
    ids = nsmallest(100, scores, key=lambda d: (-scores[d], d))
    if not ids:
        return []
    placeholders = ','.join('?' for _ in ids)
    titles = dict(db.execute(f'SELECT id,title FROM docs WHERE id IN ({placeholders})', ids))
    return [(str(d), titles[d]) for d in ids]
