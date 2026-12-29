"""Read-only search over format 1. Only file mappings are shared across queries."""
from collections import Counter
from contextlib import closing
from functools import lru_cache
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from .combined import rerank
from .ranking import MODELS
from .tokenizer import tokens


def ranked(scores, limit=None):
    """Resolve ties at the cutoff by ascending wiki ID (internal IDs are sorted)."""
    hits = np.flatnonzero(scores > 0)
    values = scores[hits]
    if limit and len(hits) > limit:
        threshold = np.partition(values, len(values) - limit)[-limit]
        above = hits[values > threshold]
        tied = hits[values == threshold][:limit - len(above)]
        hits = np.concatenate((above, tied))
    return hits[np.lexsort((hits, -scores[hits]))]


class Engine:
    def __init__(self, directory):
        root = Path(directory).resolve()
        meta = json.loads((root/'index.json').read_text())
        self.n = meta['docs']
        if meta['format'] != 1 or self.n <= 0:
            raise ValueError('Unsupported or empty index')
        self.ids, self.lengths, self.norms = [
            np.load(root/(name+'.npy'), mmap_mode='r', allow_pickle=False)
            for name in ('ids', 'lengths', 'norms')]
        if any(x.shape != (self.n,) for x in (self.ids,self.lengths,self.norms)):
            raise ValueError('Index array size mismatch')
        if (np.any(self.ids[1:] <= self.ids[:-1]) or np.any(self.lengths < 0)
                or int(self.lengths.sum()) != meta['tokens']
                or not np.isfinite(self.norms).all() or np.any(self.norms < 0)):
            raise ValueError('Invalid document metadata')
        self.avg = meta['tokens'] / self.n
        self.uri = (root/'terms.sqlite').as_uri() + '?mode=ro&immutable=1'
        self.data = {}
        for field in ('body','title','anchor'):
            path = root/(field+'.bin')
            width = 2 if field == 'body' else 1
            count = meta[field]['postings']
            if path.stat().st_size != count * width * 4 or path.stat().st_size != meta[field]['bytes']:
                raise ValueError('Posting size mismatch: '+field)
            raw = np.memmap(path, dtype='<u4', mode='r') if count else np.empty(0, dtype='<u4')
            self.data[field] = raw.reshape(count, width)

    def posting(self, db, field, term):
        data = self.data[field]
        row = db.execute(f'SELECT pos,df FROM {field} WHERE term=?', (term,)).fetchone()
        if not row:
            return data[:0]
        pos, df = row
        if pos < 0 or not 0 < df <= self.n or pos + df > len(data):
            raise ValueError('Invalid posting offset')
        return data[pos:pos+df]

    def score(self, db, field, terms, model, anchor_weight=None):
        scores = np.zeros(self.n, dtype=np.float64)
        if field in ('title','anchor'):
            for term in terms:
                scores[self.posting(db, field, term)[:,0]] += 1
            return ranked(scores)
        cosine = field == 'body' or model == 'cosine'
        q2 = 0.0
        for term, freq in terms.items():
            rows = self.posting(db, 'body', term)
            df = len(rows)
            if not df:
                continue
            docs, tf = rows.T
            if cosine:
                idf = math.log(self.n / df)
                q2 += (freq * idf)**2
                scores[docs] += tf * (freq * idf**2)
            else:
                idf = math.log1p((self.n - df + .5) / (df + .5))
                norm = 1.2 * (.25 + .75 * self.lengths[docs] / self.avg)
                scores[docs] += idf * tf * 2.2 / (tf + norm)
        if cosine and q2:
            hits = np.flatnonzero(scores)
            scores[hits] /= self.norms[hits] * math.sqrt(q2)
        elif not cosine and model != 'bm25':
            peak = scores.max()
            if peak:
                scores /= peak
            anchor = .40 if model == 'combined' else .25
            if anchor_weight is not None:
                anchor = anchor_weight
            for name, weight in [('title', .60), ('anchor', anchor)]:
                if name == 'anchor' and model not in ('hybrid', 'combined'):
                    continue
                for term in terms:
                    scores[self.posting(db, name, term)[:,0]] += weight / len(terms)
        return ranked(scores, 100)

    def search(self, field, query, model='hybrid', *, anchor_weight=None):
        if field not in ('best','body','anchor','title') or (field=='best' and model not in MODELS + ('combined',)):
            raise ValueError('Unknown search mode')
        terms = Counter(tokens(query))
        if not terms:
            return []
        result = []
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            db.execute('PRAGMA mmap_size=1073741824')
            order = self.score(db, field, terms, model, anchor_weight)
            for start in range(0, len(order), 500):
                batch = order[start:start+500].tolist()
                marks = ','.join('?' for _ in batch)
                titles = dict(db.execute(f'SELECT ix,title FROM titles WHERE ix IN ({marks})',batch))
                result.extend((str(self.ids[ix]), titles[ix]) for ix in batch)
        if field == 'best' and model == 'combined':
            return rerank(result, self.n)
        return result


@lru_cache(maxsize=1)
def open_index(directory):
    return Engine(directory)
