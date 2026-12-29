"""Full-corpus WSGI entry point. Validate files before accepting traffic."""
import os
from pathlib import Path

from retrieval.engine import open_index
from retrieval.pagerank import lookup_ranks
from retrieval.pageviews import lookup
from retrieval.ranking import MODELS
from search_frontend import app


def configure():
    root = Path(os.environ.get('IR_INDEX_DIR') or 'index').resolve()
    model = os.environ.get('IR_MODEL', 'combined')
    if model not in MODELS + ('combined',):
        raise ValueError('Unknown IR_MODEL: ' + model)
    os.environ.update(IR_INDEX_DIR=str(root), IR_MODEL=model)
    ranks = os.environ.setdefault('IR_PR_DB', str(root/'pagerank.sqlite'))
    views = os.environ.setdefault('IR_VIEWS_DB', str(root/'views.sqlite'))
    index = open_index(str(root))
    if index.n != 6348910:
        raise ValueError('Expected the complete 2021 Wikipedia index')
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(index.uri, uri=True)) as db:
        for table in ('body','anchor','title'):
            db.execute(f'SELECT term,pos,df FROM {table} LIMIT 1').fetchone()
        if not db.execute('SELECT title FROM titles WHERE ix=?', (index.n-1,)).fetchone():
            raise ValueError('Incomplete title lookup')
    if lookup_ranks(ranks,[int(index.ids[0])])[0] <= 0 or lookup(views,[15580374])[0] != 181126232:
        raise ValueError('Check the rank and August 2021 pageview databases')


configure()
