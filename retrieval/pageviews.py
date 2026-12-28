"""Build the August 2021 user pageview lookup offline, following Assignment 1."""
import argparse
import bz2
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

SOURCE = 'https://dumps.wikimedia.org/other/pageview_complete/monthly/2021/2021-08/pageviews-202108-user.bz2'


def build_views(source, destination, batch_size=100000):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp)/'views.sqlite'
        with closing(sqlite3.connect(path)) as db, bz2.open(source,'rb') as rows:
            db.execute('CREATE TABLE views(id INTEGER PRIMARY KEY, total INTEGER NOT NULL)')
            pending = Counter()
            accepted = 0

            def flush():
                with db:
                    db.executemany('INSERT INTO views VALUES (?,?) ON CONFLICT(id) '
                                   'DO UPDATE SET total=total+excluded.total', pending.items())
                pending.clear()

            for line in rows:
                if not line.startswith(b'en.wikipedia '):
                    continue
                fields = line.split(None,5)
                if len(fields)<5 or not fields[2].isdigit() or not fields[4].isdigit():
                    continue
                pending[int(fields[2])] += int(fields[4])
                accepted += 1
                if accepted % batch_size == 0:
                    flush()
                    print('English rows:',accepted,flush=True)
            if not accepted:
                raise ValueError('No English pageviews found')
            flush()
            articles, total = db.execute('SELECT count(*), sum(total) FROM views').fetchone()
            if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('Database integrity check failed')
        path.rename(destination)
    return accepted, articles, total


def lookup(path, ids):
    if not ids:
        return []
    keys = [int(x) for x in ids]
    unique = list(dict.fromkeys(keys))
    found = {}
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        for start in range(0,len(unique),500):
            batch = unique[start:start+500]
            marks = ','.join('?' for _ in batch)
            found.update(db.execute(f'SELECT id,total FROM views WHERE id IN ({marks})',batch))
    return [found.get(k,0) for k in keys]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help=SOURCE)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    print('rows, articles, views:',build_views(args.source,args.destination))
