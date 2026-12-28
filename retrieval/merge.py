"""Reference SQLite merger for pilot shards, with per-shard checkpoints."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import time

import pyarrow.parquet as pq

SCHEMA = """
CREATE TABLE IF NOT EXISTS loaded(name TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, title TEXT, length INTEGER, norm REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS body(term TEXT, id INTEGER, tf INTEGER, PRIMARY KEY(term,id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS title(term TEXT, id INTEGER, PRIMARY KEY(term,id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS anchor(term TEXT, id INTEGER, PRIMARY KEY(term,id)) WITHOUT ROWID;
"""
FIELDS = {'docs':['id','title','length'], 'body':['term','id','tf'],
          'title':['term','id'], 'anchor':['term','id']}


def load(db, folder):
    summary = json.loads((folder/'summary.json').read_text())
    with db:
        db.execute('INSERT INTO loaded VALUES (?)', (str(folder),))
        for table, names in FIELDS.items():
            file = pq.ParquetFile(folder/(table+'.parquet'))
            if file.metadata.num_rows != summary[table]:
                raise ValueError(f'Row count mismatch: {folder}/{table}')
            verb = 'INSERT OR IGNORE' if table == 'anchor' else 'INSERT'
            marks = ','.join('?' for _ in names)
            sql = f"{verb} INTO {table}({','.join(names)}) VALUES({marks})"
            for batch in file.iter_batches(columns=names, batch_size=16384):
                db.executemany(sql, zip(*(col.to_pylist() for col in batch.columns)))


def merge(folders, dest):
    folders = [Path(p).resolve() for p in folders]
    if not folders or len(set(folders)) != len(folders):
        raise ValueError('Expected distinct input folders')
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    work = dest.with_name(dest.name+'.partial')
    with closing(sqlite3.connect(work)) as db:
        db.execute('PRAGMA cache_size=-65536')
        db.execute('PRAGMA temp_store=FILE')
        db.executescript(SCHEMA)
        done = {Path(row[0]) for row in db.execute('SELECT name FROM loaded')}
        if not done.issubset(folders):
            raise ValueError('Checkpoint belongs to different inputs')
        for folder in folders:
            if folder not in done:
                print('Loading',folder,flush=True)
                load(db,folder)
        n = db.execute('SELECT count(*) FROM docs').fetchone()[0]
        if not n:
            raise ValueError('No documents')
        print('Computing global statistics over',n,'documents',flush=True)
        db.create_function('log_idf',1,lambda df: math.log(n/df))
        db.create_function('root',1,math.sqrt)
        # Resolve targets only after all shards have been loaded.
        with db:
            db.execute('BEGIN')
            db.execute('DELETE FROM anchor WHERE NOT EXISTS (SELECT 1 FROM docs WHERE docs.id=anchor.id)')
            db.execute('CREATE TABLE stats(term TEXT PRIMARY KEY, df INTEGER, idf REAL) WITHOUT ROWID')
            db.execute('INSERT INTO stats SELECT term,count(*),log_idf(count(*)) FROM body GROUP BY term')
            db.execute('''CREATE TEMP TABLE norms AS SELECT id,root(sum((tf*idf)*(tf*idf))) AS val
                          FROM body JOIN stats USING(term) GROUP BY id''')
            db.execute('CREATE UNIQUE INDEX norms_idx ON norms(id)')
            db.execute('UPDATE docs SET norm=coalesce((SELECT val FROM norms WHERE norms.id=docs.id),0)')
            counts = {t:db.execute(f'SELECT count(*) FROM {t}').fetchone()[0]
                      for t in (*FIELDS,'stats')}
            if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('Invalid SQLite database')
    work.rename(dest)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('folders',type=Path,nargs='+')
    args = parser.parse_args()
    start = time.monotonic()
    print(merge(args.folders,args.destination))
    print('PASS merge',args.destination.stat().st_size,'bytes',round(time.monotonic()-start,2),'seconds')
