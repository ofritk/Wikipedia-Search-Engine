"""Offline PageRank on the article graph. Stage 8 emits unique edges per source."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

import numpy as np


def pairs(folder, columns, batch):
    import pyarrow.parquet as pq
    name = 'docs' if columns == ['id'] else 'edges'
    file = pq.ParquetFile(folder/(name+'.parquet'))
    for part in file.iter_batches(columns=columns, batch_size=batch):
        if any(c.null_count for c in part.columns):
            raise ValueError('Null graph ID')
        yield tuple(c.to_numpy() for c in part.columns)


def positions(ids, values):
    idx = np.searchsorted(ids, values)
    mask = idx < len(ids)
    mask[mask] = ids[idx[mask]] == values[mask]
    return idx, mask


def build_ranks(folders, destination, iterations=10, batch=500000):
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError(dest)
    if iterations < 1 or batch < 1 or not folders:
        raise ValueError('Expected input shards and positive iterations and batch size')
    folders = [Path(f) for f in folders]
    ids = np.sort(np.concatenate([v.copy() for f in folders for v, in pairs(f,['id'],batch)]))
    n = len(ids)
    if not n or n >= 2**32 or np.any(ids[1:] == ids[:-1]):
        raise ValueError('Expected distinct article IDs and 0 < N < 2**32')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        binary = Path(tmp)/'edges.bin'
        degree = np.zeros(n,dtype=np.int64)
        excluded = 0
        with binary.open('wb') as stream:
            for f in folders:
                for src,dst in pairs(f,['source','target'],batch):
                    u, valid = positions(ids,src)
                    if not valid.all():
                        raise ValueError('Source missing from document set')
                    v, keep = positions(ids,dst)
                    excluded += int((~keep).sum())
                    np.add.at(degree,u[keep],1)
                    np.column_stack((u[keep],v[keep])).astype('<u4').tofile(stream)
        print('Documents:',n,'edges:',int(degree.sum()),'excluded:',excluded,flush=True)
        dangling = degree == 0
        degree[dangling] = 1
        rank = np.full(n,1.0/n)
        for step in range(iterations):
            new = np.full(n,(0.15+0.85*rank[dangling].sum())/n)
            weight = 0.85*rank/degree
            with binary.open('rb') as stream:
                while True:
                    edges = np.fromfile(stream,dtype='<u4',count=2*batch).reshape(-1,2)
                    if not len(edges):
                        break
                    np.add.at(new,edges[:,1],weight[edges[:,0]])
            if not np.isclose(new.sum(),1,rtol=1e-9,atol=1e-12):
                raise ArithmeticError('Probability mass changed')
            print('Iteration',step+1,'L1 change',float(np.abs(new-rank).sum()),flush=True)
            rank = new
        path = Path(tmp)/'ranks.sqlite'
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE ranks(id INTEGER PRIMARY KEY, score REAL NOT NULL)')
            db.executemany('INSERT INTO ranks VALUES (?,?)',((int(i),float(r)) for i,r in zip(ids,rank)))
        path.rename(dest)


def lookup_ranks(path, ids):
    if not ids:
        return []
    keys = [int(i) for i in ids]
    unique = list(dict.fromkeys(keys))
    found = {}
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        for start in range(0,len(unique),500):
            part = unique[start:start+500]
            marks = ','.join('?' for _ in part)
            found.update(db.execute(f'SELECT id,score FROM ranks WHERE id IN ({marks})',part))
    return [found.get(i,0.0) for i in keys]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--iterations',type=int,default=10)
    args = parser.parse_args()
    build_ranks(args.folders,args.destination,args.iterations)
    print('PASS PageRank')
