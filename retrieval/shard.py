"""Emit intermediate records for one shard. Merge anchors globally by (term,id)."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import pyarrow as pa
import pyarrow.parquet as pq

from .tokenizer import tokens


def convert(src, output):
    source = pq.ParquetFile(src)
    columns = ['id', 'title', 'text', 'anchor_text']
    if not set(columns).issubset(source.schema_arrow.names):
        raise ValueError('Input is missing wiki columns')
    local_ids = set()
    for batch in source.iter_batches(columns=['id']):
        for doc in batch.column(0).to_pylist():
            if doc is None or doc in local_ids:
                raise ValueError('Missing or duplicate document ID')
            local_ids.add(doc)
    if not local_ids:
        raise ValueError('No documents')
    integer = pa.int64()
    string = pa.string()
    pair = [('term',string),('id',integer)]
    schemas = {
        'docs': [('id',integer),('title',string),('length',integer)],
        'body': pair + [('tf',pa.int32())],
        'title': pair,
        'anchor': pair,
        'edges': [('source',integer),('target',integer)]
    }
    stats = Counter({k:0 for k in schemas})
    stats.update({'outside_edges':0,'tokens':0})
    with ExitStack() as stack:
        writers = {}
        for key, fields in schemas.items():
            writer = pq.ParquetWriter(output/(key+'.parquet'),pa.schema(fields),compression='zstd')
            writers[key] = stack.enter_context(writer)
        for batch in source.iter_batches(columns=columns,batch_size=64):
            data = {key:tuple([] for _ in fields) for key,fields in schemas.items()}
            for row in batch.to_pylist():
                doc = row['id']
                tf = Counter(tokens(row['text']))
                length = sum(tf.values())
                stats['tokens'] += length
                for col, val in zip(data['docs'],(doc,row['title'],length)):
                    col.append(val)
                data['body'][0].extend(tf)
                data['body'][1].extend([doc]*len(tf))
                data['body'][2].extend(tf.values())
                title = sorted(set(tokens(row['title'])))
                data['title'][0].extend(title)
                data['title'][1].extend([doc]*len(title))
                targets = set()
                for link in row['anchor_text'] or []:
                    if not link or link['id'] is None:
                        continue
                    dst = link['id']
                    targets.add(dst)
                    for term in sorted(set(tokens(link['text']))):
                        data['anchor'][0].append(term)
                        data['anchor'][1].append(dst)
                data['edges'][0].extend([doc]*len(targets))
                data['edges'][1].extend(sorted(targets))
                stats['outside_edges'] += len(targets-local_ids)
            for key, arrays in data.items():
                stats[key] += len(arrays[0])
                if arrays[0]:
                    writers[key].write_table(pa.Table.from_arrays(arrays,schema=pa.schema(schemas[key])))
            if stats['docs'] % 1024 == 0:
                if shutil.disk_usage(output).free < 512*1024**2:
                    raise OSError('Less than 512 MiB left. Stopping pilot.')
                print(stats['docs'],'/',len(local_ids),flush=True)
    for key in schemas:
        if pq.ParquetFile(output/(key+'.parquet')).metadata.num_rows != stats[key]:
            raise ValueError('Incorrect row count for '+key)
    if stats['docs'] != len(local_ids):
        raise ValueError('Incorrect document count')
    return dict(stats)


def build_shard(src, dest):
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)/'records'
        folder.mkdir()
        stats = convert(src,folder)
        stats['bytes'] = {f.name:f.stat().st_size for f in folder.glob('*.parquet')}
        stats['seconds'] = round(time.monotonic()-start,2)
        stats['source'] = src.name
        (folder/'summary.json').write_text(json.dumps(stats,indent=2))
        folder.rename(dest)
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    print(json.dumps(build_shard(args.source,args.destination),indent=2))
    print('PASS shard export')
