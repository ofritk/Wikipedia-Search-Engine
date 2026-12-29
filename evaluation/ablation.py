"""Reproduce the 24 offline development variants from a local packed index."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from retrieval.combined import reorder
from retrieval.engine import Engine
from retrieval.pagerank import lookup_ranks
from retrieval.pageviews import lookup
from .metrics import results_quality, average_precision, precision_at_k, f1_at_k
from .split_queries import split_queries

WEIGHTS = {'hybrid': (0,0,0), 'short': (1,0,0), 'rank': (0,.4,0),
           'views': (0,0,.4), 'both': (0,.2,.2), 'combined': (.5,.2,.2)}


def experiment(index, root, truth):
    for anchor in (0., .10, .25, .40):
        for query in split_queries(truth)['dev']:
            hits = index.search('best', query, 'hybrid', anchor_weight=anchor)
            ids = [doc for doc,_ in hits]
            ranks = lookup_ranks(root/'pagerank.sqlite', ids)
            views = lookup(root/'views.sqlite', ids)
            for name, weights in WEIGHTS.items():
                ranked = reorder(hits, ranks, views, index.n, weights)
                docs = [doc for doc,_ in ranked]
                ref = truth[query]
                yield dict(anchor=anchor, model=name, query=query,
                           quality=results_quality(ref,docs), p5=precision_at_k(ref,docs,5),
                           p10=precision_at_k(ref,docs,10), f1=f1_at_k(ref,docs,30),
                           ap10=average_precision(ref,docs), ids=docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    truth = json.loads(Path('queries_train.json').read_text())
    if len(truth)!=30:
        raise ValueError('Expected the course query set')
    if args.output.exists():
        parser.error('Choose a new output directory')
    rows = list(experiment(Engine(args.index),args.index,truth))
    args.output.mkdir(parents=True)
    (args.output/'rankings.json').write_text(json.dumps(rows,indent=2))
    with (args.output/'summary.csv').open('w',newline='') as f:
        keys = ['quality','p5','p10','f1','ap10']
        writer = csv.DictWriter(f,fieldnames=['anchor','model',*keys])
        writer.writeheader()
        for anchor,model in sorted({(r['anchor'],r['model']) for r in rows}):
            group = [r for r in rows if (r['anchor'],r['model'])==(anchor,model)]
            writer.writerow(dict(anchor=anchor,model=model,
                                 **{k:round(mean(r[k] for r in group),6) for k in keys}))


if __name__ == '__main__':
    main()
