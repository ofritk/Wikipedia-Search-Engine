"""Rerank the top 100 lexical candidates using local, read-only popularity data."""
import math
import os

from .pagerank import lookup_ranks
from .pageviews import lookup
from .tokenizer import tokens


def reorder(hits, ranks, views, count, weights=(.5, .2, .2)):
    short, rank, view = weights
    if not hits:
        return []
    if len(hits) != len(ranks) or len(hits) != len(views):
        raise ValueError("Missing candidate metadata")
    pr = [math.log1p(count * r) for r in ranks]
    pv = [math.log1p(v) for v in views]
    peak_pr = max(pr) or 1
    peak_pv = max(pv) or 1
    scores = []
    for i, (_, title) in enumerate(hits):
        length = len(set(tokens(title)))
        scores.append(10 / (10 + i) + short / (1 + length)
                      + rank * pr[i] / peak_pr + view * pv[i] / peak_pv)
    # Stable sort preserves the lexical order on ties.
    return [hits[i] for i in sorted(range(len(hits)), key=scores.__getitem__, reverse=True)]


def rerank(hits, count):
    ids = [doc for doc, _ in hits]
    ranks = lookup_ranks(os.getenv("IR_PR_DB", "ranks.sqlite"), ids)
    views = lookup(os.getenv("IR_VIEWS_DB", "views.sqlite"), ids)
    return reorder(hits, ranks, views, count)
