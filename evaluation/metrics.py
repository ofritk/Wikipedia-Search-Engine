def normalize_ids(ids):
    return list(dict.fromkeys(str(doc_id) for doc_id in ids))

def precision_at_k(true_ids, predicted_ids, k):
    relevant = set(normalize_ids(true_ids))
    results = [str(doc_id) for doc_id in predicted_ids[:k]]

    if not results:
        return 0.0

    hits = len(relevant.intersection(results))
    return round(hits / len(results), 3)

def recall_at_k(true_ids, predicted_ids, k):
    relevant = set(normalize_ids(true_ids))
    results = [str(doc_id) for doc_id in predicted_ids[:k]]

    if not relevant:
        return 1.0

    hits = len(relevant.intersection(results))
    return round(hits / len(relevant), 3)

def f1_at_k(true_ids, predicted_ids, k):
    p = precision_at_k(true_ids, predicted_ids, k)
    r = recall_at_k(true_ids, predicted_ids, k)

    if not p or not r:
        return 0.0

    return round(2.0 / (1.0 / p + 1.0 / r), 3)

def results_quality(true_ids, predicted_ids):
    p5 = precision_at_k(true_ids, predicted_ids, 5)
    f1_30 = f1_at_k(true_ids, predicted_ids, 30)

    if not p5 or not f1_30:
        return 0.0

    return round(2.0 / (1.0 / p5 + 1.0 / f1_30), 3)

def average_precision(true_ids, predicted_ids, k=10):
    relevant = set(normalize_ids(true_ids))
    results = [str(doc_id) for doc_id in predicted_ids[:k]]
    hits = 0
    precisions = []

    for rank, doc_id in enumerate(results, start=1):
        if doc_id in relevant:
            relevant.remove(doc_id)
            hits += 1
            precisions.append(hits / rank)

    if hits == 0:
        return 0.0

    return round(sum(precisions) / hits, 3)
