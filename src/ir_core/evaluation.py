from math import log2


def precision_at_k(ranked, relevant, k=10):
    # P@k = (relevant docs in top k) / k
    if not ranked:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / k


def recall(ranked, relevant):
    # Recall = (relevant docs retrieved) / (total relevant docs)
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked if doc_id in relevant)
    return hits / len(relevant)


def average_precision(ranked, relevant):
    # AP = (1 / total relevant) * sum of P@i at every rank i holding a relevant doc
    # MAP = mean of AP over all queries (computed in evaluate())
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / position
    return total / len(relevant)


def _dcg(grades):
    # DCG = sum of grade_i / log2(i + 1) over positions i
    return sum(grade / log2(position + 1) for position, grade in enumerate(grades, start=1))


def ndcg(ranked, grades, k=None):
    # nDCG = DCG(our ranking) / DCG(ideal ranking)
    if k is not None:
        ranked = ranked[:k]
    gains = [grades.get(doc_id, 0) for doc_id in ranked]
    ideal = sorted(grades.values(), reverse=True)
    if k is not None:
        ideal = ideal[:k]
    ideal_dcg = _dcg(ideal)
    if ideal_dcg == 0:
        return 0.0
    return _dcg(gains) / ideal_dcg
