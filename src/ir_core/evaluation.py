from dataclasses import dataclass
from math import log2

from . import config, datasets
from .retrieval import retrieve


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


@dataclass
class EvaluationReport:
    dataset_id: str
    method: str
    evaluated_query_count: int
    map: float
    recall: float
    p_at_10: float
    ndcg: float
    depth: int = 100
    phase: str = "before_extras"


def evaluate(dataset_id=config.DATASET_ID, method="bm25", depth=100, *, phase="before_extras", params=None, refine=None):
    qrels = datasets.load_qrels(dataset_id)
    queries = dict(datasets.iter_queries(dataset_id))

    refining = bool(refine) and any(refine.values())
    if refining:
        from .query_refinement import refine as refine_query
        from .retrieval import index_vocabulary
        known_words = index_vocabulary(dataset_id, method) or None

    ap_sum = recall_sum = p_sum = ndcg_sum = 0.0
    count = 0
    for query_id, grades in qrels.items():
        text = queries.get(query_id)
        relevant = {doc_id for doc_id, grade in grades.items() if grade > 0}
        if text is None or not relevant:
            continue

        if refining:
            text = refine_query(text, known_words=known_words, **refine).refined

        ranked = [hit.doc_id for hit in retrieve(text, method, dataset_id, depth, params=params)]
        ap_sum += average_precision(ranked, relevant)
        recall_sum += recall(ranked, relevant)
        p_sum += precision_at_k(ranked, relevant, k=10)
        ndcg_sum += ndcg(ranked, grades, k=10)
        count += 1

    print(f"Evaluated {count} queries on {dataset_id} [{method}] (phase={phase})")
    if count == 0:
        return EvaluationReport(
            dataset_id, method, 0,
            map=0.0, recall=0.0, p_at_10=0.0, ndcg=0.0, depth=depth, phase=phase,
        )
    return EvaluationReport(
        dataset_id, method, count,
        map=ap_sum / count,
        recall=recall_sum / count,
        p_at_10=p_sum / count,
        ndcg=ndcg_sum / count,
        depth=depth,
        phase=phase,
    )
