import os

from . import config

os.environ.setdefault("IR_DATASETS_HOME", str(config.DATA_DIR))
config.DATA_DIR.mkdir(parents=True, exist_ok=True)

import ir_datasets


def _load(dataset_id=config.DATASET_ID):
    return ir_datasets.load(config.validate_dataset(dataset_id))


def doc_text(doc):
    title = getattr(doc, "title", "") or ""
    return f"{title} {doc.text}".strip()


def iter_docs(dataset_id=config.DATASET_ID):
    for doc in _load(dataset_id).docs_iter():
        yield doc.doc_id, doc_text(doc)


def iter_queries(dataset_id=config.DATASET_ID):
    for q in _load(dataset_id).queries_iter():
        yield q.query_id, q.text


def load_qrels(dataset_id=config.DATASET_ID):
    qrels = {}
    for r in _load(dataset_id).qrels_iter():
        qrels.setdefault(r.query_id, {})[r.doc_id] = r.relevance
    return qrels


def doc_count(dataset_id=config.DATASET_ID):
    return _load(dataset_id).docs_count()


def get_docs(dataset_id=config.DATASET_ID, doc_ids=None):
    wanted = set(doc_ids) if doc_ids is not None else None
    out = {}
    for doc_id, text in iter_docs(dataset_id):
        if wanted is None or doc_id in wanted:
            out[doc_id] = text
            if wanted is not None and len(out) == len(wanted):
                break
    return out
