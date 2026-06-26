import os
import sqlite3

from . import config

os.environ.setdefault("IR_DATASETS_HOME", str(config.DATA_DIR))
config.DATA_DIR.mkdir(parents=True, exist_ok=True)

import ir_datasets


def _db_path(dataset_id=config.DATASET_ID):
    return config.DATA_DIR / f"{dataset_id.replace('/', '__')}.db"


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
    db = _db_path(dataset_id)
    if not db.exists():
        raise FileNotFoundError(
            f"Doc database not found at {db}. Run build_doc_db(\"{dataset_id}\") first."
        )
    conn = sqlite3.connect(str(db))
    if doc_ids is not None:
        placeholders = ",".join("?" for _ in doc_ids)
        rows = conn.execute(f"SELECT doc_id, text FROM docs WHERE doc_id IN ({placeholders})", list(doc_ids)).fetchall()
    else:
        rows = conn.execute("SELECT doc_id, text FROM docs").fetchall()
    conn.close()
    return {row[0]: row[1] for row in rows}


def build_doc_db(dataset_id=config.DATASET_ID):
    db = _db_path(dataset_id)
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE IF NOT EXISTS docs (doc_id TEXT PRIMARY KEY, text TEXT)")
    conn.execute("BEGIN")
    count = 0
    for doc_id, text in iter_docs(dataset_id):
        conn.execute("INSERT OR REPLACE INTO docs VALUES (?, ?)", (doc_id, text))
        count += 1
    conn.commit()
    conn.close()
    return db, count
