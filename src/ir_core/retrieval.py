from . import config, indexing, representations  # noqa: F401  (registers methods)
from .preprocessing import preprocess

_loaded = {}


def _get(dataset_id, method):
    key = (dataset_id, method)
    if key not in _loaded:
        if indexing.index_status(dataset_id, method) != "built":
            raise RuntimeError(
                f"Index for '{method}' on '{dataset_id}' is not built. Build it first."
            )
        _loaded[key] = indexing.load_index(dataset_id, method)
    return _loaded[key]


def retrieve(query, method="bm25", dataset_id=config.DATASET_ID, top_k=config.TOP_K, params=None):
    if not preprocess(query):  # empty / stopword-only query -> no results (all methods)
        return []
    rep = _get(dataset_id, method)
    _apply_params(rep, params)
    return rep.search(query, top_k)


def get_index(dataset_id=config.DATASET_ID, method="bm25"):
    return _get(dataset_id, method)


def index_vocabulary(dataset_id=config.DATASET_ID, method="bm25"):
    try:
        return _get(dataset_id, method).vocabulary()
    except Exception:
        return set()


def unload(dataset_id=config.DATASET_ID, method="bm25"):
    _loaded.pop((dataset_id, method), None)


def _apply_params(rep, params):
    # Only search-time params. BM25 k1/b are build-time (baked into the bm25s index),
    # so they are passed to build_index, not here.
    if not params:
        return
    for key in ("rrf_k", "shortlist_size", "top_k"):
        value = params.get(key)
        if value is not None and hasattr(rep, key):
            setattr(rep, key, value)
