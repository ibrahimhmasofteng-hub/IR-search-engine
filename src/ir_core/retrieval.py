from . import config, indexing, representations  # noqa: F401  (registers methods)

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


def retrieve(query, method="bm25", dataset_id=config.DATASET_ID, top_k=config.TOP_K):
    rep = _get(dataset_id, method)
    return rep.search(query, top_k)
