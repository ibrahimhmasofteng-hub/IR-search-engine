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


def retrieve(query, method="bm25", dataset_id=config.DATASET_ID, top_k=config.TOP_K, params=None):
    rep = _get(dataset_id, method)
    _apply_params(rep, params)
    return rep.search(query, top_k)


def _apply_params(rep, params):
    if not params:
        return
    k1 = params.get("k1")
    b = params.get("b")
    rrf_k = params.get("rrf_k")
    shortlist_size = params.get("shortlist_size")

    if k1 is not None:
        if hasattr(rep, "bm25") and rep.bm25 is not None:
            rep.bm25.k1 = k1
        if hasattr(rep, "k1"):
            rep.k1 = k1
    if b is not None:
        if hasattr(rep, "bm25") and rep.bm25 is not None:
            rep.bm25.b = b
        if hasattr(rep, "b"):
            rep.b = b
    if rrf_k is not None and hasattr(rep, "rrf_k"):
        rep.rrf_k = rrf_k
    if shortlist_size is not None and hasattr(rep, "shortlist_size"):
        rep.shortlist_size = shortlist_size
