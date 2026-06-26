from . import config, indexing, representations  # noqa: F401  (registers methods)
from .query_refinement import refine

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


def retrieve(query, method="bm25", dataset_id=config.DATASET_ID, top_k=config.TOP_K, params=None, history=None):
    rep = _get(dataset_id, method)
    _apply_params(rep, params)

    p = params or {}
    use_synonyms = p.get("use_synonyms", config.USE_SYNONYMS)
    use_spellcheck = p.get("use_spellcheck", config.USE_SPELLCHECK)
    use_history = p.get("use_history", config.USE_HISTORY)
    if use_synonyms or use_spellcheck or use_history:
        result = refine(
            query,
            use_synonyms=use_synonyms,
            use_spellcheck=use_spellcheck,
            use_history=use_history,
            history=history,
            known_words=rep.vocabulary(),
        )
        query = result.refined

    return rep.search(query, top_k)


def index_vocabulary(dataset_id=config.DATASET_ID, method="bm25"):
    try:
        return _get(dataset_id, method).vocabulary()
    except Exception:
        return set()


def unload(dataset_id=config.DATASET_ID, method="bm25"):
    _loaded.pop((dataset_id, method), None)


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
