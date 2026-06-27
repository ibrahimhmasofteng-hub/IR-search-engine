import time
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ir_core import config, datasets, indexing
from ir_core.evaluation import evaluate
from ir_core.query_refinement import refine
from ir_core.retrieval import retrieve, index_vocabulary, unload, get_index


ALL_METHODS = config.METHODS

app = FastAPI(title="IR Search Engine API Gateway")

_session_history: dict[str, list[str]] = {}


class BuildIndexRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    method: str = "bm25"
    k1: float | None = None
    b: float | None = None


class RefineParams(BaseModel):
    use_synonyms: bool = False
    use_spellcheck: bool = False
    use_history: bool = False


class SearchRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    query: str
    method: str = "bm25"
    top_k: int = config.TOP_K
    params: dict[str, Any] | None = None
    refine: RefineParams | None = None
    session_id: str | None = None


class EvaluationRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    method: str = "bm25"
    depth: int = 100
    params: dict[str, Any] | None = None
    phase: str = "before_extras"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/datasets")
def list_datasets():
    items = []
    for dataset_id in sorted(config.ALLOWED_DATASETS):
        try:
            count = datasets.doc_count(dataset_id)
        except Exception:
            count = None
        built = [
            method
            for method in ALL_METHODS
            if indexing.index_status(dataset_id, method) == "built"
        ]
        items.append(
            {
                "dataset_id": dataset_id,
                "doc_count": count,
                "indexes_built": built,
            }
        )
    return items


@app.post("/index/build")
def build_index(request: BuildIndexRequest):
    _validate_method(request.method)
    try:
        config.validate_dataset(request.dataset_id)
        params = {}
        if request.k1 is not None:
            params["k1"] = request.k1
        if request.b is not None:
            params["b"] = request.b
        indexing.build_index(request.dataset_id, request.method, **params)
        unload(request.dataset_id, request.method)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "dataset_id": request.dataset_id,
        "method": request.method,
        "status": indexing.index_status(request.dataset_id, request.method),
    }


@app.post("/search")
def search(request: SearchRequest):
    _validate_method(request.method)
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query is empty")

    t0 = time.perf_counter()

    query = request.query
    refined_query = None
    if request.refine and (request.refine.use_synonyms or request.refine.use_spellcheck or request.refine.use_history):
        history = None
        if request.session_id and request.refine.use_history:
            history = _session_history.get(request.session_id, [])
        refined_query = refine(
            query,
            use_synonyms=request.refine.use_synonyms,
            use_spellcheck=request.refine.use_spellcheck,
            use_history=request.refine.use_history,
            history=history,
            known_words=index_vocabulary(request.dataset_id, request.method) or None,
        ).refined
        query = refined_query

    try:
        hits = retrieve(
            query,
            method=request.method,
            dataset_id=request.dataset_id,
            top_k=request.top_k,
            params=request.params,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if request.refine and request.session_id and request.refine.use_history:
        _session_history.setdefault(request.session_id, []).append(request.query)

    texts = datasets.get_docs(request.dataset_id, {hit.doc_id for hit in hits})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rss_mb = psutil.Process().memory_info().rss / 1024 / 1024
    return {
        "dataset_id": request.dataset_id,
        "method": request.method,
        "query": request.query,
        "refined_query": refined_query,
        "elapsed_ms": round(elapsed_ms, 2),
        "rss_mb": round(rss_mb, 1),
        "hits": [
            {
                "doc_id": hit.doc_id,
                "score": hit.score,
                "rank": hit.rank,
                "cluster": hit.cluster,
                "text_snippet": texts.get(hit.doc_id, "")[:240],
            }
            for hit in hits
        ],
    }


@app.post("/evaluate")
def evaluate_method(request: EvaluationRequest):
    _validate_method(request.method)
    try:
        report = evaluate(
            request.dataset_id,
            request.method,
            request.depth,
            phase=request.phase,
            params=request.params,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "dataset_id": report.dataset_id,
        "method": report.method,
        "phase": report.phase,
        "evaluated_query_count": report.evaluated_query_count,
        "map": report.map,
        "recall": report.recall,
        "p_at_10": report.p_at_10,
        "ndcg": report.ndcg,
    }


class ClusterMapRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    sample: int = 2000


@app.post("/clusters")
def cluster_map(request: ClusterMapRequest):
    config.validate_dataset(request.dataset_id)
    try:
        rep = get_index(request.dataset_id, "clustering")
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"points": rep.topic_map(request.sample)}


class TopicsRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    query: str | None = None


@app.post("/topics")
def list_topics(request: TopicsRequest):
    from ir_core import topics as topic_detection

    config.validate_dataset(request.dataset_id)
    try:
        labels = topic_detection.topics(request.dataset_id)
        detected = topic_detection.detect_topic(request.query, request.dataset_id) if request.query else None
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"topics": labels, "detected": detected}


def _validate_method(method: str) -> None:
    if method not in ALL_METHODS:
        available = ", ".join(ALL_METHODS)
        raise HTTPException(
            status_code=422,
            detail=f"Unknown method '{method}'. Available: {available}.",
        )
