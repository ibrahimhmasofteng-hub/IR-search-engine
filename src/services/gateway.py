from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ir_core import config, datasets, indexing
from ir_core.evaluation import evaluate
from ir_core.retrieval import retrieve


ALL_METHODS = ("tfidf", "bm25", "embeddings", "hybrid_serial", "hybrid_parallel")
CURRENT_METHODS = ALL_METHODS

app = FastAPI(title="IR Search Engine API Gateway")

_session_history: dict[str, list[str]] = {}


class BuildIndexRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    method: str = "bm25"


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
            for method in CURRENT_METHODS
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
    _validate_current_method(request.method)
    try:
        config.validate_dataset(request.dataset_id)
        indexing.build_index(request.dataset_id, request.method)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "dataset_id": request.dataset_id,
        "method": request.method,
        "status": indexing.index_status(request.dataset_id, request.method),
    }


@app.post("/search")
def search(request: SearchRequest):
    _validate_current_method(request.method)
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query is empty")

    params = dict(request.params or {})
    if request.refine:
        params["use_synonyms"] = request.refine.use_synonyms
        params["use_spellcheck"] = request.refine.use_spellcheck
        params["use_history"] = request.refine.use_history

    history = None
    if request.session_id and request.refine and request.refine.use_history:
        history = _session_history.get(request.session_id, [])

    try:
        hits = retrieve(
            request.query,
            method=request.method,
            dataset_id=request.dataset_id,
            top_k=request.top_k,
            params=params or None,
            history=history,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    refined_query = None
    if request.refine and (request.refine.use_synonyms or request.refine.use_spellcheck or request.refine.use_history):
        from ir_core.query_refinement import refine as _refine
        result = _refine(
            request.query,
            use_synonyms=request.refine.use_synonyms,
            use_spellcheck=request.refine.use_spellcheck,
            use_history=request.refine.use_history,
            history=history,
        )
        refined_query = result.refined

    if request.session_id and request.refine and request.refine.use_history:
        _session_history.setdefault(request.session_id, []).append(request.query)

    texts = dict(datasets.iter_docs(request.dataset_id))
    return {
        "dataset_id": request.dataset_id,
        "method": request.method,
        "query": request.query,
        "refined_query": refined_query,
        "hits": [
            {
                "doc_id": hit.doc_id,
                "score": hit.score,
                "rank": hit.rank,
                "text_snippet": texts.get(hit.doc_id, "")[:240],
            }
            for hit in hits
        ],
    }


@app.post("/evaluate")
def evaluate_method(request: EvaluationRequest):
    _validate_current_method(request.method)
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


def _validate_current_method(method: str) -> None:
    if method not in CURRENT_METHODS:
        available = ", ".join(CURRENT_METHODS)
        raise HTTPException(
            status_code=422,
            detail=f"Method '{method}' is not implemented yet. Available now: {available}.",
        )
