from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ir_core import config, datasets
from ir_core.retrieval import retrieve

app = FastAPI(title="IR Retrieval Service")


class RetrieveRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    method: str = "bm25"
    query: str
    top_k: int = config.TOP_K


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/retrieve")
def retrieve_docs(request: RetrieveRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query is empty")
    try:
        hits = retrieve(
            request.query,
            method=request.method,
            dataset_id=request.dataset_id,
            top_k=request.top_k,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    texts = datasets.get_docs(request.dataset_id, {hit.doc_id for hit in hits})
    return {
        "dataset_id": request.dataset_id,
        "method": request.method,
        "query": request.query,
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
