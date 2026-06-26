from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ir_core import config, indexing

app = FastAPI(title="IR Indexing Service")


class BuildIndexRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    method: str = "bm25"
    k1: float | None = None
    b: float | None = None


class StatusRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    method: str = "bm25"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/index/build")
def build_index(request: BuildIndexRequest):
    try:
        config.validate_dataset(request.dataset_id)
        params = {}
        if request.k1 is not None:
            params["k1"] = request.k1
        if request.b is not None:
            params["b"] = request.b
        indexing.build_index(request.dataset_id, request.method, **params)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "dataset_id": request.dataset_id,
        "method": request.method,
        "status": indexing.index_status(request.dataset_id, request.method),
    }


@app.get("/index/status")
def get_index_status(dataset_id: str = config.DATASET_ID, method: str = "bm25"):
    try:
        config.validate_dataset(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "dataset_id": dataset_id,
        "method": method,
        "status": indexing.index_status(dataset_id, method),
    }
