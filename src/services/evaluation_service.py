from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from ir_core import config
from ir_core.evaluation import evaluate


app = FastAPI(title="IR Evaluation Service")


class EvaluationRequest(BaseModel):
    dataset_id: str = config.DATASET_ID
    method: str = "bm25"
    depth: int = 100
    phase: str = "before_extras"
    params: dict[str, Any] | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/evaluate")
def evaluate_method(request: EvaluationRequest):
    report = evaluate(request.dataset_id, request.method, request.depth, phase=request.phase, params=request.params)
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
