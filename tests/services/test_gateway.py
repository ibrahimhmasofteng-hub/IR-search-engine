from dataclasses import dataclass

from fastapi.testclient import TestClient

from services import gateway


client = TestClient(gateway.app)


@dataclass
class DummyHit:
    doc_id: str
    score: float
    rank: int
    cluster: int | None = None


@dataclass
class DummyReport:
    dataset_id: str
    method: str
    evaluated_query_count: int
    map: float
    recall: float
    p_at_10: float
    ndcg: float
    phase: str = "before_extras"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_returns_gateway_shape(monkeypatch):
    monkeypatch.setattr(
        gateway,
        "retrieve",
        lambda query, method, dataset_id, top_k, params=None, history=None: [DummyHit("D1", 1.0, 1)],
    )
    monkeypatch.setattr(gateway.datasets, "get_docs", lambda dataset_id, doc_ids=None: {"D1": "sample text"})

    response = client.post(
        "/search",
        json={
            "dataset_id": "beir/nfcorpus/test",
            "method": "bm25",
            "query": "cholesterol",
            "top_k": 1,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "bm25"
    assert body["hits"][0]["doc_id"] == "D1"
    assert body["hits"][0]["text_snippet"] == "sample text"


def test_evaluate_returns_required_metrics(monkeypatch):
    monkeypatch.setattr(
        gateway,
        "evaluate",
        lambda dataset_id, method, depth, phase="before_extras", params=None: DummyReport(
            dataset_id=dataset_id,
            method=method,
            evaluated_query_count=10,
            map=0.1,
            recall=0.2,
            p_at_10=0.3,
            ndcg=0.4,
            phase=phase,
        ),
    )

    response = client.post(
        "/evaluate",
        json={"dataset_id": "beir/nfcorpus/test", "method": "tfidf", "depth": 100},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["evaluated_query_count"] == 10
    assert body["map"] == 0.1
    assert body["recall"] == 0.2
    assert body["p_at_10"] == 0.3
    assert body["ndcg"] == 0.4
