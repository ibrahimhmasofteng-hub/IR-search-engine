from fastapi.testclient import TestClient

import services.retrieval_service

client = TestClient(services.retrieval_service.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_retrieve_returns_gateway_shape(monkeypatch):
    monkeypatch.setattr(services.retrieval_service, "retrieve", lambda query, method, dataset_id, top_k, params=None, history=None: [])
    monkeypatch.setattr(services.retrieval_service.datasets, "get_docs", lambda dataset_id, doc_ids=None: {})

    response = client.post(
        "/retrieve",
        json={"dataset_id": "beir/nfcorpus/test", "method": "bm25", "query": "cholesterol"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["method"] == "bm25"
    assert isinstance(body["hits"], list)


def test_retrieve_empty_query_returns_400():
    response = client.post(
        "/retrieve",
        json={"dataset_id": "beir/nfcorpus/test", "method": "bm25", "query": "   "},
    )
    assert response.status_code == 400


def test_retrieve_index_not_built_returns_409(monkeypatch):
    def _raise(*args, **kwargs):
        raise RuntimeError("Index not built")

    monkeypatch.setattr(services.retrieval_service, "retrieve", _raise)
    monkeypatch.setattr(services.retrieval_service.datasets, "get_docs", lambda dataset_id, doc_ids=None: {})

    response = client.post(
        "/retrieve",
        json={"dataset_id": "beir/nfcorpus/test", "method": "bm25", "query": "cholesterol"},
    )
    assert response.status_code == 409
