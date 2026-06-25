from fastapi.testclient import TestClient

from services.indexing_service import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_index_status_absent(monkeypatch):
    monkeypatch.setattr(
        "ir_core.indexing.index_status",
        lambda dataset_id, method: "absent",
    )
    response = client.get("/index/status", params={"dataset_id": "beir/nfcorpus/test", "method": "bm25"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "absent"
    assert body["method"] == "bm25"


def test_index_status_rejects_banned_dataset():
    response = client.get("/index/status", params={"dataset_id": "antique", "method": "bm25"})
    assert response.status_code == 422
