from fastapi.testclient import TestClient

from services.preprocessing_service import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_preprocess_returns_tokens():
    response = client.post("/preprocess", json={"text": "Heart disease treatment"})
    assert response.status_code == 200
    body = response.json()
    assert "tokens" in body
    assert isinstance(body["tokens"], list)
    assert all(isinstance(t, str) for t in body["tokens"])


def test_preprocess_empty_text_returns_empty():
    response = client.post("/preprocess", json={"text": ""})
    assert response.status_code == 200
    assert response.json() == {"tokens": []}


def test_preprocess_stopword_only_returns_empty():
    response = client.post("/preprocess", json={"text": "the and of"})
    assert response.status_code == 200
    assert response.json() == {"tokens": []}
