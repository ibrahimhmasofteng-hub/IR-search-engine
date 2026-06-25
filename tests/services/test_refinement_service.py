from fastapi.testclient import TestClient

from services.refinement_service import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_refine_all_off_returns_original_unchanged():
    response = client.post(
        "/refine",
        json={"text": "heart disease treatment"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["original"] == "heart disease treatment"
    assert body["refined"] == "heart disease treatment"
    assert body["applied"] == []


def test_refine_spellcheck_corrects_typo():
    response = client.post(
        "/refine",
        json={"text": "colestorol", "use_spellcheck": True},
    )
    assert response.status_code == 200
    assert "cholesterol" in response.json()["refined"]
    assert "spellcheck" in response.json()["applied"]


def test_refine_synonyms_adds_expansion():
    response = client.post(
        "/refine",
        json={"text": "heart", "use_synonyms": True},
    )
    assert response.status_code == 200
    assert "heart" in response.json()["refined"]
    assert "synonyms" in response.json()["applied"]
