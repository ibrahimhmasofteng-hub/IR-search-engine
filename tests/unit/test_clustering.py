import joblib
import numpy as np

from ir_core.representations.clustering import Clustered


def _fake_embeddings(tmp_path, monkeypatch):
    # 4 docs in two obvious groups: A,B near [1,0]; C,D near [0,1]
    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=np.float32)
    doc_ids = ["A", "B", "C", "D"]

    def fake_path(dataset_id, method):
        p = tmp_path / dataset_id / method
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr("ir_core.representations.clustering.config.artifact_path", fake_path)
    monkeypatch.setattr("ir_core.representations.clustering.index_status", lambda d, m: "built")
    emb = fake_path("toy", "embeddings")
    np.save(emb / "vectors.npy", vectors)
    joblib.dump({"doc_ids": doc_ids, "model_name": "fake"}, emb / "metadata.joblib")


def test_search_returns_docs_from_nearest_cluster(tmp_path, monkeypatch):
    _fake_embeddings(tmp_path, monkeypatch)
    rep = Clustered(n_clusters=2, n_probe=1)
    rep.build("toy")
    monkeypatch.setattr(rep, "_encode", lambda query: np.array([1.0, 0.0], dtype=np.float32))

    hits = rep.search("anything", top_k=2)

    assert hits[0].doc_id in {"A", "B"}
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_build_then_load_round_trip(tmp_path, monkeypatch):
    _fake_embeddings(tmp_path, monkeypatch)
    Clustered(n_clusters=2, n_probe=2).build("toy")

    loaded = Clustered()
    loaded.load("toy")

    assert loaded.doc_ids == ["A", "B", "C", "D"]
    assert loaded.centroids.shape[0] == 2
