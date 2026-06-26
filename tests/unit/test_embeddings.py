import types

import numpy as np

from ir_core.representations.embeddings import Embeddings


class FakeModel:
    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            if "alpha" in text:
                vectors.append([1.0, 0.0])
            elif "beta" in text:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.7, 0.3])
        return np.asarray(vectors, dtype=np.float32)


class FakeIndex:
    def __init__(self, dimension):
        self.d = dimension
        self.vectors = None
        self.hnsw = types.SimpleNamespace(efConstruction=0, efSearch=0)

    def add(self, vectors):
        self.vectors = vectors

    def search(self, query_vectors, top_k):
        scores = self.vectors @ query_vectors[0]
        order = np.argsort(scores)[::-1][:top_k]
        return scores[order].reshape(1, -1), order.reshape(1, -1)


class FakeFaiss:
    METRIC_INNER_PRODUCT = 0

    def __init__(self):
        self.index = None

    def IndexHNSWFlat(self, dimension, m, metric):
        self.index = FakeIndex(dimension)
        return self.index

    def write_index(self, index, path):
        self.index = index


def test_embeddings_build_persists_vectors_and_searches_with_same_model(tmp_path, monkeypatch):
    fake_faiss = FakeFaiss()
    monkeypatch.setattr(
        "ir_core.representations.embeddings.config.artifact_path",
        lambda dataset_id, method: tmp_path / dataset_id / method,
    )
    monkeypatch.setattr(
        "ir_core.representations.embeddings.datasets.iter_docs",
        lambda dataset_id: [("D1", "alpha document"), ("D2", "beta document")],
    )
    monkeypatch.setattr("ir_core.representations.embeddings._load_faiss", lambda: fake_faiss)

    rep = Embeddings()
    rep.model = FakeModel()
    rep.build("toy")

    hits = rep.search("alpha query", top_k=2)

    assert (tmp_path / "toy" / "embeddings" / "metadata.joblib").exists()
    assert [hit.doc_id for hit in hits] == ["D1", "D2"]
    assert [hit.rank for hit in hits] == [1, 2]
