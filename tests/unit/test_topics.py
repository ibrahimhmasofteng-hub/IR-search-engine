import numpy as np

from ir_core import topics as topic_detection


class FakeClustered:
    doc_ids = ["A", "B", "C", "D"]
    labels = np.array([0, 0, 1, 1])
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    def _encode(self, query):
        return np.array([1.0, 0.0], dtype=np.float32)


def _patch(monkeypatch):
    topic_detection._cache.clear()
    fake = FakeClustered()
    monkeypatch.setattr(topic_detection, "get_index", lambda dataset_id, method: fake)
    docs = [
        ("A", "cholesterol statin heart cholesterol"),
        ("B", "cholesterol statin ldl"),
        ("C", "cancer tumor risk"),
        ("D", "cancer tumor cells cancer"),
    ]
    monkeypatch.setattr(topic_detection.datasets, "iter_docs", lambda dataset_id: docs)


def test_topics_label_clusters_with_distinctive_words(monkeypatch):
    _patch(monkeypatch)
    labels = topic_detection.topics("toy", top_n=3)
    assert "cholesterol" in labels[0]
    assert "cancer" in labels[1]


def test_detect_topic_for_query(monkeypatch):
    _patch(monkeypatch)
    result = topic_detection.detect_topic("statin dose", "toy")
    assert result["cluster"] == 0
    assert "cholesterol" in result["topic"]
