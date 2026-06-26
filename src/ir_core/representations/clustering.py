import joblib
import numpy as np
from sklearn.cluster import KMeans

from .. import config
from ..indexing import register, index_status
from .base import Hit, Representation


class Clustered(Representation):
    """Extra feature: k-means topic clusters over the embedding vectors.

    Search encodes the query, picks the n_probe nearest cluster centroids, and
    ranks only the docs in those clusters by cosine — fewer comparisons than
    scanning the whole corpus. Reuses the embeddings index' saved vectors.
    """

    name = "clustering"

    def __init__(self, n_clusters=config.N_CLUSTERS, n_probe=config.N_PROBE):
        self.n_clusters = n_clusters
        self.n_probe = n_probe
        self.vectors = None
        self.labels = None
        self.centroids = None
        self.doc_ids = None
        self.model_name = config.EMBEDDING_MODEL
        self._model = None

    def build(self, dataset_id=config.DATASET_ID):
        if index_status(dataset_id, "embeddings") != "built":
            raise RuntimeError("Build 'embeddings' before 'clustering'.")
        emb_path = config.artifact_path(dataset_id, "embeddings")
        self.vectors = np.load(emb_path / "vectors.npy")
        meta = joblib.load(emb_path / "metadata.joblib")
        self.doc_ids = meta["doc_ids"]
        self.model_name = meta["model_name"]

        n = min(self.n_clusters, len(self.doc_ids))
        kmeans = KMeans(n_clusters=n, random_state=config.RANDOM_SEED, n_init="auto")
        self.labels = kmeans.fit_predict(self.vectors)
        self.centroids = kmeans.cluster_centers_.astype(np.float32)
        self._save(dataset_id)

    def search(self, query, top_k=config.TOP_K):
        if self.vectors is None:
            raise RuntimeError("Clustering index not loaded. Build or load it first.")

        q = self._encode(query)
        nearest = np.argsort(self.centroids @ q)[::-1][:self.n_probe]
        candidates = np.nonzero(np.isin(self.labels, nearest))[0]
        if len(candidates) == 0:
            return []

        scores = self.vectors[candidates] @ q
        order = np.argsort(scores)[::-1][:top_k]
        return [
            Hit(
                self.doc_ids[candidates[i]],
                float(scores[i]),
                rank + 1,
                cluster=int(self.labels[candidates[i]]),
            )
            for rank, i in enumerate(order)
        ]

    def load(self, dataset_id=config.DATASET_ID):
        data = joblib.load(config.artifact_path(dataset_id, self.name) / "model.joblib")
        self.labels = data["labels"]
        self.centroids = data["centroids"]
        self.doc_ids = data["doc_ids"]
        self.model_name = data["model_name"]
        self.n_probe = data["n_probe"]
        self.vectors = np.load(config.artifact_path(dataset_id, "embeddings") / "vectors.npy")

    def _save(self, dataset_id):
        path = config.artifact_path(dataset_id, self.name)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "labels": self.labels,
                "centroids": self.centroids,
                "doc_ids": self.doc_ids,
                "model_name": self.model_name,
                "n_probe": self.n_probe,
            },
            path / "model.joblib",
        )

    def topic_map(self, sample_size=2000):
        # t-SNE keeps neighbors together, so clusters show up as separated blobs
        # (PCA tends to overlap them). Sampled + seeded for speed and reproducibility.
        from sklearn.manifold import TSNE

        n = len(self.doc_ids)
        idx = np.arange(n)
        if n > sample_size:
            rng = np.random.default_rng(config.RANDOM_SEED)
            idx = rng.choice(n, sample_size, replace=False)
        xy = TSNE(n_components=2, init="pca", random_state=config.RANDOM_SEED).fit_transform(
            self.vectors[idx]
        )
        return [
            {"x": float(xy[i, 0]), "y": float(xy[i, 1]), "cluster": int(self.labels[idx[i]])}
            for i in range(len(idx))
        ]

    def _encode(self, query):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vector = self._model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vector[0], dtype=np.float32)


register("clustering", Clustered)
