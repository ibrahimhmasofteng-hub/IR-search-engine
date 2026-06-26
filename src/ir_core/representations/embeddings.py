from __future__ import annotations

import joblib
import numpy as np

from .. import config, datasets
from ..indexing import register
from .base import Hit, Representation


class Embeddings(Representation):
    name = "embeddings"

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        self.model_name = model_name
        self.model = None
        self.index = None
        self.vectors = None
        self.doc_ids: list[str] = []

    def build(self, dataset_id=config.DATASET_ID):
        doc_ids, texts = [], []
        for doc_id, text in datasets.iter_docs(dataset_id):
            doc_ids.append(doc_id)
            texts.append(text)

        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        # HNSW with inner-product metric on L2-normalized vectors = approximate cosine
        # search (higher = better), consistent with every other method and scalable to
        # the large dataset.
        faiss = _load_faiss()
        index = faiss.IndexHNSWFlat(vectors.shape[1], config.HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = config.HNSW_EF_CONSTRUCTION
        index.hnsw.efSearch = config.HNSW_EF_SEARCH
        index.add(np.ascontiguousarray(vectors))

        self.doc_ids = doc_ids
        self.index = index
        self.vectors = vectors
        self._save(dataset_id)

    def load(self, dataset_id=config.DATASET_ID):
        path = config.artifact_path(dataset_id, self.name)
        metadata = joblib.load(path / "metadata.joblib")

        self.doc_ids = metadata["doc_ids"]
        self.model_name = metadata["model_name"]
        self.model = None

        faiss = _load_faiss()
        self.index = faiss.read_index(str(path / "index.faiss"))
        self.index.hnsw.efSearch = config.HNSW_EF_SEARCH

    def search(self, query, top_k=config.TOP_K):
        if self.index is None:
            raise RuntimeError("Embeddings index is not loaded. Build or load it first.")

        model = self._load_model()
        query_vector = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vector = np.asarray(query_vector, dtype=np.float32)

        limit = min(top_k, len(self.doc_ids))
        if limit <= 0:
            return []

        scores, indices = self.index.search(np.ascontiguousarray(query_vector), limit)
        hits = []
        for rank, (score, index) in enumerate(zip(scores[0], indices[0]), start=1):
            if index < 0:
                continue
            hits.append(Hit(self.doc_ids[int(index)], float(score), rank))
        return hits

    def _save(self, dataset_id):
        path = config.artifact_path(dataset_id, self.name)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "doc_ids": self.doc_ids,
                "model_name": self.model_name,
                "dimension": int(self.index.d),
            },
            path / "metadata.joblib",
        )

        # Raw vectors persisted so the clustering extra can reuse them (no re-encode).
        np.save(path / "vectors.npy", self.vectors)

        faiss = _load_faiss()
        faiss.write_index(self.index, str(path / "index.faiss"))

    def _load_model(self):
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for embeddings retrieval."
                ) from exc
            self.model = SentenceTransformer(self.model_name)
        return self.model


def _load_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("faiss-cpu is required for embeddings retrieval.") from exc
    return faiss


register("embeddings", Embeddings)
