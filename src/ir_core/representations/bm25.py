import joblib
import numpy as np
from rank_bm25 import BM25Okapi

from .. import config, datasets
from ..indexing import register
from ..preprocessing import preprocess
from .base import Hit, Representation


class BM25(Representation):
    name = "bm25"

    def __init__(self, k1=config.BM25_K1, b=config.BM25_B):
        self.k1 = k1
        self.b = b

    def build(self, dataset_id=config.DATASET_ID):
        doc_ids, corpus = [], []
        for doc_id, text in datasets.iter_docs(dataset_id):
            doc_ids.append(doc_id)
            corpus.append(preprocess(text))

        self.doc_ids = doc_ids
        self.bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)
        self._save(dataset_id)

    def search(self, query, top_k=config.TOP_K):
        scores = self.bm25.get_scores(preprocess(query))
        order = np.argsort(scores)[::-1][:top_k]
        return [
            Hit(self.doc_ids[i], float(scores[i]), rank + 1)
            for rank, i in enumerate(order)
            if scores[i] > 0
        ]

    def _save(self, dataset_id):
        path = config.artifact_path(dataset_id, self.name)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"doc_ids": self.doc_ids, "bm25": self.bm25}, path / "model.joblib")

    def load(self, dataset_id=config.DATASET_ID):
        path = config.artifact_path(dataset_id, self.name)
        data = joblib.load(path / "model.joblib")
        self.doc_ids = data["doc_ids"]
        self.bm25 = data["bm25"]

    def vocabulary(self):
        return {term for doc_freqs in self.bm25.doc_freqs for term in doc_freqs}


register("bm25", BM25)
