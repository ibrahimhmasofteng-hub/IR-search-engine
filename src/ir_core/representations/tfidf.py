import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .. import config, datasets
from ..indexing import register
from ..preprocessing import preprocess
from .base import Hit, Representation


class TfidfVSM(Representation):
    name = "tfidf"

    def build(self, dataset_id=config.DATASET_ID):
        doc_ids, texts = [], []
        for doc_id, text in datasets.iter_docs(dataset_id):
            doc_ids.append(doc_id)
            texts.append(text)

        self.vectorizer = TfidfVectorizer(analyzer=preprocess)
        self.matrix = self.vectorizer.fit_transform(texts)
        self.doc_ids = doc_ids
        self._save(dataset_id)

    def search(self, query, top_k=config.TOP_K):
        query_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        order = np.argsort(scores)[::-1][:top_k]
        return [
            Hit(self.doc_ids[i], float(scores[i]), rank + 1)
            for rank, i in enumerate(order)
            if scores[i] > 0
        ]

    def _save(self, dataset_id):
        path = config.artifact_path(dataset_id, self.name)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"doc_ids": self.doc_ids, "vectorizer": self.vectorizer, "matrix": self.matrix},
            path / "model.joblib",
        )

    def load(self, dataset_id=config.DATASET_ID):
        path = config.artifact_path(dataset_id, self.name)
        data = joblib.load(path / "model.joblib")
        self.doc_ids = data["doc_ids"]
        self.vectorizer = data["vectorizer"]
        self.matrix = data["matrix"]

    def vocabulary(self):
        return set(self.vectorizer.vocabulary_.keys())


register("tfidf", TfidfVSM)
