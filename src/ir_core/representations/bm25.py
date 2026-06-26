import joblib

import bm25s
from bm25s.tokenization import Tokenizer

from .. import config, datasets
from ..indexing import register
from ..preprocessing import preprocess
from .base import Hit, Representation


def _new_tokenizer():
    return Tokenizer(lower=False, splitter=preprocess, stopwords=[], stemmer=None)


class BM25(Representation):
    """BM25 via the `bm25s` library (real inverted index, eager sparse scoring).

    Tokenization reuses the project's `preprocess` (NLTK stopwords + Porter stem)
    so queries and documents share the same pipeline. k1/b are applied at index
    time (bm25s bakes scores eagerly), so changing them requires rebuilding.
    """

    name = "bm25"

    def __init__(self, k1=config.BM25_K1, b=config.BM25_B):
        self.k1 = k1
        self.b = b
        self.retriever = None
        self.tokenizer = None
        self.doc_ids = []

    def build(self, dataset_id=config.DATASET_ID):
        doc_ids, texts = [], []
        for doc_id, text in datasets.iter_docs(dataset_id):
            doc_ids.append(doc_id)
            texts.append(text)

        self.tokenizer = _new_tokenizer()
        corpus_tokens = self.tokenizer.tokenize(texts, return_as="ids", show_progress=True)
        self.retriever = bm25s.BM25(k1=self.k1, b=self.b)
        self.retriever.index(corpus_tokens, show_progress=True)
        self.doc_ids = doc_ids
        self._save(dataset_id)

    def load(self, dataset_id=config.DATASET_ID):
        path = config.artifact_path(dataset_id, self.name)
        self.retriever = bm25s.BM25.load(str(path), load_corpus=False)
        self.tokenizer = _new_tokenizer()
        self.tokenizer.load_vocab(str(path))
        meta = joblib.load(path / "metadata.joblib")
        self.doc_ids = meta["doc_ids"]
        self.k1 = self.retriever.k1
        self.b = self.retriever.b

    def search(self, query, top_k=config.TOP_K):
        if self.retriever is None or self.tokenizer is None:
            raise RuntimeError("BM25 index is not loaded. Build or load it first.")
        query_tokens = self.tokenizer.tokenize(
            [query], return_as="ids", show_progress=False, update_vocab=False
        )
        results, scores = self.retriever.retrieve(query_tokens, k=top_k, show_progress=False)
        hits = []
        for rank, (idx, score) in enumerate(zip(results[0], scores[0]), start=1):
            if int(idx) < 0 or score <= 0:
                continue
            hits.append(Hit(self.doc_ids[int(idx)], float(score), rank))
        return hits

    def vocabulary(self):
        if self.tokenizer is None:
            return set()
        return {token for token in self.tokenizer.get_vocab_dict().keys() if token}

    def _save(self, dataset_id):
        path = config.artifact_path(dataset_id, self.name)
        path.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(path), corpus=None)
        self.tokenizer.save_vocab(str(path))
        joblib.dump({"doc_ids": self.doc_ids}, path / "metadata.joblib")


register("bm25", BM25)
