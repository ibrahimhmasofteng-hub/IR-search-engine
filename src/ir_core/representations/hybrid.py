from __future__ import annotations

import joblib
from collections import defaultdict

from .. import config
from ..indexing import register
from .base import Hit, Representation


def reciprocal_rank_fusion(rankings: list[list[Hit]], rrf_k: int = config.RRF_K) -> list[Hit]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for position, hit in enumerate(ranking, start=1):
            scores[hit.doc_id] += 1.0 / (rrf_k + position)

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        Hit(doc_id=doc_id, score=score, rank=rank)
        for rank, (doc_id, score) in enumerate(ordered, start=1)
    ]


def serial_rerank(
    shortlist: list[Hit],
    embedding_hits: list[Hit],
    top_k: int = config.TOP_K,
) -> list[Hit]:
    allowed = {hit.doc_id for hit in shortlist}
    filtered = [hit for hit in embedding_hits if hit.doc_id in allowed]
    ordered = sorted(filtered, key=lambda hit: (-hit.score, hit.doc_id))[:top_k]
    return [
        Hit(doc_id=hit.doc_id, score=hit.score, rank=rank)
        for rank, hit in enumerate(ordered, start=1)
    ]


class HybridSerial(Representation):
    name = "hybrid_serial"

    def __init__(self, shortlist_size: int = config.SHORTLIST_SIZE, top_k: int = config.TOP_K):
        self.shortlist_size = shortlist_size
        self.top_k = top_k
        self.bm25 = None
        self.embeddings = None

    def build(self, dataset_id=config.DATASET_ID):
        from ..indexing import index_status
        for dep in ("bm25", "embeddings"):
            if index_status(dataset_id, dep) != "built":
                raise RuntimeError(
                    f"Cannot build hybrid_serial: '{dep}' index not built for '{dataset_id}'."
                )
        path = config.artifact_path(dataset_id, self.name)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"built": True}, path / "marker.joblib")

    def load(self, dataset_id=config.DATASET_ID):
        from ..indexing import load_index
        self.bm25 = load_index(dataset_id, "bm25")
        self.embeddings = load_index(dataset_id, "embeddings")

    def search(self, query, top_k=config.TOP_K):
        if self.bm25 is None or self.embeddings is None:
            raise RuntimeError("HybridSerial index not loaded. Build or load it first.")
        k = top_k or self.top_k
        shortlist = self.bm25.search(query, self.shortlist_size)
        emb_hits = self.embeddings.search(query, self.shortlist_size)
        return serial_rerank(shortlist, emb_hits, k)

    def vocabulary(self):
        return self.bm25.vocabulary() if self.bm25 else set()


class HybridParallel(Representation):
    name = "hybrid_parallel"

    def __init__(self, rrf_k: int = config.RRF_K, top_k: int = config.TOP_K):
        self.rrf_k = rrf_k
        self.top_k = top_k
        self.bm25 = None
        self.embeddings = None

    def build(self, dataset_id=config.DATASET_ID):
        from ..indexing import index_status
        for dep in ("bm25", "embeddings"):
            if index_status(dataset_id, dep) != "built":
                raise RuntimeError(
                    f"Cannot build hybrid_parallel: '{dep}' index not built for '{dataset_id}'."
                )
        path = config.artifact_path(dataset_id, self.name)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"built": True}, path / "marker.joblib")

    def load(self, dataset_id=config.DATASET_ID):
        from ..indexing import load_index
        self.bm25 = load_index(dataset_id, "bm25")
        self.embeddings = load_index(dataset_id, "embeddings")

    def search(self, query, top_k=config.TOP_K):
        if self.bm25 is None or self.embeddings is None:
            raise RuntimeError("HybridParallel index not loaded. Build or load it first.")
        k = top_k or self.top_k
        bm25_hits = self.bm25.search(query, k)
        emb_hits = self.embeddings.search(query, k)
        return reciprocal_rank_fusion([bm25_hits, emb_hits], self.rrf_k)[:k]

    def vocabulary(self):
        return self.bm25.vocabulary() if self.bm25 else set()


register("hybrid_serial", HybridSerial)
register("hybrid_parallel", HybridParallel)
