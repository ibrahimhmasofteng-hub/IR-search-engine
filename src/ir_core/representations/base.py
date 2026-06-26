from dataclasses import dataclass


@dataclass
class Hit:
    doc_id: str
    score: float
    rank: int
    cluster: int | None = None  # set by the clustering method; None for others


class Representation:
    name = "base"

    def build(self, dataset_id):
        raise NotImplementedError

    def load(self, dataset_id):
        raise NotImplementedError

    def search(self, query, top_k):
        raise NotImplementedError

    def vocabulary(self):
        return set()
