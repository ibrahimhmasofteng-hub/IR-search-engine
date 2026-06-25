from __future__ import annotations

from collections import defaultdict

from .. import config
from .base import Hit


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
