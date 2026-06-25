from pytest import approx

from ir_core.representations.base import Hit
from ir_core.representations.hybrid import reciprocal_rank_fusion, serial_rerank


def test_rrf_fusion_combines_rank_positions_and_orders_by_score():
    bm25_hits = [
        Hit("D1", 9.0, 1),
        Hit("D2", 8.0, 2),
        Hit("D3", 7.0, 3),
    ]
    embedding_hits = [
        Hit("D2", 0.95, 1),
        Hit("D4", 0.90, 2),
        Hit("D1", 0.80, 3),
    ]

    fused = reciprocal_rank_fusion([bm25_hits, embedding_hits], rrf_k=60)

    assert [hit.doc_id for hit in fused] == ["D2", "D1", "D4", "D3"]
    assert [hit.rank for hit in fused] == [1, 2, 3, 4]
    assert fused[0].score == approx((1 / 62) + (1 / 61))


def test_serial_rerank_only_reorders_bm25_shortlist_by_embedding_score():
    shortlist = [
        Hit("D1", 10.0, 1),
        Hit("D2", 9.0, 2),
        Hit("D3", 8.0, 3),
    ]
    embedding_hits = [
        Hit("D4", 0.99, 1),
        Hit("D3", 0.95, 2),
        Hit("D1", 0.85, 3),
        Hit("D2", 0.70, 4),
    ]

    reranked = serial_rerank(shortlist, embedding_hits, top_k=2)

    assert [hit.doc_id for hit in reranked] == ["D3", "D1"]
    assert [hit.rank for hit in reranked] == [1, 2]
    assert [hit.score for hit in reranked] == [0.95, 0.85]
