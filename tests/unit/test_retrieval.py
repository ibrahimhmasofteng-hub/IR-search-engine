import pytest

from ir_core import indexing
from ir_core.retrieval import retrieve


@pytest.fixture(scope="module", autouse=True)
def ensure_index():
    if indexing.index_status(method="bm25") != "built":
        indexing.build_index(method="bm25")


def test_results_sorted_by_descending_score():
    hits = retrieve("statin breast cancer", method="bm25", top_k=5)
    assert len(hits) > 0
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_ranks_are_1_based_and_contiguous():
    hits = retrieve("statin breast cancer", method="bm25", top_k=5)
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_search_is_deterministic():
    a = [(h.doc_id, h.score) for h in retrieve("cholesterol diet", method="bm25", top_k=5)]
    b = [(h.doc_id, h.score) for h in retrieve("cholesterol diet", method="bm25", top_k=5)]
    assert a == b


def test_empty_and_stopword_query_return_no_hits():
    assert retrieve("", method="bm25") == []
    assert retrieve("the is a of", method="bm25") == []
