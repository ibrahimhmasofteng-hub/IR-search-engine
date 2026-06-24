from pytest import approx

from ir_core import evaluation as ev

RANKED = ["A", "B", "C", "D"]
RELEVANT = {"A", "C"}
GRADES = {"A": 1, "C": 1}


def test_precision_at_k():
    assert ev.precision_at_k(RANKED, RELEVANT, k=2) == 0.5
    assert ev.precision_at_k(RANKED, RELEVANT, k=4) == 0.5


def test_recall():
    assert ev.recall(RANKED, RELEVANT) == 1.0
    assert ev.recall(["A", "B"], RELEVANT) == 0.5


def test_average_precision():
    assert ev.average_precision(RANKED, RELEVANT) == approx(0.8333, abs=1e-3)


def test_ndcg():
    assert ev.ndcg(RANKED, GRADES) == approx(0.920, abs=1e-3)


def test_perfect_ranking_scores_one():
    ranked = ["A", "C", "B", "D"]
    assert ev.average_precision(ranked, RELEVANT) == 1.0
    assert ev.ndcg(ranked, GRADES) == 1.0


def test_empty_and_missing_relevant_are_zero():
    assert ev.precision_at_k([], RELEVANT) == 0.0
    assert ev.recall(RANKED, set()) == 0.0
    assert ev.average_precision(RANKED, set()) == 0.0
    assert ev.ndcg(RANKED, {}) == 0.0
