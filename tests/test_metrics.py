import pytest

from reranktune.metrics import mrr, ndcg_at_k


def test_mrr_uses_first_relevant_position():
    assert mrr([[0, 1, 0]]) == 0.5      # first relevant at rank 2
    assert mrr([[1, 0, 0]]) == 1.0      # first relevant at rank 1
    assert mrr([[0, 0, 1], [1, 0, 0]]) == pytest.approx((1 / 3 + 1.0) / 2)


def test_ndcg_rewards_relevant_items_ranked_higher():
    good = ndcg_at_k([1, 1, 0], k=3)
    worse = ndcg_at_k([0, 1, 1], k=3)
    assert good == 1.0          # already in ideal order
    assert worse < good


def test_ndcg_empty_is_zero():
    assert ndcg_at_k([0, 0], k=2) == 0.0
