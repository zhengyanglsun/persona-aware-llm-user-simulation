"""Tests for ``src.recommender.eval`` (sanity tests T-21..T-23)."""

from __future__ import annotations

import math

import pytest

from src.recommender.eval import (
    aggregate_mean,
    ndcg_at_k,
    reciprocal_rank,
)


def test_T21_mrr_rank_1() -> None:
    scores = [0.1, 0.9, 0.3, 0.5, 0.2]
    relevances = [0, 1, 0, 0, 0]  # clicked candidate is the second one, with the highest score
    assert math.isclose(reciprocal_rank(scores, relevances), 1.0, abs_tol=1e-9)


def test_T21_mrr_rank_5() -> None:
    scores = [0.9, 0.1, 0.3, 0.5, 0.2]
    relevances = [0, 1, 0, 0, 0]  # clicked candidate now scores lowest -> rank 5
    assert math.isclose(reciprocal_rank(scores, relevances), 0.2, abs_tol=1e-9)


def test_T22_ndcg_matches_sklearn_one_positive() -> None:
    sklearn = pytest.importorskip("sklearn.metrics")
    scores = [0.9, 0.1, 0.3, 0.5, 0.2]
    relevances = [0, 1, 0, 0, 0]
    ref = sklearn.ndcg_score([relevances], [scores], k=5)
    got = ndcg_at_k(scores, relevances, 5)
    assert math.isclose(got, ref, abs_tol=1e-9)


def test_T22_ndcg_matches_sklearn_multiple_positives() -> None:
    sklearn = pytest.importorskip("sklearn.metrics")
    scores = [0.9, 0.4, 0.7, 0.2, 0.6, 0.1, 0.3, 0.5, 0.8, 0.95]
    relevances = [1, 0, 1, 0, 0, 0, 1, 0, 0, 1]
    for k in (5, 10):
        ref = sklearn.ndcg_score([relevances], [scores], k=k)
        got = ndcg_at_k(scores, relevances, k)
        assert math.isclose(got, ref, abs_tol=1e-9)


def test_T23_empty_impression_returns_nan() -> None:
    assert math.isnan(reciprocal_rank([], []))
    assert math.isnan(ndcg_at_k([], [], 5))


def test_T23_all_negative_impression_returns_nan() -> None:
    scores = [0.1, 0.2, 0.3]
    relevances = [0, 0, 0]
    assert math.isnan(reciprocal_rank(scores, relevances))
    assert math.isnan(ndcg_at_k(scores, relevances, 5))


def test_T23_aggregate_skips_nan() -> None:
    assert math.isclose(aggregate_mean([1.0, float("nan"), 0.5]), 0.75, abs_tol=1e-9)


def test_T23_aggregate_all_nan_returns_nan() -> None:
    assert math.isnan(aggregate_mean([float("nan"), float("nan")]))
