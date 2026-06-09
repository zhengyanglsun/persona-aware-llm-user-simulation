"""Tests for ``src.candidates.random_sampler`` (sanity tests T-01, T-03)."""

from __future__ import annotations

import pytest

from src.candidates.random_sampler import sample


def test_T01_returns_L_unique_ids_no_history_overlap(
    tiny_news_pool: list[str], tiny_user_history: list[str]
) -> None:
    out = sample(
        pool_article_ids=tiny_news_pool,
        user_history=tiny_user_history,
        L=20,
        user_id="u1",
        step_idx=0,
        seed_base=42,
    )
    assert len(out) == 20
    assert len(set(out)) == 20
    assert set(out).isdisjoint(set(tiny_user_history))


def test_T01_deterministic_under_same_seed(
    tiny_news_pool: list[str], tiny_user_history: list[str]
) -> None:
    a = sample(
        pool_article_ids=tiny_news_pool,
        user_history=tiny_user_history,
        L=20,
        user_id="u1",
        step_idx=0,
        seed_base=42,
    )
    b = sample(
        pool_article_ids=tiny_news_pool,
        user_history=tiny_user_history,
        L=20,
        user_id="u1",
        step_idx=0,
        seed_base=42,
    )
    assert a == b


def test_T01_different_seeds_produce_different_samples(
    tiny_news_pool: list[str], tiny_user_history: list[str]
) -> None:
    a = sample(
        pool_article_ids=tiny_news_pool,
        user_history=tiny_user_history,
        L=20,
        user_id="u1",
        step_idx=0,
        seed_base=42,
    )
    b = sample(
        pool_article_ids=tiny_news_pool,
        user_history=tiny_user_history,
        L=20,
        user_id="u1",
        step_idx=0,
        seed_base=43,
    )
    assert a != b


def test_T03_pool_too_small_raises(tiny_user_history: list[str]) -> None:
    with pytest.raises(ValueError):
        sample(
            pool_article_ids=["n000", "n001"],
            user_history=tiny_user_history,
            L=20,
            user_id="u1",
            step_idx=0,
            seed_base=42,
        )


def test_L_must_be_positive(tiny_news_pool: list[str]) -> None:
    with pytest.raises(ValueError):
        sample(
            pool_article_ids=tiny_news_pool,
            user_history=[],
            L=0,
            user_id="u1",
            step_idx=0,
            seed_base=42,
        )
