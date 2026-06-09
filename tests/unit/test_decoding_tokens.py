"""Tests for ``src.llm.first_token_decoder`` (sanity test T-11)."""

from __future__ import annotations

import math

import pytest

from src.llm.first_token_decoder import IDENTIFIER_LETTERS_L20, restricted_softmax


def test_identifier_letters_count_is_20() -> None:
    assert len(IDENTIFIER_LETTERS_L20) == 20
    assert IDENTIFIER_LETTERS_L20 == "ABCDEFGHIJKLMNOPQRST"


def test_T11_restricted_softmax_sums_to_one() -> None:
    logits = [float(i) for i in range(20)]
    probs = restricted_softmax(logits)
    assert len(probs) == 20
    assert math.isclose(sum(probs), 1.0, abs_tol=1e-9)
    for p in probs:
        assert p >= 0


def test_restricted_softmax_uniform_input() -> None:
    logits = [3.14] * 20
    probs = restricted_softmax(logits)
    for p in probs:
        assert math.isclose(p, 1.0 / 20, abs_tol=1e-12)


def test_restricted_softmax_rejects_empty() -> None:
    with pytest.raises(ValueError):
        restricted_softmax([])
