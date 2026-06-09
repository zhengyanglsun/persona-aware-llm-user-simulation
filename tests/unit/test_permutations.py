"""Tests for ``src.prompt.permutations`` (sanity tests T-05, T-06, T-07)."""

from __future__ import annotations

import math

import pytest

from src.prompt.permutations import average_probabilities, make_permutations


def test_T1_returns_single_permutation() -> None:
    perms = make_permutations(L=4, T=1, user_id="u1", step_idx=0, seed_base=42)
    assert len(perms) == 1
    assert sorted(perms[0]) == [0, 1, 2, 3]


def test_T3_distinct_permutations() -> None:
    perms = make_permutations(L=20, T=3, user_id="u1", step_idx=0, seed_base=42)
    assert len(perms) == 3
    keys = {tuple(p) for p in perms}
    assert len(keys) == 3


def test_permutations_deterministic_under_same_seed() -> None:
    a = make_permutations(L=20, T=3, user_id="u1", step_idx=0, seed_base=42)
    b = make_permutations(L=20, T=3, user_id="u1", step_idx=0, seed_base=42)
    assert a == b


def test_permutations_differ_across_steps() -> None:
    a = make_permutations(L=20, T=3, user_id="u1", step_idx=0, seed_base=42)
    b = make_permutations(L=20, T=3, user_id="u1", step_idx=1, seed_base=42)
    assert a != b


def test_T_too_large_raises() -> None:
    with pytest.raises(RuntimeError):
        make_permutations(L=2, T=10, user_id="u1", step_idx=0, seed_base=42, max_attempts=20)


def test_T05_average_arithmetic_mean() -> None:
    # Sanity test T-05 from the plan.
    perms = [[0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2]]
    per_perm_letter_probs = [
        [0.4, 0.3, 0.2, 0.1],
        [0.5, 0.2, 0.2, 0.1],
        [0.3, 0.4, 0.2, 0.1],
    ]
    out = average_probabilities(
        per_permutation_letter_probs=per_perm_letter_probs,
        permutations=perms,
        L=4,
    )
    expected = [
        (0.4 + 0.2 + 0.4) / 3,  # c0: perm0 pos0, perm1 pos2, perm2 pos1
        (0.3 + 0.1 + 0.3) / 3,  # c1
        (0.2 + 0.5 + 0.1) / 3,  # c2
        (0.1 + 0.2 + 0.2) / 3,  # c3
    ]
    assert sum(out) == pytest.approx(1.0, abs=1e-9)
    for got, want in zip(out, expected, strict=True):
        assert math.isclose(got, want, abs_tol=1e-9)


def test_T06_T1_identity() -> None:
    # T=1: averaging trivially returns the input distribution.
    perms = [[2, 0, 1, 3]]
    probs = [[0.5, 0.2, 0.2, 0.1]]
    out = average_probabilities(per_permutation_letter_probs=probs, permutations=perms, L=4)
    # candidate c2 gets letter-pos 0 probability (0.5); c0 gets pos 1 (0.2); c1 pos 2 (0.2); c3 pos 3 (0.1)
    assert out[0] == pytest.approx(0.2)
    assert out[1] == pytest.approx(0.2)
    assert out[2] == pytest.approx(0.5)
    assert out[3] == pytest.approx(0.1)


def test_T07_identity_permutation_passes_through() -> None:
    perms = [[0, 1, 2, 3]]
    probs = [[0.7, 0.1, 0.1, 0.1]]
    out = average_probabilities(per_permutation_letter_probs=probs, permutations=perms, L=4)
    for got, want in zip(out, probs[0], strict=True):
        assert math.isclose(got, want, abs_tol=1e-12)
