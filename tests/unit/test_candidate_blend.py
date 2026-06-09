"""Tests for ``src.candidates`` blend split (sanity test T-04)."""

from __future__ import annotations

import hashlib


def _assign_sampler(user_id: str) -> str:
    """50/50 user-level split (assumption A24).

    Replicated here so the test does not require importing the (future)
    blend dispatcher. The simulator's loop will use the same hashing rule.
    """
    h = hashlib.sha256(user_id.encode("utf-8")).digest()
    return "random" if h[0] % 2 == 0 else "contriever"


def test_T04_sampler_blend_50_50() -> None:
    counts = {"random": 0, "contriever": 0}
    for i in range(1000):
        counts[_assign_sampler(f"u{i:03d}")] += 1
    # Binomial 99% CI around 500 is roughly [460, 540]; use 400..600 as the looser bound
    # specified in the sanity-test plan.
    assert 400 <= counts["random"] <= 600
    assert 400 <= counts["contriever"] <= 600
