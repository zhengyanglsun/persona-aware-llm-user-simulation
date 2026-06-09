"""Tests for ``src.common.seeds``."""

from __future__ import annotations

import os
import random

from src.common.seeds import per_step_seed, per_user_seed, seed_everything


def test_seed_everything_sets_pythonhashseed_and_random() -> None:
    seed_everything(42)
    assert os.environ["PYTHONHASHSEED"] == "42"
    r1 = random.random()
    seed_everything(42)
    r2 = random.random()
    assert r1 == r2


def test_per_user_seed_is_deterministic() -> None:
    assert per_user_seed(0, "u123") == per_user_seed(0, "u123")
    assert per_user_seed(0, "u123") != per_user_seed(1, "u123")


def test_per_user_seed_does_not_depend_on_pythonhashseed() -> None:
    a = per_user_seed(0, "u999")
    # Toggle PYTHONHASHSEED in-process: per_user_seed must still return the same value
    # because it uses SHA-256, not Python's hash().
    os.environ["PYTHONHASHSEED"] = "999"
    b = per_user_seed(0, "u999")
    assert a == b


def test_per_step_seed_unique_across_steps() -> None:
    s0 = per_step_seed(0, "u1", 0)
    s1 = per_step_seed(0, "u1", 1)
    assert s0 != s1


def test_per_step_seed_within_modulus() -> None:
    s = per_step_seed(1234567, "uxyz", 42)
    assert 0 <= s < (1 << 31)
