"""Regression fixtures for the MIND gate.

Compares each subsequent MIND-gate run to the last-passing snapshot. The
snapshot file is committed once Phase-1 step 17 (gate-pass branch) runs.
"""

from __future__ import annotations

import pytest


def test_mind_gate_regression_against_snapshot() -> None:
    pytest.skip("Phase-1 scaffold: regression snapshot will be added once the MIND gate passes (Phase-1 step 17).")
