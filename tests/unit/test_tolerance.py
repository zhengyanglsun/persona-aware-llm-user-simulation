"""Tests for ``src.analysis.tolerance``."""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import pytest

from src.analysis.tolerance import (
    ToleranceFrozenError,
    assert_metric_within_tolerance,
    compute_tolerance,
    derive_from_per_seed_metrics,
    freeze_in_endpoints_lock,
    load_frozen_tolerance,
)
from src.common.io import read_json, write_json


def test_compute_tolerance_above_floor() -> None:
    assert math.isclose(compute_tolerance(0.01), 0.02)


def test_compute_tolerance_at_floor() -> None:
    assert math.isclose(compute_tolerance(0.001), 0.005)


def test_derive_from_per_seed_metrics() -> None:
    rows = [
        {"mrr": 0.31, "ndcg5": 0.34, "ndcg10": 0.40},
        {"mrr": 0.32, "ndcg5": 0.35, "ndcg10": 0.41},
        {"mrr": 0.30, "ndcg5": 0.33, "ndcg10": 0.39},
    ]
    tol = derive_from_per_seed_metrics(rows)
    mrr_sigma = statistics.stdev([r["mrr"] for r in rows])
    assert math.isclose(tol["mrr"], max(2 * mrr_sigma, 0.005))


def test_derive_requires_at_least_two_seeds() -> None:
    with pytest.raises(ValueError):
        derive_from_per_seed_metrics([{"mrr": 0.3, "ndcg5": 0.3, "ndcg10": 0.3}])


def test_freeze_and_load_roundtrip(tmp_path: Path) -> None:
    lock_path = tmp_path / "endpoints_lock.json"
    write_json(
        lock_path,
        {
            "tolerance_values": {
                "mind": {"mrr": None, "ndcg5": None, "ndcg10": None, "frozen_at_run_id": None}
            }
        },
    )
    freeze_in_endpoints_lock(
        endpoints_lock_path=lock_path,
        dataset="mind",
        tolerances={"mrr": 0.01, "ndcg5": 0.012, "ndcg10": 0.013},
        frozen_at_run_id="phase1-mind-real-only-0-20260101T000000Z-aaaaaaaa",
    )
    got = load_frozen_tolerance(endpoints_lock_path=lock_path, dataset="mind")
    assert got["mrr"] == 0.01
    assert got["ndcg10"] == 0.013

    # Refuse to overwrite.
    with pytest.raises(ToleranceFrozenError):
        freeze_in_endpoints_lock(
            endpoints_lock_path=lock_path,
            dataset="mind",
            tolerances={"mrr": 0.02, "ndcg5": 0.02, "ndcg10": 0.02},
            frozen_at_run_id="phase1-mind-real-only-99-20260101T000000Z-bbbbbbbb",
        )

    # Sanity: re-read lock and confirm the original values survived.
    lock = read_json(lock_path)
    assert lock["tolerance_values"]["mind"]["mrr"] == 0.01


def test_load_frozen_tolerance_raises_if_not_frozen(tmp_path: Path) -> None:
    lock_path = tmp_path / "endpoints_lock.json"
    write_json(
        lock_path,
        {"tolerance_values": {"mind": {"mrr": None, "ndcg5": None, "ndcg10": None, "frozen_at_run_id": None}}},
    )
    with pytest.raises(RuntimeError):
        load_frozen_tolerance(endpoints_lock_path=lock_path, dataset="mind")


def test_assert_metric_within_tolerance() -> None:
    assert assert_metric_within_tolerance(measured=0.3149, park_value=0.3140, tolerance=0.005)
    assert not assert_metric_within_tolerance(measured=0.32, park_value=0.3140, tolerance=0.005)
