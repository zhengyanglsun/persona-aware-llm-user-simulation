"""Derive and freeze the Phase-1 reproduction-gate tolerance window.

Per ``docs/statistical_plan.md`` §2 and gate criterion G-B:

    tolerance = max(2 * sigma_real, 0.005)

per metric, where sigma_real is the sample standard deviation across 5 seeds of
the real-only NRMS-supervised baseline on the corresponding dataset.

This module:
- Reads the per-seed metrics of the real-only baseline from the registry.
- Computes sigma_real per metric (MRR, nDCG@5, nDCG@10).
- Writes the numerical tolerance into ``docs/endpoints_lock.json::tolerance_values.<dataset>``.
- Refuses to overwrite an already-frozen value (idempotent freeze).
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from ..common.io import read_json, write_json


class ToleranceFrozenError(RuntimeError):
    """Raised when attempting to overwrite an already-frozen tolerance."""


def compute_tolerance(sigma: float, absolute_floor: float = 0.005) -> float:
    """Return ``max(2 * sigma, absolute_floor)``."""
    return max(2.0 * sigma, absolute_floor)


def derive_from_per_seed_metrics(
    per_seed_metrics: list[dict[str, float]],
    *,
    metric_keys: tuple[str, ...] = ("mrr", "ndcg5", "ndcg10"),
    absolute_floor: float = 0.005,
) -> dict[str, float]:
    """Compute the tolerance window from a list of per-seed metric dicts.

    Each element of ``per_seed_metrics`` must have keys for every metric in
    ``metric_keys``. Returns ``{metric: tolerance}``.
    """
    if len(per_seed_metrics) < 2:
        raise ValueError("Need at least 2 seeds to compute a standard deviation")
    out: dict[str, float] = {}
    for k in metric_keys:
        values = [row[k] for row in per_seed_metrics]
        sigma = statistics.stdev(values)
        out[k] = compute_tolerance(sigma, absolute_floor)
    return out


def freeze_in_endpoints_lock(
    *,
    endpoints_lock_path: Path,
    dataset: str,
    tolerances: dict[str, float],
    frozen_at_run_id: str,
) -> None:
    """Persist *tolerances* into ``docs/endpoints_lock.json`` for *dataset*.

    Raises ``ToleranceFrozenError`` if the dataset's tolerance is already set
    (any non-null value), to prevent silent post-hoc retuning.
    """
    lock = read_json(endpoints_lock_path)
    if not isinstance(lock, dict):
        raise TypeError(f"endpoints_lock at {endpoints_lock_path} must be an object")

    tolerance_values = lock.setdefault("tolerance_values", {})
    dataset_block = tolerance_values.setdefault(
        dataset,
        {"mrr": None, "ndcg5": None, "ndcg10": None, "frozen_at_run_id": None},
    )

    if any(dataset_block.get(k) is not None for k in ("mrr", "ndcg5", "ndcg10")):
        raise ToleranceFrozenError(
            f"Tolerance for dataset {dataset!r} already frozen "
            f"(frozen_at_run_id={dataset_block.get('frozen_at_run_id')}). "
            "Refusing to overwrite. To re-freeze, manually edit endpoints_lock.json "
            "and record the change in docs/deviations.md."
        )

    dataset_block.update(
        {
            "mrr": float(tolerances["mrr"]),
            "ndcg5": float(tolerances["ndcg5"]),
            "ndcg10": float(tolerances["ndcg10"]),
            "frozen_at_run_id": frozen_at_run_id,
        }
    )
    lock["tolerance_values"][dataset] = dataset_block
    lock["frozen"] = True
    write_json(endpoints_lock_path, lock)


def load_frozen_tolerance(
    *,
    endpoints_lock_path: Path,
    dataset: str,
) -> dict[str, float]:
    """Load the previously-frozen tolerance for *dataset*. Raises if not frozen."""
    lock = read_json(endpoints_lock_path)
    block = lock.get("tolerance_values", {}).get(dataset, {})
    if block.get("frozen_at_run_id") is None:
        raise RuntimeError(
            f"Tolerance for dataset {dataset!r} is not frozen yet. "
            "Run the real-only NRMS-supervised baseline first (Phase-1 step 5)."
        )
    return {k: float(block[k]) for k in ("mrr", "ndcg5", "ndcg10")}


def assert_metric_within_tolerance(
    *,
    measured: float,
    park_value: float,
    tolerance: float,
) -> bool:
    """Return True iff |measured - park_value| <= tolerance."""
    return abs(measured - park_value) <= tolerance


def _format_metrics_table(per_seed_metrics: list[dict[str, float]]) -> str:
    """Pretty-print helper (used in reports). Returns markdown."""
    if not per_seed_metrics:
        return "_no seeds reported_"
    cols = list(per_seed_metrics[0].keys())
    lines = ["| seed | " + " | ".join(cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for i, row in enumerate(per_seed_metrics):
        lines.append(f"| {i} | " + " | ".join(f"{row[c]:.4f}" for c in cols) + " |")
    return "\n".join(lines)
