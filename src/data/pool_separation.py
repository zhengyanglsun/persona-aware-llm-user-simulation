"""Article-separation / leakage prevention.

Asserts that the simulation pool and the evaluation article-id set are disjoint
per Park 2025 §4.1. Used by the simulator at startup (assumption A62) and by
the unit test ``tests/unit/test_leakage.py::test_T18_disjoint_sets_pass``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..common.io import read_json, read_parquet, write_json


class LeakageError(RuntimeError):
    """Raised when the simulation pool overlaps the evaluation article-id set."""


def check_disjoint(
    simulation_pool_ids: Iterable[str],
    evaluation_article_ids: Iterable[str],
) -> set[str]:
    """Return the overlap set; empty iff the two sets are disjoint."""
    sim = set(simulation_pool_ids)
    eval_ = set(evaluation_article_ids)
    return sim & eval_


def assert_disjoint(
    simulation_pool_ids: Iterable[str],
    evaluation_article_ids: Iterable[str],
    *,
    dataset: str,
) -> None:
    """Raise ``LeakageError`` if the simulation pool overlaps the eval set."""
    overlap = check_disjoint(simulation_pool_ids, evaluation_article_ids)
    if overlap:
        sample = sorted(overlap)[:10]
        raise LeakageError(
            f"[{dataset}] simulation pool overlaps evaluation articles "
            f"(overlap size: {len(overlap)}). First overlap ids: {sample}"
        )


def write_pool_separation_report(
    report_path: Path,
    *,
    dataset: str,
    simulation_pool_size: int,
    evaluation_set_size: int,
    overlap_size: int,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist a per-dataset pool-separation report under ``data/processed/<dataset>/``."""
    payload: dict[str, Any] = {
        "dataset": dataset,
        "simulation_pool_size": simulation_pool_size,
        "evaluation_set_size": evaluation_set_size,
        "overlap_size": overlap_size,
        "status": "ok" if overlap_size == 0 else "leakage_detected",
    }
    if metadata:
        payload["metadata"] = metadata
    write_json(report_path, payload)


def load_pool_separation_report(report_path: Path) -> dict[str, Any]:
    """Load a previously written pool-separation report."""
    data = read_json(report_path)
    if not isinstance(data, dict):
        raise TypeError(f"Pool-separation report at {report_path} must be an object")
    return data


def assert_pool_separation_passed(report_path: Path) -> None:
    """Pre-flight gate used by ``paus train`` and the simulator main loop.

    Raises ``FileNotFoundError`` if no report exists, ``LeakageError`` if the
    report shows a non-zero overlap.
    """
    if not report_path.exists():
        raise FileNotFoundError(
            f"Pool-separation report missing at {report_path}. "
            "Run `paus verify-pool --dataset <name>` before proceeding."
        )
    report = load_pool_separation_report(report_path)
    if report.get("status") != "ok" or report.get("overlap_size", 1) != 0:
        raise LeakageError(
            f"Pool-separation report at {report_path} indicates leakage: "
            f"status={report.get('status')!r} overlap_size={report.get('overlap_size')}"
        )


# ---------------------------------------------------------------------------
# MIND-specific evaluation-article extraction
# ---------------------------------------------------------------------------


def collect_mind_eval_article_ids(behaviors_dev_parquet: Path) -> set[str]:
    """Return the set of news ids that appear anywhere in MINDsmall-dev impressions.

    Per Park 2025 §4.1: the simulation pool must exclude every article that the
    evaluation set could surface. We take the union of history article ids and
    impression candidate article ids in MINDsmall-dev.
    """
    df = read_parquet(behaviors_dev_parquet)
    ids: set[str] = set()
    for hist_json in df["history_ids"]:
        hist = json.loads(hist_json) if isinstance(hist_json, str) else list(hist_json)
        ids.update(hist)
    for imp_json in df["impressions_pairs"]:
        pairs = json.loads(imp_json) if isinstance(imp_json, str) else list(imp_json)
        for nid, _label in pairs:
            ids.add(nid)
    return ids


def collect_mind_news_pool_ids(news_parquet: Path) -> set[str]:
    """Return the set of all news ids in the MINDlarge news.tsv (the simulation pool)."""
    df = read_parquet(news_parquet)
    return set(df["news_id"].tolist())
