"""Tests for ``src.data.pool_separation`` (T-18 + parquet integration)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.common.io import write_parquet
from src.data.pool_separation import (
    LeakageError,
    assert_disjoint,
    assert_pool_separation_passed,
    check_disjoint,
    collect_mind_eval_article_ids,
    collect_mind_news_pool_ids,
    load_pool_separation_report,
    write_pool_separation_report,
)


def test_T18_disjoint_sets_pass() -> None:
    assert_disjoint(["a", "b", "c"], ["x", "y", "z"], dataset="toy")


def test_T18_overlap_raises_leakage_error() -> None:
    with pytest.raises(LeakageError):
        assert_disjoint(["a", "b", "c"], ["c", "y", "z"], dataset="toy")


def test_check_disjoint_returns_overlap_set() -> None:
    assert check_disjoint(["a", "b"], ["b", "c"]) == {"b"}
    assert check_disjoint(["a", "b"], ["c", "d"]) == set()


def test_T19_persona_window_no_eval_leakage_phase2_forward() -> None:
    pytest.skip("Phase-2 forward: persona-derivation window leakage check.")


def test_T20_same_seed_same_candidate_pool_phase2_forward() -> None:
    pytest.skip("Phase-2 forward: paired-condition candidate-pool identity check.")


def test_pool_separation_report_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    write_pool_separation_report(
        out,
        dataset="toy",
        simulation_pool_size=1000,
        evaluation_set_size=200,
        overlap_size=0,
        metadata={"checksum": "abcd"},
    )
    data = load_pool_separation_report(out)
    assert data["status"] == "ok"
    assert data["overlap_size"] == 0
    assert data["metadata"]["checksum"] == "abcd"


def test_assert_pool_separation_passed_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        assert_pool_separation_passed(tmp_path / "does_not_exist.json")


def test_assert_pool_separation_passed_status_ok(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    write_pool_separation_report(
        out,
        dataset="toy",
        simulation_pool_size=10,
        evaluation_set_size=5,
        overlap_size=0,
    )
    assert_pool_separation_passed(out)  # should not raise


def test_assert_pool_separation_passed_leakage_raises(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    write_pool_separation_report(
        out,
        dataset="toy",
        simulation_pool_size=10,
        evaluation_set_size=5,
        overlap_size=2,
    )
    with pytest.raises(LeakageError):
        assert_pool_separation_passed(out)


def test_collect_mind_news_pool_and_eval_ids(tmp_path: Path) -> None:
    """End-to-end: parquet -> pool / eval id sets."""
    news_pq = tmp_path / "news.parquet"
    dev_pq = tmp_path / "behaviors_dev.parquet"

    write_parquet(news_pq, pd.DataFrame({"news_id": ["N1", "N2", "N3", "N4", "N5"]}))

    dev_df = pd.DataFrame(
        {
            "impression_id": ["1", "2"],
            "user_id": ["U1", "U2"],
            "time": ["t", "t"],
            "history": ["N1 N2", ""],
            "impressions": ["N3-1 N4-0", "N5-1"],
            "history_ids": [json.dumps(["N1", "N2"]), json.dumps([])],
            "impressions_pairs": [
                json.dumps([["N3", 1], ["N4", 0]]),
                json.dumps([["N5", 1]]),
            ],
        }
    )
    write_parquet(dev_pq, dev_df)

    pool = collect_mind_news_pool_ids(news_pq)
    assert pool == {"N1", "N2", "N3", "N4", "N5"}

    eval_ids = collect_mind_eval_article_ids(dev_pq)
    assert eval_ids == {"N1", "N2", "N3", "N4", "N5"}

    overlap = check_disjoint(pool, eval_ids)
    assert overlap == eval_ids  # everything overlaps in this toy fixture


def test_T18_zero_overlap_when_pool_excludes_eval(tmp_path: Path) -> None:
    """The Park 2025 protocol: pool = MINDlarge \\ eval articles. Then overlap is empty."""
    news_pq = tmp_path / "news.parquet"
    dev_pq = tmp_path / "behaviors_dev.parquet"

    # MINDlarge has N1..N10. MINDsmall-dev exposes N3, N7, N9.
    write_parquet(news_pq, pd.DataFrame({"news_id": [f"N{i}" for i in range(1, 11)]}))
    write_parquet(
        dev_pq,
        pd.DataFrame(
            {
                "impression_id": ["1"],
                "user_id": ["U1"],
                "time": ["t"],
                "history": ["N3 N7"],
                "impressions": ["N9-1"],
                "history_ids": [json.dumps(["N3", "N7"])],
                "impressions_pairs": [json.dumps([["N9", 1]])],
            }
        ),
    )

    pool_all = collect_mind_news_pool_ids(news_pq)
    eval_ids = collect_mind_eval_article_ids(dev_pq)
    pool_filtered = pool_all - eval_ids
    assert eval_ids == {"N3", "N7", "N9"}
    assert_disjoint(pool_filtered, eval_ids, dataset="toy-mind")
