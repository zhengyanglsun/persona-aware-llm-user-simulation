"""Tests for ``src.data.mind_ingest`` parsers (toy fixtures, no real MIND download)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.mind_ingest import (
    BEHAVIORS_COLUMNS,
    NEWS_COLUMNS,
    parse_behaviors_tsv,
    parse_history_column,
    parse_impressions_column,
    parse_news_tsv,
)


_TINY_NEWS_TSV = (
    "N1\tnews\tpolitics\tWhite House update\tA short summary.\thttps://x/1\t[]\t[]\n"
    "N2\tsports\tnba\tWarriors win\tBuckets and threes.\thttps://x/2\t[{\"e\":1}]\t[]\n"
    "N3\tlifestyle\tfood\tBest sourdough\tProof your dough.\thttps://x/3\t[]\t[]\n"
)

_TINY_BEHAVIORS_TSV = (
    # impression_id  user_id  time                       history    impressions
    "1\tU1\t11/11/2019 9:05:58 AM\tN1 N2\tN3-1 N1-0\n"
    "2\tU2\t11/11/2019 9:06:00 AM\t\tN2-0 N3-0 N1-1\n"
    "3\tU3\t11/11/2019 9:07:00 AM\tN1\t\n"     # no impressions column
    "4\tU4\t11/11/2019 9:08:00 AM\tN2\tN3-2 N1-? N2\n"  # malformed entries get dropped
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_news_columns_match_official_schema() -> None:
    assert NEWS_COLUMNS == (
        "news_id",
        "category",
        "subcategory",
        "title",
        "abstract",
        "url",
        "title_entities",
        "abstract_entities",
    )


def test_behaviors_columns_match_official_schema() -> None:
    assert BEHAVIORS_COLUMNS == (
        "impression_id",
        "user_id",
        "time",
        "history",
        "impressions",
    )


def test_parse_news_tsv(tmp_path: Path) -> None:
    p = tmp_path / "news.tsv"
    _write(p, _TINY_NEWS_TSV)
    df = parse_news_tsv(p)
    assert list(df.columns) == list(NEWS_COLUMNS)
    assert len(df) == 3
    assert df.iloc[0]["news_id"] == "N1"
    assert df.iloc[1]["title"] == "Warriors win"
    # entities are kept as raw JSON strings
    assert df.iloc[1]["title_entities"] == '[{"e":1}]'


def test_parse_behaviors_tsv_history_and_impressions(tmp_path: Path) -> None:
    p = tmp_path / "behaviors.tsv"
    _write(p, _TINY_BEHAVIORS_TSV)
    df = parse_behaviors_tsv(p)
    assert list(df.columns)[:5] == list(BEHAVIORS_COLUMNS)
    assert "history_ids" in df.columns
    assert "impressions_pairs" in df.columns

    # Row 0: U1 with two history items, two impressions (one positive, one negative).
    assert df.iloc[0]["history_ids"] == ["N1", "N2"]
    assert df.iloc[0]["impressions_pairs"] == [("N3", 1), ("N1", 0)]

    # Row 1: cold-start user (empty history).
    assert df.iloc[1]["history_ids"] == []
    assert df.iloc[1]["impressions_pairs"] == [("N2", 0), ("N3", 0), ("N1", 1)]

    # Row 2: empty impressions string.
    assert df.iloc[2]["history_ids"] == ["N1"]
    assert df.iloc[2]["impressions_pairs"] == []

    # Row 3: malformed impression tokens are dropped silently in the parser
    # (the data-quality report records that the row has zero positives).
    assert df.iloc[3]["impressions_pairs"] == []


def test_parse_history_column_edge_cases() -> None:
    assert parse_history_column("") == []
    assert parse_history_column("   ") == []
    assert parse_history_column("N1 N2  N3") == ["N1", "N2", "N3"]


def test_parse_impressions_column_edge_cases() -> None:
    assert parse_impressions_column("") == []
    assert parse_impressions_column("N1-1 N2-0") == [("N1", 1), ("N2", 0)]
    # malformed: missing dash, bad label, empty id
    assert parse_impressions_column("N1 N2-2 -1 N3-1") == [("N3", 1)]
    # multi-dashes resolve via rpartition (id can include dashes)
    assert parse_impressions_column("N-A-1 N-B-0") == [("N-A", 1), ("N-B", 0)]


def test_parse_behaviors_tsv_serialisable_to_json(tmp_path: Path) -> None:
    """The list columns must be JSON-serialisable so the ingester can persist parquet."""
    p = tmp_path / "behaviors.tsv"
    _write(p, _TINY_BEHAVIORS_TSV)
    df = parse_behaviors_tsv(p)
    for col in ("history_ids", "impressions_pairs"):
        for v in df[col]:
            json.dumps(v)  # must not raise


def test_parse_behaviors_tsv_pandas_dtypes(tmp_path: Path) -> None:
    p = tmp_path / "behaviors.tsv"
    _write(p, _TINY_BEHAVIORS_TSV)
    df = parse_behaviors_tsv(p)
    # The raw columns are strings; the parsed columns are object (lists).
    assert pd.api.types.is_object_dtype(df["history"])
    assert pd.api.types.is_object_dtype(df["history_ids"])
    assert pd.api.types.is_object_dtype(df["impressions_pairs"])
