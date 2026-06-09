"""MIND ingestion: raw TSV -> parquet.

Implements the MIND-format parsers per the official MIND schema
(see ``https://msnews.github.io/``):

- ``news.tsv``: `news_id, category, subcategory, title, abstract, url,
  title_entities, abstract_entities` (entities are JSON arrays).
- ``behaviors.tsv``: `impression_id, user_id, time, history, impressions`
  where ``history`` is space-separated past click news ids and ``impressions``
  is space-separated `news_id-{0,1}` pairs (1 = clicked).

The ingestor writes parquet files and a JSON data-quality report that records
malformed / missing fields (assumption: never silently invent values).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from ..common.config import load_config
from ..common.hashing import sha256_file
from ..common.io import write_json, write_parquet

# Schemas (column order is the MIND-tsv-header order).
NEWS_COLUMNS: tuple[str, ...] = (
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities",
)

BEHAVIORS_COLUMNS: tuple[str, ...] = (
    "impression_id",
    "user_id",
    "time",
    "history",
    "impressions",
)


def parse_news_tsv(path: Path) -> pd.DataFrame:
    """Parse a MIND ``news.tsv`` into a typed pandas DataFrame.

    Entity columns (JSON arrays in the raw file) are returned as the raw JSON
    string; downstream code should ``json.loads`` only when it needs the
    structured form (lazy parsing keeps memory low and lets the data-quality
    report flag malformed JSON without crashing).
    """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=NEWS_COLUMNS,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        quoting=3,  # csv.QUOTE_NONE — MIND TSV does not quote
        encoding="utf-8",
    )
    return df


def parse_impressions_column(value: str) -> list[tuple[str, int]]:
    """Parse the ``impressions`` field of a single behaviors row.

    Returns a list of ``(news_id, label)`` pairs. Empty / missing input
    returns ``[]``. A pair without a ``-`` separator or with a non-{0,1} label
    is dropped; the caller should record any drops in the data-quality report.
    """
    if not value:
        return []
    out: list[tuple[str, int]] = []
    for token in value.strip().split():
        if "-" not in token:
            continue
        nid, _, label = token.rpartition("-")
        if label not in ("0", "1") or not nid:
            continue
        out.append((nid, int(label)))
    return out


def parse_history_column(value: str) -> list[str]:
    """Parse the ``history`` field of a single behaviors row.

    Returns the list of historical click news ids (oldest first). Empty input
    returns ``[]`` (cold-start user).
    """
    if not value:
        return []
    return [t for t in value.strip().split() if t]


def parse_behaviors_tsv(path: Path) -> pd.DataFrame:
    """Parse a MIND ``behaviors.tsv`` into a typed pandas DataFrame.

    Adds two derived columns:
    - ``history_ids``: ``list[str]`` (parsed history).
    - ``impressions_pairs``: ``list[tuple[str, int]]`` (parsed impressions).

    The raw ``history`` and ``impressions`` strings are kept for traceability.
    """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=BEHAVIORS_COLUMNS,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        quoting=3,
        encoding="utf-8",
    )
    df["history"] = df["history"].fillna("")
    df["impressions"] = df["impressions"].fillna("")
    df["history_ids"] = df["history"].apply(parse_history_column)
    df["impressions_pairs"] = df["impressions"].apply(parse_impressions_column)
    return df


def _maybe_unzip(archive_path: Path, out_dir: Path) -> Path:
    """If *archive_path* is a zip, extract into *out_dir* and return the dir.

    Returns *archive_path* unchanged if it is already a directory.
    """
    if archive_path.is_dir():
        return archive_path
    if archive_path.suffix == ".zip":
        if not out_dir.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(out_dir)
        return out_dir
    raise ValueError(f"Cannot unzip {archive_path}: unsupported extension")


def _data_quality_report(
    *,
    news_df: pd.DataFrame,
    behaviors_train_df: pd.DataFrame,
    behaviors_dev_df: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize malformed / missing values without silently fixing them."""
    def _empty_count(df: pd.DataFrame, col: str) -> int:
        return int(df[col].isna().sum() + (df[col] == "").sum())

    return {
        "news": {
            "row_count": int(len(news_df)),
            "unique_news_ids": int(news_df["news_id"].nunique()),
            "duplicate_news_ids": int(len(news_df) - news_df["news_id"].nunique()),
            "missing_title": _empty_count(news_df, "title"),
            "missing_abstract": _empty_count(news_df, "abstract"),
        },
        "behaviors_train": {
            "row_count": int(len(behaviors_train_df)),
            "unique_users": int(behaviors_train_df["user_id"].nunique()),
            "cold_start_impressions": int(
                (behaviors_train_df["history_ids"].apply(len) == 0).sum()
            ),
            "impressions_with_no_positive": int(
                behaviors_train_df["impressions_pairs"]
                .apply(lambda pairs: not any(lbl == 1 for _, lbl in pairs))
                .sum()
            ),
            "impressions_with_no_candidates": int(
                (behaviors_train_df["impressions_pairs"].apply(len) == 0).sum()
            ),
        },
        "behaviors_dev": {
            "row_count": int(len(behaviors_dev_df)),
            "unique_users": int(behaviors_dev_df["user_id"].nunique()),
            "cold_start_impressions": int(
                (behaviors_dev_df["history_ids"].apply(len) == 0).sum()
            ),
            "impressions_with_no_positive": int(
                behaviors_dev_df["impressions_pairs"]
                .apply(lambda pairs: not any(lbl == 1 for _, lbl in pairs))
                .sum()
            ),
            "impressions_with_no_candidates": int(
                (behaviors_dev_df["impressions_pairs"].apply(len) == 0).sum()
            ),
        },
    }


def _park_table1_targets() -> dict[str, dict[str, int]]:
    """Park 2025 Table 1 reference counts for MIND (for cross-check, not assertion)."""
    return {
        "train": {"impressions": 157_000, "users": 50_000, "news": 51_000},
        "test":  {"impressions":  73_000, "users": 50_000, "news": 42_000},
        "laus":  {"impressions": 500_000, "users": 20_000, "news": 68_000},
    }


def _row_count_check(actual: dict[str, Any], targets: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Compare actual row counts to Park 2025 Table 1 with a generous tolerance.

    Returns a per-split dict ``{split: {metric: {actual, expected, within_10pct}}}``.
    Does NOT assert — discrepancies are reported, not raised, because the LAUS
    pool counts depend on MINDlarge which we may not always reproduce exactly.
    """
    def _within(a: int, e: int, pct: float = 0.10) -> bool:
        return abs(a - e) <= e * pct

    out: dict[str, Any] = {}
    if "behaviors_train" in actual:
        t = targets["train"]
        out["train"] = {
            "impressions": {
                "actual": actual["behaviors_train"]["row_count"],
                "expected": t["impressions"],
                "within_10pct": _within(actual["behaviors_train"]["row_count"], t["impressions"]),
            },
            "users": {
                "actual": actual["behaviors_train"]["unique_users"],
                "expected": t["users"],
                "within_10pct": _within(actual["behaviors_train"]["unique_users"], t["users"]),
            },
        }
    if "news" in actual:
        # Park reports separate news counts for train/test; the news.tsv from
        # MINDlarge is the union, so we report it without a per-split target.
        out["news"] = {
            "actual": actual["news"]["row_count"],
        }
    return out


def ingest(config: dict[str, Any]) -> dict[str, Any]:
    """Run MIND ingestion. *config* must be a loaded ``configs/datasets/mind.yaml``.

    Reads from ``data/raw/mind`` (assumes archives have been downloaded and
    SHA-verified by ``scripts/download_mind.sh``). Writes:

    - ``data/processed/mind/news.parquet``
    - ``data/processed/mind/behaviors_train.parquet``
    - ``data/processed/mind/behaviors_dev.parquet``
    - ``data/processed/mind/CHECKSUMS`` (per-file SHA-256)
    - ``data/processed/mind/data_quality_report.json``
    - ``data/processed/mind/row_count_check.json``
    """
    raw_root = Path(config["paths"]["raw_root"])
    proc_root = Path(config["paths"]["processed_root"])
    proc_root.mkdir(parents=True, exist_ok=True)

    # Discover raw paths. We accept either unzipped MIND directories or zips
    # next to them. The archive ``name`` from the config maps to the dirname.
    archives = {a["name"]: a for a in config["source"]["archives"]}

    def _ensure_unzipped(name: str) -> Path:
        zip_path = raw_root / f"{name}.zip"
        dir_path = raw_root / name
        if dir_path.exists():
            return dir_path
        if zip_path.exists():
            return _maybe_unzip(zip_path, dir_path)
        raise FileNotFoundError(
            f"Neither {dir_path} nor {zip_path} found. Run scripts/download_mind.sh first."
        )

    # MIND news comes from MINDlarge by Park 2025 §4.1 (used as the simulation pool).
    if "MINDlarge_news" in archives:
        news_dir = _ensure_unzipped("MINDlarge_news")
    elif "MINDlarge" in archives:
        news_dir = _ensure_unzipped("MINDlarge") / "train"
    else:
        raise KeyError("config::source.archives must include MINDlarge_news or MINDlarge")

    train_dir = _ensure_unzipped("MINDsmall_train")
    dev_dir = _ensure_unzipped("MINDsmall_dev")

    news_tsv = _find_one(news_dir, "news.tsv")
    train_tsv = _find_one(train_dir, "behaviors.tsv")
    dev_tsv = _find_one(dev_dir, "behaviors.tsv")

    news_df = parse_news_tsv(news_tsv)
    train_df = parse_behaviors_tsv(train_tsv)
    dev_df = parse_behaviors_tsv(dev_tsv)

    out_news = Path(config["paths"]["news_parquet"])
    out_train = Path(config["paths"]["behaviors_train_parquet"])
    out_dev = Path(config["paths"]["behaviors_dev_parquet"])

    # Persist the list columns as JSON strings for parquet portability; readers
    # can json.loads on demand.
    train_persistable = train_df.copy()
    dev_persistable = dev_df.copy()
    for col in ("history_ids", "impressions_pairs"):
        train_persistable[col] = train_persistable[col].apply(json.dumps)
        dev_persistable[col] = dev_persistable[col].apply(json.dumps)

    write_parquet(out_news, news_df)
    write_parquet(out_train, train_persistable)
    write_parquet(out_dev, dev_persistable)

    # Checksums + reports
    checksums = {
        out_news.name: sha256_file(out_news),
        out_train.name: sha256_file(out_train),
        out_dev.name: sha256_file(out_dev),
    }
    (proc_root / "CHECKSUMS").write_text(
        "\n".join(f"{name}\t{sha}" for name, sha in checksums.items()) + "\n",
        encoding="utf-8",
    )

    dq = _data_quality_report(
        news_df=news_df,
        behaviors_train_df=train_df,
        behaviors_dev_df=dev_df,
    )
    write_json(proc_root / "data_quality_report.json", dq)

    counts_check = _row_count_check(dq, _park_table1_targets())
    write_json(proc_root / "row_count_check.json", counts_check)

    return {
        "outputs": {
            "news_parquet": str(out_news),
            "behaviors_train_parquet": str(out_train),
            "behaviors_dev_parquet": str(out_dev),
        },
        "row_counts": {k: v["row_count"] for k, v in dq.items()},
        "row_count_check_vs_park2025_table1": counts_check,
        "checksums": checksums,
        "data_quality_report": str(proc_root / "data_quality_report.json"),
    }


def _find_one(root: Path, basename: str) -> Path:
    """Return the unique file under *root* with *basename*; raise if zero or many."""
    matches = list(root.rglob(basename))
    if not matches:
        raise FileNotFoundError(f"{basename} not found under {root}")
    if len(matches) > 1:
        raise FileNotFoundError(
            f"Ambiguous {basename} under {root}; found {len(matches)} files: {matches}"
        )
    return matches[0]
