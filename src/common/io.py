"""Parquet, JSON, and gzip-JSONL I/O helpers."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, data: Any, indent: int = 2) -> None:
    """Write *data* as JSON to *path* (UTF-8, deterministic key order)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, sort_keys=True, ensure_ascii=False)
        fh.write("\n")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON record + newline to *path*. UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False)
        fh.write("\n")


def append_jsonl_gz(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON record + newline to a gzip JSONL file.

    Each call opens and re-closes the file. For high-volume logging prefer the
    streaming logger in ``src.common.logging_jsonl``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False)
        fh.write("\n")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Iterate dict records from a JSONL file (plain or gzip-compressed)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[operator]
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_parquet(path: Path, df: Any) -> None:
    """Write a pandas DataFrame to parquet (snappy, statistics enabled).

    Lightweight wrapper that ensures the parent directory exists. The real
    schema discipline lives at the call site.
    """
    import pandas as pd  # local import keeps pandas optional at import time

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"write_parquet expects a pandas DataFrame, got {type(df).__name__}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", compression="snappy", index=False)


def read_parquet(path: Path) -> Any:
    """Read a parquet file into a pandas DataFrame."""
    import pandas as pd

    return pd.read_parquet(path, engine="pyarrow")


def text_lines(path: Path) -> Iterable[str]:
    """Iterate stripped non-empty lines from a text file."""
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                yield stripped
