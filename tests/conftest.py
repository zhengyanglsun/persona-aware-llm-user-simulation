"""Pytest fixtures shared across the test suite."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture()
def tmp_run_dir(tmp_path: Path) -> Iterator[Path]:
    """A temporary directory mimicking ``artifacts/<run_id>/``."""
    run = tmp_path / "phase1-mind-LAUS-RCS-0-19700101T000000Z-0a0a0a0a"
    run.mkdir(parents=True)
    yield run


@pytest.fixture()
def tiny_news_pool() -> list[str]:
    """100 toy article ids, ``n000``..``n099``."""
    return [f"n{i:03d}" for i in range(100)]


@pytest.fixture()
def tiny_user_history() -> list[str]:
    """A short user history with three articles for sampler-exclusion tests."""
    return ["n005", "n012", "n050"]
