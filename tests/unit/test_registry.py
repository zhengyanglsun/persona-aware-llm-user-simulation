"""Tests for ``src.common.registry``."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.registry import (
    REGISTRY_COLUMNS,
    append_row,
    read_all,
    update_gate_status,
)


def _row(run_id: str, **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "run_id": run_id,
        "phase": 1,
        "condition": "real-only-supervised",
        "dataset": "mind",
        "regime": "real_only",
        "seed": 0,
        "config_sha": "0a0a0a0a",
        "git_sha": "deadbee",
        "env_hash": "0123456789abcdef",
        "datetime_utc_start": "1970-01-01T00:00:00Z",
        "wallclock_sec": 1.23,
        "gpu_hours": 0.0,
        "mrr": 0.3174,
        "ndcg5": 0.3451,
        "ndcg10": 0.4091,
        "latency_ms_per_rec": 5.69,
        "gate_status": "n/a",
        "parent_run_ids": [],
        "notes": "",
    }
    base.update(overrides)
    return base


def test_registry_append_and_read(tmp_path: Path) -> None:
    reg = tmp_path / "runs_registry.csv"
    append_row(reg, _row("r1"))
    append_row(reg, _row("r2", seed=1, mrr=0.32))
    rows = read_all(reg)
    assert [r["run_id"] for r in rows] == ["r1", "r2"]
    assert rows[1]["mrr"] == "0.32"


def test_registry_rejects_unknown_columns(tmp_path: Path) -> None:
    reg = tmp_path / "runs_registry.csv"
    with pytest.raises(ValueError):
        append_row(reg, dict(_row("r1"), unexpected="oops"))


def test_registry_rejects_invalid_gate_status(tmp_path: Path) -> None:
    reg = tmp_path / "runs_registry.csv"
    with pytest.raises(ValueError):
        append_row(reg, _row("r1", gate_status="bogus"))


def test_registry_parent_run_ids_list_joined(tmp_path: Path) -> None:
    reg = tmp_path / "runs_registry.csv"
    append_row(reg, _row("r1", parent_run_ids=["a", "b", "c"]))
    rows = read_all(reg)
    assert rows[0]["parent_run_ids"] == "a;b;c"


def test_registry_update_gate_status(tmp_path: Path) -> None:
    reg = tmp_path / "runs_registry.csv"
    append_row(reg, _row("r1", gate_status="pending"))
    update_gate_status(reg, "r1", "passed", notes="met tolerance")
    rows = read_all(reg)
    assert rows[0]["gate_status"] == "passed"
    assert rows[0]["notes"] == "met tolerance"


def test_registry_update_unknown_run_id_raises(tmp_path: Path) -> None:
    reg = tmp_path / "runs_registry.csv"
    append_row(reg, _row("r1"))
    with pytest.raises(KeyError):
        update_gate_status(reg, "r99", "passed")


def test_registry_columns_stable() -> None:
    # Detect accidental schema drift.
    assert REGISTRY_COLUMNS[:6] == ("run_id", "phase", "condition", "dataset", "regime", "seed")
    assert "gate_status" in REGISTRY_COLUMNS
