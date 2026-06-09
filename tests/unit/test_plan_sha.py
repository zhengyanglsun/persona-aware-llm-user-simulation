"""Tests for ``src.analysis.plan_sha``."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.analysis.plan_sha import (
    PlanShaFrozenError,
    assert_plan_sha_matches_current,
    assert_plan_sha_recorded,
    record_plan_sha,
)
from src.common.io import read_json, write_json


def _empty_lock() -> dict[str, object]:
    return {"frozen": False, "statistical_plan_sha": None}


def test_record_plan_sha_writes_recorded_value(tmp_path: Path) -> None:
    plan = tmp_path / "statistical_plan.md"
    plan.write_text("# pre-registration\n", encoding="utf-8")
    lock = tmp_path / "endpoints_lock.json"
    write_json(lock, _empty_lock())

    sha = record_plan_sha(endpoints_lock_path=lock, plan_path=plan)
    assert len(sha) == 64
    assert read_json(lock)["statistical_plan_sha"] == sha


def test_record_plan_sha_idempotent_when_unchanged(tmp_path: Path) -> None:
    plan = tmp_path / "statistical_plan.md"
    plan.write_text("# pre-registration\n", encoding="utf-8")
    lock = tmp_path / "endpoints_lock.json"
    write_json(lock, _empty_lock())

    sha1 = record_plan_sha(endpoints_lock_path=lock, plan_path=plan)
    sha2 = record_plan_sha(endpoints_lock_path=lock, plan_path=plan)
    assert sha1 == sha2


def test_record_plan_sha_refuses_overwrite_when_changed(tmp_path: Path) -> None:
    plan = tmp_path / "statistical_plan.md"
    plan.write_text("# pre-registration v1\n", encoding="utf-8")
    lock = tmp_path / "endpoints_lock.json"
    write_json(lock, _empty_lock())
    record_plan_sha(endpoints_lock_path=lock, plan_path=plan)

    plan.write_text("# pre-registration v2 (changed)\n", encoding="utf-8")
    with pytest.raises(PlanShaFrozenError):
        record_plan_sha(endpoints_lock_path=lock, plan_path=plan)


def test_force_overwrites(tmp_path: Path) -> None:
    plan = tmp_path / "statistical_plan.md"
    plan.write_text("v1\n", encoding="utf-8")
    lock = tmp_path / "endpoints_lock.json"
    write_json(lock, _empty_lock())
    record_plan_sha(endpoints_lock_path=lock, plan_path=plan)

    plan.write_text("v2\n", encoding="utf-8")
    new_sha = record_plan_sha(endpoints_lock_path=lock, plan_path=plan, force=True)
    assert read_json(lock)["statistical_plan_sha"] == new_sha


def test_assert_plan_sha_recorded_raises_when_missing(tmp_path: Path) -> None:
    lock = tmp_path / "endpoints_lock.json"
    write_json(lock, _empty_lock())
    with pytest.raises(RuntimeError):
        assert_plan_sha_recorded(endpoints_lock_path=lock)


def test_assert_plan_sha_matches_current_raises_on_mismatch(tmp_path: Path) -> None:
    plan = tmp_path / "statistical_plan.md"
    plan.write_text("v1\n", encoding="utf-8")
    lock = tmp_path / "endpoints_lock.json"
    write_json(lock, _empty_lock())
    record_plan_sha(endpoints_lock_path=lock, plan_path=plan)
    plan.write_text("v2\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        assert_plan_sha_matches_current(endpoints_lock_path=lock, plan_path=plan)
