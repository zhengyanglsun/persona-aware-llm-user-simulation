"""Tests for ``src.common.config`` (YAML loader with ``inherits``)."""

from __future__ import annotations

from pathlib import Path

import pytest

# yaml is an optional dependency in this scaffold; skip cleanly if absent.
yaml = pytest.importorskip("yaml")

from src.common.config import deep_merge, load_config  # noqa: E402


def test_deep_merge_nested_dicts() -> None:
    a = {"x": 1, "y": {"a": 1, "b": 2}}
    b = {"y": {"b": 3, "c": 4}, "z": 9}
    merged = deep_merge(a, b)
    assert merged == {"x": 1, "y": {"a": 1, "b": 3, "c": 4}, "z": 9}


def test_deep_merge_override_wins_for_lists() -> None:
    a = {"x": [1, 2, 3]}
    b = {"x": [9]}
    assert deep_merge(a, b) == {"x": [9]}


def test_load_config_no_inherits(tmp_path: Path) -> None:
    p = tmp_path / "a.yaml"
    p.write_text("x: 1\ny: hello\n", encoding="utf-8")
    assert load_config(p) == {"x": 1, "y": "hello"}


def test_load_config_inherits_chain(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("a: 1\nb:\n  c: 2\n  d: 3\n", encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text("inherits: base.yaml\nb:\n  d: 99\ne: 4\n", encoding="utf-8")
    cfg = load_config(child)
    assert cfg == {"a": 1, "b": {"c": 2, "d": 99}, "e": 4}


def test_load_config_cycle_raises(tmp_path: Path) -> None:
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("inherits: b.yaml\n", encoding="utf-8")
    b.write_text("inherits: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(a)


def test_load_config_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
