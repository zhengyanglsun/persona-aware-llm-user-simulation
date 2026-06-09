"""Tests for ``src.common.manifest``."""

from __future__ import annotations

import jsonschema
import pytest

from src.common.manifest import empty_manifest, load_schema, validate


def test_schema_loads_and_has_required_keys() -> None:
    schema = load_schema()
    assert "required" in schema
    for k in ("run_id", "phase", "condition", "dataset", "seed", "config_sha"):
        assert k in schema["required"]


def test_empty_manifest_validates() -> None:
    m = empty_manifest()
    validate(m)  # should not raise


def test_invalid_dataset_rejected() -> None:
    m = empty_manifest()
    m["dataset"] = "not_a_real_dataset"
    with pytest.raises(jsonschema.ValidationError):
        validate(m)


def test_missing_required_key_rejected() -> None:
    m = empty_manifest()
    del m["seed"]
    with pytest.raises(jsonschema.ValidationError):
        validate(m)


def test_negative_wallclock_rejected() -> None:
    m = empty_manifest()
    m["wallclock_sec"] = -1
    with pytest.raises(jsonschema.ValidationError):
        validate(m)


def test_tolerance_window_optional_null_ok() -> None:
    m = empty_manifest()
    m["tolerance_window"] = None
    validate(m)
    m["tolerance_window"] = {"mrr": 0.005, "ndcg5": 0.005, "ndcg10": 0.005}
    validate(m)
