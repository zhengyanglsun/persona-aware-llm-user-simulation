"""Per-run ``manifest.json`` read / write / validate against the JSON schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .io import read_json, write_json

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA_PATH = _REPO_ROOT / "docs" / "manifest.schema.json"


def load_schema() -> dict[str, Any]:
    """Load the manifest JSON schema bundled with the repo."""
    if not _SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Manifest schema not found at {_SCHEMA_PATH}")
    return read_json(_SCHEMA_PATH)


def validate(manifest: dict[str, Any]) -> None:
    """Validate *manifest* against ``docs/manifest.schema.json``.

    Raises ``jsonschema.ValidationError`` on failure.
    """
    import jsonschema  # local import to keep import time fast

    schema = load_schema()
    jsonschema.validate(instance=manifest, schema=schema)


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Validate then write a manifest to *path*."""
    validate(manifest)
    write_json(path, manifest)


def read_manifest(path: Path) -> dict[str, Any]:
    """Read and validate a manifest from *path*."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise TypeError(f"Manifest at {path} must be a JSON object")
    validate(data)
    return data


def empty_manifest() -> dict[str, Any]:
    """Return a manifest skeleton with all required keys set to placeholder values.

    Useful for unit tests and as a starting point in runners.
    """
    return {
        "run_id": "PLACEHOLDER",
        "phase": 1,
        "condition": "PLACEHOLDER",
        "dataset": "mind",
        "regime": "real_only",
        "seed": 0,
        "git_sha": "0" * 7,
        "env_hash": "0" * 16,
        "gpu": "unknown",
        "os": "unknown",
        "datetime_utc_start": "1970-01-01T00:00:00Z",
        "datetime_utc_end": "1970-01-01T00:00:00Z",
        "wallclock_sec": 0,
        "llm_call_count": 0,
        "llm_prompt_token_count": 0,
        "llm_completion_token_count": 0,
        "gpu_hours": 0,
        "parent_run_ids": [],
        "config_sha": "0" * 8,
        "prompt_sha": None,
        "tolerance_window": None,
    }
