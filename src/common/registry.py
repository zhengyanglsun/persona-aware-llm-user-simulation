"""Append-only ``runs_registry.csv`` with cross-process file locking."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from filelock import FileLock

REGISTRY_COLUMNS: tuple[str, ...] = (
    "run_id",
    "phase",
    "condition",
    "dataset",
    "regime",
    "seed",
    "config_sha",
    "git_sha",
    "env_hash",
    "datetime_utc_start",
    "wallclock_sec",
    "gpu_hours",
    "mrr",
    "ndcg5",
    "ndcg10",
    "latency_ms_per_rec",
    "gate_status",
    "parent_run_ids",
    "notes",
)

_VALID_GATE_STATUS = frozenset({"pending", "passed", "failed", "n/a"})


def _lock_path_for(registry_path: Path) -> Path:
    return registry_path.with_suffix(registry_path.suffix + ".lock")


def _ensure_header(registry_path: Path) -> None:
    if registry_path.exists() and registry_path.stat().st_size > 0:
        return
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with registry_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(REGISTRY_COLUMNS)


def append_row(registry_path: Path, row: dict[str, Any]) -> None:
    """Append a row to ``runs_registry.csv`` under a file lock.

    Missing optional columns are written as empty strings. ``parent_run_ids``
    may be passed as a list and will be semicolon-joined. Unknown keys raise.
    ``gate_status`` must be in {pending, passed, failed, n/a}.
    """
    extras = set(row) - set(REGISTRY_COLUMNS)
    if extras:
        raise ValueError(f"Unknown registry columns: {sorted(extras)}")

    gate_status = row.get("gate_status", "n/a")
    if gate_status not in _VALID_GATE_STATUS:
        raise ValueError(f"gate_status must be one of {sorted(_VALID_GATE_STATUS)}; got {gate_status!r}")

    parent = row.get("parent_run_ids", "")
    if isinstance(parent, (list, tuple)):
        parent = ";".join(str(x) for x in parent)

    record = {col: row.get(col, "") for col in REGISTRY_COLUMNS}
    record["parent_run_ids"] = parent

    lock_path = _lock_path_for(registry_path)
    lock = FileLock(str(lock_path), timeout=30)
    with lock:
        _ensure_header(registry_path)
        with registry_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=REGISTRY_COLUMNS)
            writer.writerow(record)


def read_all(registry_path: Path) -> list[dict[str, str]]:
    """Read all registry rows. Returns ``[]`` if the file does not exist."""
    if not registry_path.exists():
        return []
    with registry_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def update_gate_status(
    registry_path: Path,
    run_id: str,
    new_status: str,
    notes: str | None = None,
) -> None:
    """Update the ``gate_status`` (and optionally ``notes``) of a single row.

    Implemented as read-modify-write under the file lock to keep the registry
    a simple CSV.
    """
    if new_status not in _VALID_GATE_STATUS:
        raise ValueError(f"new_status must be one of {sorted(_VALID_GATE_STATUS)}")

    lock_path = _lock_path_for(registry_path)
    lock = FileLock(str(lock_path), timeout=30)
    with lock:
        rows = read_all(registry_path)
        if not rows:
            raise FileNotFoundError(f"Registry empty or missing: {registry_path}")

        found = False
        for r in rows:
            if r["run_id"] == run_id:
                r["gate_status"] = new_status
                if notes is not None:
                    r["notes"] = notes
                found = True
                break
        if not found:
            raise KeyError(f"run_id {run_id!r} not in registry")

        tmp = registry_path.with_suffix(registry_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=REGISTRY_COLUMNS)
            writer.writeheader()
            for r in rows:
                writer.writerow({col: r.get(col, "") for col in REGISTRY_COLUMNS})
        tmp.replace(registry_path)
